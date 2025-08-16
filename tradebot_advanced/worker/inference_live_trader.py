# worker/inference_live_trader.py
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import logging
from dotenv import load_dotenv

# Add the project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/trading.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

DEMO_MLP_CHECKPOINT = os.getenv('DEMO_MLP_CHECKPOINT', 'checkpoints/mlp_prod_checkpoint.pth')
DEMO_PPO_POLICY = os.getenv('DEMO_PPO_POLICY', 'checkpoints/ppo_prod_policy.zip')
PAPER_MODE = os.getenv('PAPER_MODE','true').lower() == 'true'
TRADE_SYMBOL = os.getenv('TRADE_SYMBOL','AAPL')
POLL_SECONDS = int(os.getenv('TRADE_POLL_SECONDS','60'))

# IBKR client for live trading
try:
    from api.ibkr_client import ibkr_client, submit_order_notional
    IBKR_AVAILABLE = ibkr_client.is_connected()
    logger.info(f"IBKR client available: {IBKR_AVAILABLE}")
except Exception as e:
    IBKR_AVAILABLE = False
    logger.warning(f"IBKR client not available: {e}")

# load mlp
from models.signal_model import MLP, make_features_from_df
mlp_model = None; mlp_cols = None
if os.path.exists(DEMO_MLP_CHECKPOINT):
    try:
        ck = torch.load(DEMO_MLP_CHECKPOINT, map_location='cpu')
        mlp_cols = ck.get('feature_cols', [])
        if mlp_cols:
            mlp_model = MLP(len(mlp_cols))
            mlp_model.load_state_dict(ck['model_state_dict'])
            mlp_model.eval()
            logger.info(f"MLP model loaded successfully with {len(mlp_cols)} features")
    except Exception as e:
        logger.error(f"Failed to load MLP model: {e}")

# load PPO if present
ppo_policy = None
try:
    from stable_baselines3 import PPO
    if os.path.exists(DEMO_PPO_POLICY):
        ppo_policy = PPO.load(DEMO_PPO_POLICY)
        logger.info("PPO policy loaded successfully")
    else:
        logger.warning(f"PPO policy not found at {DEMO_PPO_POLICY}")
except Exception as e:
    logger.warning(f"PPO policy not available: {e}")

def build_mlp_features():
    try:
        df = pd.read_csv('data/TOY_1m.csv', parse_dates=['timestamp'])
        X, y, cols = make_features_from_df(df)
        return X[-1]
    except Exception as e:
        logger.error(f'Feature build error: {e}')
        return None

def build_ppo_obs():
    try:
        df = pd.read_csv('data/TOY_1m.csv', parse_dates=['timestamp'])
        prices = df['close'].values[-6:]
        norm = (prices/prices[0]) - 1
        return norm.astype(np.float32)
    except Exception as e:
        logger.error(f'PPO observation build error: {e}')
        return np.zeros(6, dtype=np.float32)

def log_decision(mlp_prob, ppo_action, decision, confidence):
    """Log trading decision to CSV"""
    try:
        import csv
        from datetime import datetime
        
        log_file = 'data/decisions_log.csv'
        file_exists = os.path.exists(log_file)
        
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['timestamp', 'mlp_prob', 'ppo_action', 'decision', 'confidence'])
            writer.writerow([datetime.now(), mlp_prob, ppo_action, decision, confidence])
    except Exception as e:
        logger.error(f"Failed to log decision: {e}")

logger.info(f"Starting inference worker, PAPER_MODE={PAPER_MODE}, SYMBOL={TRADE_SYMBOL}")

while True:
    try:
        feats = build_mlp_features()
        if feats is None:
            time.sleep(POLL_SECONDS)
            continue

        # mlp score
        mlp_prob = 0.5
        if mlp_model is not None:
            with torch.no_grad():
                t = torch.tensor(feats, dtype=torch.float32).unsqueeze(0)
                out = mlp_model(t).item()
                mlp_prob = 1/(1+np.exp(-out))

        # ppo action
        ppo_action = 'HOLD'
        if ppo_policy is not None:
            obs = build_ppo_obs()
            a, _ = ppo_policy.predict(obs, deterministic=True)
            ppo_action = {0:'SELL',1:'HOLD',2:'BUY'}.get(int(a), 'HOLD')

        # decision logic
        confidence = abs(mlp_prob - 0.5) * 2  # 0 to 1 scale
        if mlp_prob > 0.6 and ppo_action == 'BUY':
            decision = 'BUY'
        elif mlp_prob < 0.4 and ppo_action == 'SELL':
            decision = 'SELL'
        else:
            decision = 'HOLD'

        logger.info(f"MLP_prob={mlp_prob:.3f} | PPO={ppo_action} | Decision={decision} | Confidence={confidence:.3f}")
        
        # Log decision
        log_decision(mlp_prob, ppo_action, decision, confidence)

        if decision != 'HOLD':
            if PAPER_MODE:
                logger.info(f'>>> PAPER: {decision} {TRADE_SYMBOL} (confidence: {confidence:.3f})')
            else:
                # Live trading with IBKR
                if IBKR_AVAILABLE:
                    try:
                        # Calculate order size based on confidence and account balance
                        account = ibkr_client.get_account()
                        if account:
                            balance = account.get('buying_power', 0)
                            if balance > 0:
                                # Use confidence to scale order size
                                max_notional = float(os.getenv('MAX_ORDER_NOTIONAL', '50.0'))
                                order_notional = min(max_notional * confidence, balance * 0.1)  # Max 10% of balance
                                
                                logger.info(f'>>> LIVE: {decision} {TRADE_SYMBOL} ${order_notional:.2f} (confidence: {confidence:.3f})')
                                resp = submit_order_notional(TRADE_SYMBOL, order_notional, decision.lower())
                                if resp:
                                    logger.info(f'>>> LIVE: Order submitted successfully')
                                else:
                                    logger.error('>>> LIVE: Order submission failed')
                            else:
                                logger.error('>>> LIVE: Insufficient buying power')
                        else:
                            logger.error('>>> LIVE: Could not get account information')
                    except Exception as e:
                        logger.error(f'>>> LIVE: Error executing {decision} order: {e}')
                else:
                    logger.warning(f'>>> LIVE: IBKR not available, skipping {decision} order')
        else:
            logger.info('>>> HOLD')

        time.sleep(POLL_SECONDS)
        
    except KeyboardInterrupt:
        logger.info("Worker stopped by user")
        break
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        time.sleep(POLL_SECONDS)
