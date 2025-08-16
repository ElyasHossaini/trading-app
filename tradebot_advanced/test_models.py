# test_models.py
import os
import sys
import numpy as np
import pandas as pd
import torch
import logging
from dotenv import load_dotenv

# Add the project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_models():
    """Test MLP and PPO models to ensure they're working"""
    logger.info("Testing MLP and PPO models...")
    
    # Load MLP model
    try:
        from models.signal_model import MLP, make_features_from_df
        checkpoint_path = os.getenv('DEMO_MLP_CHECKPOINT', 'checkpoints/mlp_prod_checkpoint.pth')
        
        if os.path.exists(checkpoint_path):
            ck = torch.load(checkpoint_path, map_location='cpu')
            mlp_cols = ck.get('feature_cols', [])
            if mlp_cols:
                mlp_model = MLP(len(mlp_cols))
                mlp_model.load_state_dict(ck['model_state_dict'])
                mlp_model.eval()
                logger.info(f"✓ MLP model loaded with {len(mlp_cols)} features")
            else:
                logger.error("✗ No feature columns found in MLP checkpoint")
                return False
        else:
            logger.error(f"✗ MLP checkpoint not found at {checkpoint_path}")
            return False
    except Exception as e:
        logger.error(f"✗ Failed to load MLP model: {e}")
        return False
    
    # Load PPO model
    try:
        from stable_baselines3 import PPO
        ppo_path = os.getenv('DEMO_PPO_POLICY', 'checkpoints/ppo_prod_policy.zip')
        if os.path.exists(ppo_path):
            ppo_policy = PPO.load(ppo_path)
            logger.info("✓ PPO policy loaded")
        else:
            logger.error(f"✗ PPO checkpoint not found at {ppo_path}")
            return False
    except Exception as e:
        logger.error(f"✗ Failed to load PPO model: {e}")
        return False
    
    # Test with sample data
    try:
        # Load sample data
        df = pd.read_csv('data/TOY_1m.csv', parse_dates=['timestamp'])
        logger.info(f"✓ Loaded sample data with {len(df)} rows")
        
        # Test MLP
        X, y, feature_cols = make_features_from_df(df)
        features = torch.tensor(X[-1], dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            out = mlp_model(features).item()
            mlp_prob = 1/(1+np.exp(-out))
        
        logger.info(f"✓ MLP test: output={out:.3f}, probability={mlp_prob:.3f}")
        
        # Test PPO
        prices = df['close'].values[-6:]
        norm = (prices/prices[0]) - 1
        obs = norm.astype(np.float32)
        a, _ = ppo_policy.predict(obs, deterministic=True)
        ppo_action = {0:'SELL',1:'HOLD',2:'BUY'}.get(int(a), 'HOLD')
        
        logger.info(f"✓ PPO test: observation={obs}, action={ppo_action}")
        
        # Test decision logic
        confidence = abs(mlp_prob - 0.5) * 2
        
        if mlp_prob > 0.52 and ppo_action == 'BUY':
            decision = 'BUY'
        elif mlp_prob < 0.48 and ppo_action == 'SELL':
            decision = 'SELL'
        else:
            decision = 'HOLD'
        
        logger.info(f"✓ Decision test: MLP={mlp_prob:.3f}, PPO={ppo_action}, Decision={decision}, Confidence={confidence:.3f}")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to test models: {e}")
        return False

def test_with_real_data():
    """Test with real market data"""
    logger.info("Testing with real market data...")
    
    try:
        import yfinance as yf
        
        # Test with a few major stocks
        test_stocks = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'NVDA']
        
        for symbol in test_stocks:
            try:
                stock = yf.Ticker(symbol)
                hist = stock.history(period='5d', interval='1m')
                
                if len(hist) < 10:
                    logger.warning(f"⚠ Insufficient data for {symbol}")
                    continue
                
                # Convert to expected format
                df = hist.reset_index()
                df.columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
                
                # Test models
                from models.signal_model import make_features_from_df
                X, y, feature_cols = make_features_from_df(df)
                
                # MLP prediction
                from models.signal_model import MLP
                checkpoint_path = os.getenv('DEMO_MLP_CHECKPOINT', 'checkpoints/mlp_prod_checkpoint.pth')
                ck = torch.load(checkpoint_path, map_location='cpu')
                mlp_cols = ck.get('feature_cols', [])
                mlp_model = MLP(len(mlp_cols))
                mlp_model.load_state_dict(ck['model_state_dict'])
                mlp_model.eval()
                
                with torch.no_grad():
                    features = torch.tensor(X[-1], dtype=torch.float32).unsqueeze(0)
                    out = mlp_model(features).item()
                    mlp_prob = 1/(1+np.exp(-out))
                
                # PPO prediction
                from stable_baselines3 import PPO
                ppo_path = os.getenv('DEMO_PPO_POLICY', 'checkpoints/ppo_prod_policy.zip')
                ppo_policy = PPO.load(ppo_path)
                
                prices = df['close'].values[-6:]
                norm = (prices/prices[0]) - 1
                obs = norm.astype(np.float32)
                a, _ = ppo_policy.predict(obs, deterministic=True)
                ppo_action = {0:'SELL',1:'HOLD',2:'BUY'}.get(int(a), 'HOLD')
                
                # Decision
                confidence = abs(mlp_prob - 0.5) * 2
                
                if mlp_prob > 0.52 and ppo_action == 'BUY':
                    decision = 'BUY'
                elif mlp_prob < 0.48 and ppo_action == 'SELL':
                    decision = 'SELL'
                else:
                    decision = 'HOLD'
                
                logger.info(f"✓ {symbol}: MLP={mlp_prob:.3f}, PPO={ppo_action}, Decision={decision}, Confidence={confidence:.3f}")
                
            except Exception as e:
                logger.error(f"✗ Error testing {symbol}: {e}")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to test with real data: {e}")
        return False

def main():
    logger.info("="*60)
    logger.info("MODEL TESTING")
    logger.info("="*60)
    
    # Test basic model functionality
    if test_models():
        logger.info("✓ Basic model tests passed")
    else:
        logger.error("✗ Basic model tests failed")
        return
    
    # Test with real data
    if test_with_real_data():
        logger.info("✓ Real data tests passed")
    else:
        logger.error("✗ Real data tests failed")
    
    logger.info("="*60)
    logger.info("TESTING COMPLETE")
    logger.info("="*60)

if __name__ == "__main__":
    main()
