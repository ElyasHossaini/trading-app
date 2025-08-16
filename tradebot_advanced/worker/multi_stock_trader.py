# multi_stock_trader.py
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import logging
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor
import threading

# Add the project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/multi_stock_trading.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class MultiStockTrader:
    def __init__(self):
        # Popular stocks to trade (you can modify this list)
        self.stock_universe = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX',
            'AMD', 'INTC', 'CRM', 'ADBE', 'PYPL', 'UBER', 'SHOP', 'SQ',
            'ZM', 'ROKU', 'SPOT', 'SNAP', 'TWTR', 'PINS', 'BYND', 'PLTR'
        ]
        
        # Trading parameters
        self.max_positions = 5  # Maximum number of stocks to hold at once
        self.position_size = 1000  # Dollar amount per position
        self.min_confidence = 0.6  # Minimum confidence to make a trade
        self.max_risk_per_stock = 0.02  # 2% max loss per stock
        
        # Load models
        self.mlp_model = None
        self.ppo_policy = None
        self.load_models()
        
        # Portfolio tracking
        self.positions = {}  # Current positions
        self.trade_history = []
        
        # IBKR client
        self.ibkr_available = False
        self.setup_ibkr()
    
    def load_models(self):
        """Load MLP and PPO models"""
        try:
            from models.signal_model import MLP
            checkpoint_path = os.getenv('DEMO_MLP_CHECKPOINT', 'checkpoints/mlp_prod_checkpoint.pth')
            
            if os.path.exists(checkpoint_path):
                ck = torch.load(checkpoint_path, map_location='cpu')
                mlp_cols = ck.get('feature_cols', [])
                if mlp_cols:
                    self.mlp_model = MLP(len(mlp_cols))
                    self.mlp_model.load_state_dict(ck['model_state_dict'])
                    self.mlp_model.eval()
                    logger.info(f"MLP model loaded with {len(mlp_cols)} features")
            
            from stable_baselines3 import PPO
            ppo_path = os.getenv('DEMO_PPO_POLICY', 'checkpoints/ppo_prod_policy.zip')
            if os.path.exists(ppo_path):
                self.ppo_policy = PPO.load(ppo_path)
                logger.info("PPO policy loaded")
                
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
    
    def setup_ibkr(self):
        """Setup IBKR connection"""
        try:
            from api.ibkr_client import ibkr_client
            self.ibkr_available = ibkr_client.is_connected()
            logger.info(f"IBKR available: {self.ibkr_available}")
        except Exception as e:
            logger.warning(f"IBKR not available: {e}")
    
    def get_market_data(self, symbol):
        """Get market data for a symbol (simplified - you'd use real API)"""
        try:
            # For demo, use toy data - in real implementation, use market data API
            df = pd.read_csv('data/TOY_1m.csv', parse_dates=['timestamp'])
            return df
        except Exception as e:
            logger.error(f"Failed to get data for {symbol}: {e}")
            return None
    
    def analyze_stock(self, symbol):
        """Analyze a single stock and return trading decision"""
        try:
            df = self.get_market_data(symbol)
            if df is None:
                return None
            
            # Feature engineering
            from models.signal_model import make_features_from_df
            X, y, feature_cols = make_features_from_df(df)
            
            # MLP prediction
            mlp_prob = 0.5
            if self.mlp_model is not None:
                with torch.no_grad():
                    features = torch.tensor(X[-1], dtype=torch.float32).unsqueeze(0)
                    out = self.mlp_model(features).item()
                    mlp_prob = 1/(1+np.exp(-out))
            
            # PPO prediction
            ppo_action = 'HOLD'
            if self.ppo_policy is not None:
                try:
                    prices = df['close'].values[-6:]
                    norm = (prices/prices[0]) - 1
                    obs = norm.astype(np.float32)
                    a, _ = self.ppo_policy.predict(obs, deterministic=True)
                    ppo_action = {0:'SELL',1:'HOLD',2:'BUY'}.get(int(a), 'HOLD')
                except:
                    pass
            
            # Decision logic
            confidence = abs(mlp_prob - 0.5) * 2
            
            if mlp_prob > 0.65 and ppo_action == 'BUY' and confidence > self.min_confidence:
                decision = 'BUY'
            elif mlp_prob < 0.35 and ppo_action == 'SELL' and confidence > self.min_confidence:
                decision = 'SELL'
            else:
                decision = 'HOLD'
            
            return {
                'symbol': symbol,
                'mlp_prob': mlp_prob,
                'ppo_action': ppo_action,
                'decision': decision,
                'confidence': confidence,
                'current_price': df['close'].iloc[-1] if len(df) > 0 else 0
            }
            
        except Exception as e:
            logger.error(f"Error analyzing {symbol}: {e}")
            return None
    
    def portfolio_management(self):
        """Manage portfolio - decide which stocks to buy/sell"""
        logger.info("Starting portfolio analysis...")
        
        # Analyze all stocks
        analysis_results = []
        for symbol in self.stock_universe:
            result = self.analyze_stock(symbol)
            if result and result['decision'] != 'HOLD':
                analysis_results.append(result)
        
        # Sort by confidence (highest first)
        analysis_results.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Portfolio decisions
        current_positions = len(self.positions)
        
        # Sell decisions
        for symbol in list(self.positions.keys()):
            result = self.analyze_stock(symbol)
            if result and result['decision'] == 'SELL':
                self.execute_trade(symbol, 'SELL', result['confidence'])
                del self.positions[symbol]
        
        # Buy decisions (respect max positions)
        available_slots = self.max_positions - len(self.positions)
        for result in analysis_results:
            if result['decision'] == 'BUY' and available_slots > 0:
                if result['symbol'] not in self.positions:
                    self.execute_trade(result['symbol'], 'BUY', result['confidence'])
                    self.positions[result['symbol']] = {
                        'entry_price': result['current_price'],
                        'entry_time': time.time(),
                        'confidence': result['confidence']
                    }
                    available_slots -= 1
        
        logger.info(f"Portfolio: {len(self.positions)} positions, {available_slots} slots available")
    
    def execute_trade(self, symbol, action, confidence):
        """Execute a trade"""
        paper_mode = os.getenv('PAPER_MODE', 'true').lower() == 'true'
        
        if paper_mode:
            logger.info(f"PAPER: {action} {symbol} (confidence: {confidence:.3f})")
        else:
            if self.ibkr_available:
                try:
                    from api.ibkr_client import submit_order_notional
                    order_size = self.position_size * confidence
                    result = submit_order_notional(symbol, order_size, action.lower())
                    if result:
                        logger.info(f"LIVE: {action} {symbol} ${order_size:.2f} - SUCCESS")
                    else:
                        logger.error(f"LIVE: {action} {symbol} - FAILED")
                except Exception as e:
                    logger.error(f"LIVE: Error executing {action} for {symbol}: {e}")
        
        # Log trade
        self.trade_history.append({
            'timestamp': time.time(),
            'symbol': symbol,
            'action': action,
            'confidence': confidence,
            'paper_mode': paper_mode
        })
    
    def run(self):
        """Main trading loop"""
        logger.info(f"Starting Multi-Stock Trader with {len(self.stock_universe)} stocks")
        logger.info(f"Max positions: {self.max_positions}, Position size: ${self.position_size}")
        
        while True:
            try:
                self.portfolio_management()
                
                # Wait before next analysis
                poll_seconds = int(os.getenv('TRADE_POLL_SECONDS', '300'))  # 5 minutes
                logger.info(f"Waiting {poll_seconds} seconds before next analysis...")
                time.sleep(poll_seconds)
                
            except KeyboardInterrupt:
                logger.info("Multi-stock trader stopped by user")
                break
            except Exception as e:
                logger.error(f"Unexpected error: {e}")
                time.sleep(60)

def main():
    trader = MultiStockTrader()
    trader.run()

if __name__ == "__main__":
    main()
