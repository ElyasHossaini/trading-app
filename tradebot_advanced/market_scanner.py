# market_scanner.py
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import logging
from dotenv import load_dotenv
import yfinance as yf
from datetime import datetime, timedelta

# Add the project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/market_scanner.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class MarketScanner:
    def __init__(self):
        # Market sectors to scan
        self.sectors = {
            'Technology': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX', 'AMD', 'INTC'],
            'Finance': ['JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'USB', 'PNC', 'TFC', 'COF'],
            'Healthcare': ['JNJ', 'PFE', 'UNH', 'ABBV', 'MRK', 'TMO', 'ABT', 'DHR', 'BMY', 'AMGN'],
            'Consumer': ['PG', 'KO', 'PEP', 'WMT', 'HD', 'MCD', 'DIS', 'NKE', 'SBUX', 'TGT'],
            'Energy': ['XOM', 'CVX', 'COP', 'EOG', 'SLB', 'PSX', 'VLO', 'MPC', 'OXY', 'HAL'],
            'Industrial': ['BA', 'CAT', 'MMM', 'GE', 'HON', 'UPS', 'FDX', 'LMT', 'RTX', 'DE']
        }
        
        # Load models
        self.mlp_model = None
        self.ppo_policy = None
        self.load_models()
        
        # Scanning parameters
        self.min_volume = 1000000  # Minimum daily volume
        self.min_market_cap = 1000000000  # $1B minimum market cap
        self.scan_interval = 10  # 5 minutes between scans
        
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
    
    def get_stock_data(self, symbol, period='5d', interval='1m'):
        """Get stock data using yfinance"""
        try:
            stock = yf.Ticker(symbol)
            hist = stock.history(period=period, interval=interval)
            
            if len(hist) < 10:  # Need minimum data
                return None
                
            # Get basic info
            info = stock.info
            market_cap = info.get('marketCap', 0)
            avg_volume = info.get('averageVolume', 0)
            
            # Filter by criteria
            if market_cap < self.min_market_cap or avg_volume < self.min_volume:
                return None
                
            return hist
            
        except Exception as e:
            logger.debug(f"Failed to get data for {symbol}: {e}")
            return None
    
    def analyze_stock(self, symbol):
        """Analyze a single stock"""
        try:
            df = self.get_stock_data(symbol)
            if df is None:
                return None
            
            # Convert to expected format
            df = df.reset_index()
            df.columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            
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
            
            # Calculate additional metrics
            current_price = df['close'].iloc[-1]
            price_change = (current_price - df['close'].iloc[-2]) / df['close'].iloc[-2]
            volume_change = (df['volume'].iloc[-1] - df['volume'].iloc[-2]) / df['volume'].iloc[-2]
            
            # Decision logic
            confidence = abs(mlp_prob - 0.5) * 2
            
            if mlp_prob > 0.65 and ppo_action == 'BUY':
                decision = 'BUY'
            elif mlp_prob < 0.35 and ppo_action == 'SELL':
                decision = 'SELL'
            else:
                decision = 'HOLD'
            
            return {
                'symbol': symbol,
                'mlp_prob': mlp_prob,
                'ppo_action': ppo_action,
                'decision': decision,
                'confidence': confidence,
                'current_price': current_price,
                'price_change': price_change,
                'volume_change': volume_change,
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.debug(f"Error analyzing {symbol}: {e}")
            return None
    
    def scan_market(self):
        """Scan the entire market for opportunities"""
        logger.info("Starting market scan...")
        
        opportunities = []
        total_stocks = 0
        
        for sector, stocks in self.sectors.items():
            logger.info(f"Scanning {sector} sector...")
            
            for symbol in stocks:
                total_stocks += 1
                result = self.analyze_stock(symbol)
                
                if result and result['decision'] != 'HOLD':
                    result['sector'] = sector
                    opportunities.append(result)
                    
                    logger.info(f"Opportunity: {result['symbol']} ({sector}) - {result['decision']} (confidence: {result['confidence']:.3f})")
        
        # Sort opportunities by confidence
        opportunities.sort(key=lambda x: x['confidence'], reverse=True)
        
        logger.info(f"Scan complete: {len(opportunities)} opportunities found out of {total_stocks} stocks")
        
        return opportunities
    
    def generate_report(self, opportunities):
        """Generate a market report"""
        if not opportunities:
            logger.info("No trading opportunities found")
            return
        
        logger.info("\n" + "="*60)
        logger.info("MARKET SCAN REPORT")
        logger.info("="*60)
        
        # Group by decision
        buy_opportunities = [o for o in opportunities if o['decision'] == 'BUY']
        sell_opportunities = [o for o in opportunities if o['decision'] == 'SELL']
        
        logger.info(f"BUY Opportunities: {len(buy_opportunities)}")
        for opp in buy_opportunities[:5]:  # Top 5
            logger.info(f"  {opp['symbol']} ({opp['sector']}) - Confidence: {opp['confidence']:.3f}, Price: ${opp['current_price']:.2f}")
        
        logger.info(f"\nSELL Opportunities: {len(sell_opportunities)}")
        for opp in sell_opportunities[:5]:  # Top 5
            logger.info(f"  {opp['symbol']} ({opp['sector']}) - Confidence: {opp['confidence']:.3f}, Price: ${opp['current_price']:.2f}")
        
        # Sector analysis
        sector_counts = {}
        for opp in opportunities:
            sector = opp['sector']
            sector_counts[sector] = sector_counts.get(sector, 0) + 1
        
        logger.info(f"\nSector Breakdown:")
        for sector, count in sorted(sector_counts.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {sector}: {count} opportunities")
        
        logger.info("="*60)
    
    def run_continuous_scan(self):
        """Run continuous market scanning"""
        logger.info("Starting continuous market scanner...")
        logger.info(f"Scanning {sum(len(stocks) for stocks in self.sectors.values())} stocks across {len(self.sectors)} sectors")
        
        while True:
            try:
                opportunities = self.scan_market()
                self.generate_report(opportunities)
                
                logger.info(f"Next scan in {self.scan_interval} seconds...")
                time.sleep(self.scan_interval)
                
            except KeyboardInterrupt:
                logger.info("Market scanner stopped by user")
                break
            except Exception as e:
                logger.error(f"Error in market scan: {e}")
                time.sleep(60)

def main():
    scanner = MarketScanner()
    scanner.run_continuous_scan()

if __name__ == "__main__":
    main()
