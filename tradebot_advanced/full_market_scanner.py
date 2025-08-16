# full_market_scanner.py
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
import concurrent.futures
import threading
from queue import Queue

# Add the project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/full_market_scanner.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class FullMarketScanner:
    def __init__(self):
        # Load models
        self.mlp_model = None
        self.ppo_policy = None
        self.load_models()
        
        # Scanning parameters
        self.min_volume = 500000  # Lower volume threshold for more stocks
        self.min_market_cap = 100000000  # $100M minimum (much lower)
        self.max_workers = 10  # Parallel processing
        self.scan_interval = 600  # 10 minutes between scans
        
        # Market data sources
        self.market_data = {}
        self.opportunities_queue = Queue()
        
        # Get all available stocks
        self.all_stocks = self.get_all_stocks()
        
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
    
    def get_all_stocks(self):
        """Get comprehensive list of all stocks from discovered universe"""
        logger.info("Loading comprehensive stock universe from discovery...")
        
        try:
            # Try to load from discovered stock universe
            import json
            with open('data/stock_universe.json', 'r') as f:
                universe_data = json.load(f)
            
            all_stocks = universe_data['all_stocks']
            logger.info(f"Loaded {len(all_stocks)} stocks from discovered universe")
            return all_stocks
            
        except Exception as e:
            logger.warning(f"Could not load stock universe, using fallback list: {e}")
            
            # Fallback to hardcoded list
            fallback_stocks = [
                # Major stocks (removed delisted ones)
                'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX', 'AMD', 'INTC',
                'JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'USB', 'PNC', 'TFC', 'COF',
                'JNJ', 'PFE', 'UNH', 'ABBV', 'MRK', 'TMO', 'ABT', 'DHR', 'BMY', 'AMGN',
                'PG', 'KO', 'PEP', 'WMT', 'HD', 'MCD', 'DIS', 'NKE', 'SBUX', 'TGT',
                'XOM', 'CVX', 'COP', 'EOG', 'SLB', 'PSX', 'VLO', 'MPC', 'OXY', 'HAL',
                'BA', 'CAT', 'MMM', 'GE', 'HON', 'UPS', 'FDX', 'LMT', 'RTX', 'DE',
                'CRM', 'ADBE', 'PYPL', 'UBER', 'SHOP', 'ZM', 'ROKU', 'SPOT', 'SNAP',
                'PINS', 'BYND', 'PLTR', 'SNOW', 'CRWD', 'ZS', 'OKTA', 'TEAM', 'DOCU',
                'RBLX', 'HOOD', 'COIN', 'RIVN', 'LCID', 'NIO', 'XPEV', 'LI', 'BIDU', 'JD',
                'BABA', 'TCEHY', 'PDD', 'NTES', 'BILI', 'MSTR', 'RIOT', 'MARA',
                'GME', 'AMC', 'KOSS', 'NOK', 'BB', 'SNDL', 'TLRY', 'ACB', 'CGC',
                'SPY', 'QQQ', 'IWM', 'VTI', 'VOO', 'VEA', 'VWO', 'AGG', 'TLT', 'GLD',
                'SLV', 'USO', 'XLE', 'XLF', 'XLK', 'XLV', 'XLI', 'XLP', 'XLY', 'XLU'
            ]
            
            logger.info(f"Using fallback list with {len(fallback_stocks)} stocks")
            return fallback_stocks
    
    def get_stock_data(self, symbol, period='5d', interval='1m'):
        """Get stock data using yfinance with error handling"""
        try:
            stock = yf.Ticker(symbol)
            hist = stock.history(period=period, interval=interval)
            
            if len(hist) < 10:  # Need minimum data
                return None
                
            # Get basic info
            try:
                info = stock.info
                market_cap = info.get('marketCap', 0)
                avg_volume = info.get('averageVolume', 0)
                
                # Filter by criteria
                if market_cap < self.min_market_cap or avg_volume < self.min_volume:
                    return None
                    
            except:
                # If we can't get info, still try to analyze
                pass
                
            return hist
            
        except Exception as e:
            return None
    
    def analyze_stock(self, symbol):
        """Analyze a single stock"""
        try:
            df = self.get_stock_data(symbol)
            if df is None:
                return None
            
            # Convert to expected format
            df = df.reset_index()
            
            # Handle yfinance column names
            column_mapping = {
                'Date': 'timestamp',
                'Datetime': 'timestamp',
                'Open': 'open',
                'High': 'high', 
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume'
            }
            
            # Rename columns if needed
            for old_col, new_col in column_mapping.items():
                if old_col in df.columns:
                    df = df.rename(columns={old_col: new_col})
            
            # Make sure we have the required columns
            required_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            if not all(col in df.columns for col in required_cols):
                logger.warning(f"Missing required columns for {symbol}. Available: {list(df.columns)}")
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
            
            # Calculate additional metrics
            current_price = df['close'].iloc[-1]
            price_change = (current_price - df['close'].iloc[-2]) / df['close'].iloc[-2]
            volume_change = (df['volume'].iloc[-1] - df['volume'].iloc[-2]) / df['volume'].iloc[-2]
            
            # Decision logic (very lenient thresholds for demo)
            confidence = abs(mlp_prob - 0.5) * 2
            
            # Log some debug info for first few stocks
            if symbol in ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'NVDA']:
                logger.info(f"DEBUG {symbol}: MLP={mlp_prob:.3f}, PPO={ppo_action}, Confidence={confidence:.3f}")
            
            if mlp_prob > 0.52 and ppo_action == 'BUY':
                decision = 'BUY'
            elif mlp_prob < 0.48 and ppo_action == 'SELL':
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
            return None
    
    def analyze_stock_worker(self, symbol):
        """Worker function for parallel stock analysis"""
        result = self.analyze_stock(symbol)
        if result and result['decision'] != 'HOLD':
            self.opportunities_queue.put(result)
            logger.info(f"Opportunity: {result['symbol']} - {result['decision']} (confidence: {result['confidence']:.3f})")
    
    def scan_full_market(self):
        """Scan the entire market using parallel processing"""
        logger.info(f"Starting full market scan of {len(self.all_stocks)} stocks...")
        
        opportunities = []
        processed = 0
        
        # Use ThreadPoolExecutor for parallel processing
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all stock analysis tasks
            future_to_symbol = {executor.submit(self.analyze_stock_worker, symbol): symbol 
                              for symbol in self.all_stocks}
            
            # Process completed tasks
            for future in concurrent.futures.as_completed(future_to_symbol):
                processed += 1
                if processed % 50 == 0:
                    logger.info(f"Processed {processed}/{len(self.all_stocks)} stocks...")
                
                try:
                    future.result()  # This will raise any exceptions
                except Exception as e:
                    symbol = future_to_symbol[future]
                    logger.debug(f"Error processing {symbol}: {e}")
        
        # Collect all opportunities from queue
        while not self.opportunities_queue.empty():
            opportunities.append(self.opportunities_queue.get())
        
        # Sort by confidence
        opportunities.sort(key=lambda x: x['confidence'], reverse=True)
        
        logger.info(f"Full market scan complete: {len(opportunities)} opportunities found out of {len(self.all_stocks)} stocks")
        
        return opportunities
    
    def generate_full_report(self, opportunities):
        """Generate comprehensive market report"""
        if not opportunities:
            logger.info("No trading opportunities found in full market scan")
            return
        
        logger.info("\n" + "="*80)
        logger.info("FULL MARKET SCAN REPORT")
        logger.info("="*80)
        
        # Group by decision
        buy_opportunities = [o for o in opportunities if o['decision'] == 'BUY']
        sell_opportunities = [o for o in opportunities if o['decision'] == 'SELL']
        
        logger.info(f"BUY Opportunities: {len(buy_opportunities)}")
        for i, opp in enumerate(buy_opportunities[:10]):  # Top 10
            logger.info(f"  {i+1}. {opp['symbol']} - Confidence: {opp['confidence']:.3f}, Price: ${opp['current_price']:.2f}, Change: {opp['price_change']:.2%}")
        
        logger.info(f"\nSELL Opportunities: {len(sell_opportunities)}")
        for i, opp in enumerate(sell_opportunities[:10]):  # Top 10
            logger.info(f"  {i+1}. {opp['symbol']} - Confidence: {opp['confidence']:.3f}, Price: ${opp['current_price']:.2f}, Change: {opp['price_change']:.2%}")
        
        # Save opportunities to file
        if opportunities:
            df = pd.DataFrame(opportunities)
            df.to_csv('data/full_market_opportunities.csv', index=False)
            logger.info(f"\nSaved {len(opportunities)} opportunities to data/full_market_opportunities.csv")
        
        logger.info("="*80)
    
    def run_continuous_full_scan(self):
        """Run continuous full market scanning"""
        logger.info("Starting continuous FULL market scanner...")
        logger.info(f"Scanning {len(self.all_stocks)} stocks across entire market")
        logger.info(f"Using {self.max_workers} parallel workers")
        
        while True:
            try:
                start_time = time.time()
                opportunities = self.scan_full_market()
                scan_time = time.time() - start_time
                
                self.generate_full_report(opportunities)
                
                logger.info(f"Scan completed in {scan_time:.1f} seconds")
                logger.info(f"Next full market scan in {self.scan_interval} seconds...")
                time.sleep(self.scan_interval)
                
            except KeyboardInterrupt:
                logger.info("Full market scanner stopped by user")
                break
            except Exception as e:
                logger.error(f"Error in full market scan: {e}")
                time.sleep(60)

def main():
    scanner = FullMarketScanner()
    scanner.run_continuous_full_scan()

if __name__ == "__main__":
    main()
