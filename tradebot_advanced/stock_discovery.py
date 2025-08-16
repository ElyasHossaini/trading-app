# stock_discovery.py
import os
import sys
import time
import numpy as np
import pandas as pd
import requests
import logging
from dotenv import load_dotenv
import yfinance as yf
from datetime import datetime, timedelta
import concurrent.futures
import json

# Add the project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/stock_discovery.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class StockDiscovery:
    def __init__(self):
        self.discovered_stocks = set()
        self.valid_stocks = []
        self.max_workers = 20
        
    def get_sp500_stocks(self):
        """Get S&P 500 stocks from Wikipedia"""
        try:
            url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
            tables = pd.read_html(url)
            sp500_table = tables[0]
            symbols = sp500_table['Symbol'].tolist()
            logger.info(f"Found {len(symbols)} S&P 500 stocks")
            return symbols
        except Exception as e:
            logger.error(f"Failed to get S&P 500 stocks: {e}")
            return []
    
    def get_nasdaq_stocks(self):
        """Get NASDAQ stocks"""
        try:
            url = "https://www.nasdaq.com/market-activity/stocks/screener"
            # This is a simplified approach - in practice you'd need to handle pagination
            # For now, we'll use a known list of major NASDAQ stocks
            nasdaq_stocks = [
                'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX', 'AMD', 'INTC',
                'CRM', 'ADBE', 'PYPL', 'UBER', 'SHOP', 'ZM', 'ROKU', 'SPOT', 'SNAP',
                'PINS', 'BYND', 'PLTR', 'SNOW', 'CRWD', 'ZS', 'OKTA', 'TEAM', 'DOCU',
                'RBLX', 'HOOD', 'COIN', 'RIVN', 'LCID', 'NIO', 'XPEV', 'LI', 'BIDU', 'JD',
                'BABA', 'TCEHY', 'PDD', 'NTES', 'BILI', 'MSTR', 'RIOT', 'MARA'
            ]
            logger.info(f"Found {len(nasdaq_stocks)} major NASDAQ stocks")
            return nasdaq_stocks
        except Exception as e:
            logger.error(f"Failed to get NASDAQ stocks: {e}")
            return []
    
    def get_etf_stocks(self):
        """Get major ETF symbols"""
        etfs = [
            # Major ETFs
            'SPY', 'QQQ', 'IWM', 'VTI', 'VOO', 'VEA', 'VWO', 'AGG', 'TLT', 'GLD',
            'SLV', 'USO', 'XLE', 'XLF', 'XLK', 'XLV', 'XLI', 'XLP', 'XLY', 'XLU',
            'XLRE', 'XLB', 'XLC', 'XLY', 'XLF', 'XLV', 'XLI', 'XLK', 'XLP', 'XLU',
            
            # Sector ETFs
            'XLK', 'XLF', 'XLV', 'XLI', 'XLP', 'XLY', 'XLU', 'XLE', 'XLRE', 'XLB',
            
            # International ETFs
            'EFA', 'EEM', 'FXI', 'EWJ', 'EWG', 'EWU', 'EWC', 'EWA', 'EWZ', 'EWY',
            
            # Bond ETFs
            'AGG', 'TLT', 'LQD', 'HYG', 'EMB', 'TIP', 'BND', 'VCIT', 'VCSH', 'VGSH',
            
            # Commodity ETFs
            'GLD', 'SLV', 'USO', 'UNG', 'DBA', 'DBC', 'DJP', 'GSG', 'PDBC', 'COMT'
        ]
        logger.info(f"Found {len(etfs)} ETF symbols")
        return etfs
    
    def get_crypto_stocks(self):
        """Get crypto-related stocks"""
        crypto_stocks = [
            'COIN', 'MSTR', 'RIOT', 'MARA', 'HUT', 'BITF', 'CLSK', 'ARBK', 'CIFR',
            'WULF', 'SDIG', 'IREN', 'CORE', 'BTBT', 'SOS', 'MOGO', 'PYPL'
        ]
        logger.info(f"Found {len(crypto_stocks)} crypto-related stocks")
        return crypto_stocks
    
    def get_meme_stocks(self):
        """Get popular meme stocks"""
        meme_stocks = [
            'GME', 'AMC', 'KOSS', 'NOK', 'BB', 'SNDL', 'TLRY', 'ACB', 'CGC',
            'HEXO', 'APHA', 'CRON', 'OGI', 'CGC', 'TLRY', 'ACB', 'HEXO', 'APHA', 'CRON'
        ]
        logger.info(f"Found {len(meme_stocks)} meme stocks")
        return meme_stocks
    
    def get_growth_stocks(self):
        """Get popular growth stocks"""
        growth_stocks = [
            'TSLA', 'NVDA', 'AMD', 'NFLX', 'META', 'AMZN', 'GOOGL', 'AAPL', 'MSFT', 'ADBE',
            'CRM', 'PYPL', 'SHOP', 'ZM', 'ROKU', 'SPOT', 'SNAP', 'PINS', 'BYND',
            'PLTR', 'SNOW', 'CRWD', 'ZS', 'OKTA', 'TEAM', 'DOCU', 'RBLX', 'HOOD', 'COIN',
            'RIVN', 'LCID', 'NIO', 'XPEV', 'LI', 'BIDU', 'JD', 'BABA', 'TCEHY', 'PDD',
            'NTES', 'BILI', 'ETSY', 'MTCH', 'ZM', 'ROKU', 'SPOT', 'SNAP', 'PINS'
        ]
        logger.info(f"Found {len(growth_stocks)} growth stocks")
        return growth_stocks
    
    def get_all_stocks_from_sources(self):
        """Get stocks from all sources"""
        logger.info("Discovering stocks from multiple sources...")
        
        all_stocks = set()
        
        # Add stocks from different sources
        sources = [
            self.get_sp500_stocks(),
            self.get_nasdaq_stocks(),
            self.get_etf_stocks(),
            self.get_crypto_stocks(),
            self.get_meme_stocks(),
            self.get_growth_stocks()
        ]
        
        for source_stocks in sources:
            all_stocks.update(source_stocks)
        
        # Remove duplicates and invalid symbols
        valid_stocks = []
        for symbol in all_stocks:
            if symbol and len(symbol) <= 5 and symbol.isalpha():
                valid_stocks.append(symbol)
        
        logger.info(f"Total unique stocks discovered: {len(valid_stocks)}")
        return valid_stocks
    
    def validate_stock(self, symbol):
        """Validate if a stock symbol is valid and has data"""
        try:
            stock = yf.Ticker(symbol)
            info = stock.info
            
            # Check if stock has basic info
            if not info or 'regularMarketPrice' not in info:
                return None
            
            # Check if stock is actively traded
            if info.get('regularMarketPrice', 0) <= 0:
                return None
            
            # Check market cap (minimum $50M)
            market_cap = info.get('marketCap', 0)
            if market_cap < 50000000:  # $50M minimum
                return None
            
            # Check volume (minimum 100K daily volume)
            avg_volume = info.get('averageVolume', 0)
            if avg_volume < 100000:
                return None
            
            return {
                'symbol': symbol,
                'name': info.get('longName', 'Unknown'),
                'market_cap': market_cap,
                'avg_volume': avg_volume,
                'price': info.get('regularMarketPrice', 0),
                'sector': info.get('sector', 'Unknown'),
                'industry': info.get('industry', 'Unknown')
            }
            
        except Exception as e:
            return None
    
    def validate_stocks_parallel(self, symbols):
        """Validate multiple stocks in parallel"""
        logger.info(f"Validating {len(symbols)} stocks...")
        
        valid_stocks = []
        processed = 0
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_symbol = {executor.submit(self.validate_stock, symbol): symbol for symbol in symbols}
            
            for future in concurrent.futures.as_completed(future_to_symbol):
                processed += 1
                if processed % 50 == 0:
                    logger.info(f"Validated {processed}/{len(symbols)} stocks...")
                
                try:
                    result = future.result()
                    if result:
                        valid_stocks.append(result)
                except Exception as e:
                    symbol = future_to_symbol[future]
                    logger.debug(f"Error validating {symbol}: {e}")
        
        logger.info(f"Validation complete: {len(valid_stocks)} valid stocks out of {len(symbols)}")
        return valid_stocks
    
    def discover_all_stocks(self):
        """Main method to discover all stocks"""
        logger.info("Starting comprehensive stock discovery...")
        
        # Get stocks from all sources
        all_symbols = self.get_all_stocks_from_sources()
        
        # Validate stocks
        valid_stocks = self.validate_stocks_parallel(all_symbols)
        
        # Sort by market cap
        valid_stocks.sort(key=lambda x: x['market_cap'], reverse=True)
        
        # Save to file
        df = pd.DataFrame(valid_stocks)
        df.to_csv('data/discovered_stocks.csv', index=False)
        
        logger.info(f"Stock discovery complete!")
        logger.info(f"Discovered {len(valid_stocks)} valid stocks")
        logger.info(f"Results saved to data/discovered_stocks.csv")
        
        # Show top stocks by market cap
        logger.info("\nTop 20 stocks by market cap:")
        for i, stock in enumerate(valid_stocks[:20]):
            logger.info(f"  {i+1}. {stock['symbol']} - {stock['name']} - ${stock['market_cap']:,.0f}")
        
        return valid_stocks
    
    def generate_stock_universe_file(self):
        """Generate a comprehensive stock universe file"""
        stocks = self.discover_all_stocks()
        
        # Create different categories
        categories = {
            'large_cap': [s for s in stocks if s['market_cap'] > 10000000000],  # >$10B
            'mid_cap': [s for s in stocks if 2000000000 <= s['market_cap'] <= 10000000000],  # $2B-$10B
            'small_cap': [s for s in stocks if s['market_cap'] < 2000000000],  # <$2B
            'high_volume': [s for s in stocks if s['avg_volume'] > 1000000],  # >1M volume
            'tech': [s for s in stocks if 'Technology' in s.get('sector', '')],
            'finance': [s for s in stocks if 'Financial' in s.get('sector', '')],
            'healthcare': [s for s in stocks if 'Healthcare' in s.get('sector', '')]
        }
        
        # Save categorized stocks
        universe_data = {
            'all_stocks': [s['symbol'] for s in stocks],
            'categories': {k: [s['symbol'] for s in v] for k, v in categories.items()},
            'stock_details': {s['symbol']: s for s in stocks}
        }
        
        with open('data/stock_universe.json', 'w') as f:
            json.dump(universe_data, f, indent=2)
        
        logger.info(f"Stock universe saved to data/stock_universe.json")
        logger.info(f"Categories: {list(categories.keys())}")
        
        return universe_data

def main():
    discovery = StockDiscovery()
    universe = discovery.generate_stock_universe_file()
    
    logger.info("\n" + "="*60)
    logger.info("STOCK DISCOVERY COMPLETE")
    logger.info("="*60)
    logger.info(f"Total stocks: {len(universe['all_stocks'])}")
    for category, symbols in universe['categories'].items():
        logger.info(f"{category}: {len(symbols)} stocks")
    logger.info("="*60)

if __name__ == "__main__":
    main()
