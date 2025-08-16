# api/ibkr_client.py
import os
import time
from dotenv import load_dotenv
load_dotenv()

try:
    from ib_insync import *
except ImportError:
    print("Warning: ib_insync not installed. Install with: pip install ib_insync")
    IB = None

class IBKRClient:
    def __init__(self):
        self.ib = None
        self.host = os.getenv('IB_HOST', '127.0.0.1')
        self.port = int(os.getenv('IB_PORT', '7497'))
        self.client_id = int(os.getenv('IB_CLIENT_ID', '1'))
        self.account = os.getenv('IB_ACCOUNT')
        
        if IB is None:
            print("Warning: IB_insync not available")
            return
            
        try:
            self.ib = IB()
            self._connect()
        except Exception as e:
            print(f"Failed to initialize IBKR client: {e}")
    
    def _connect(self):
        """Connect to Interactive Brokers TWS/Gateway"""
        if not self.ib:
            return False
            
        try:
            self.ib.connect(self.host, self.port, clientId=self.client_id)
            print(f"Successfully connected to IBKR at {self.host}:{self.port}")
            return True
        except Exception as e:
            print(f"Connection failed: {e}")
            print("Make sure TWS or IB Gateway is running and API connections are enabled")
            return False
    
    def is_connected(self):
        """Check if connected to IBKR"""
        return self.ib and self.ib.isConnected()
    
    def get_account(self):
        """Get account information"""
        if not self.is_connected():
            return None
            
        try:
            # Get account summary
            account_values = self.ib.accountSummary()
            account_info = {}
            
            for value in account_values:
                if value.account == self.account:
                    account_info[value.tag] = value.value
            
            # Get buying power
            if 'BuyingPower' in account_info:
                account_info['buying_power'] = float(account_info['BuyingPower'])
            else:
                account_info['buying_power'] = 0.0
                
            return account_info
        except Exception as e:
            print(f"Failed to get account: {e}")
            return None
    
    def get_quote(self, symbol):
        """Get current quote for a symbol"""
        if not self.is_connected():
            return None
            
        try:
            # Create contract
            contract = Stock(symbol, 'SMART', 'USD')
            self.ib.qualifyContracts(contract)
            
            # Request market data
            ticker = self.ib.reqMktData(contract)
            self.ib.sleep(1)  # Wait for data
            
            if ticker.marketPrice():
                return {
                    'symbol': symbol,
                    'price': ticker.marketPrice(),
                    'bid': ticker.bid,
                    'ask': ticker.ask,
                    'volume': ticker.volume
                }
            else:
                print(f"No market data available for {symbol}")
                return None
                
        except Exception as e:
            print(f"Failed to get quote for {symbol}: {e}")
            return None
    
    def submit_order(self, symbol, quantity, side='buy', order_type='market'):
        """Submit a trading order"""
        if not self.is_connected():
            print("IBKR client not connected")
            return None
            
        try:
            # Create contract
            contract = Stock(symbol, 'SMART', 'USD')
            self.ib.qualifyContracts(contract)
            
            # Create order
            if order_type.lower() == 'market':
                order = MarketOrder(side.upper(), quantity)
            elif order_type.lower() == 'limit':
                # For limit orders, you'd need to specify price
                order = LimitOrder(side.upper(), quantity, 0.0)  # Price would need to be set
            else:
                order = MarketOrder(side.upper(), quantity)
            
            # Submit order
            trade = self.ib.placeOrder(contract, order)
            self.ib.sleep(1)  # Wait for order status
            
            print(f"Order submitted: {trade.order.orderId}")
            return {
                'order_id': trade.order.orderId,
                'status': trade.orderStatus.status,
                'filled': trade.orderStatus.filled,
                'remaining': trade.orderStatus.remaining
            }
            
        except Exception as e:
            print(f"Failed to submit order: {e}")
            return None
    
    def get_positions(self):
        """Get current positions"""
        if not self.is_connected():
            return []
            
        try:
            positions = self.ib.positions()
            position_list = []
            
            for position in positions:
                if position.account == self.account:
                    position_list.append({
                        'symbol': position.contract.symbol,
                        'quantity': position.position,
                        'avg_cost': position.avgCost
                    })
            
            return position_list
        except Exception as e:
            print(f"Failed to get positions: {e}")
            return []
    
    def get_order_history(self):
        """Get order history"""
        if not self.is_connected():
            return []
            
        try:
            # Get completed orders
            trades = self.ib.trades()
            order_history = []
            
            for trade in trades:
                if trade.order.orderId:  # Only completed trades
                    order_history.append({
                        'order_id': trade.order.orderId,
                        'symbol': trade.contract.symbol,
                        'side': trade.order.action,
                        'quantity': trade.order.totalQuantity,
                        'status': trade.orderStatus.status,
                        'filled': trade.orderStatus.filled,
                        'avg_fill_price': trade.orderStatus.avgFillPrice
                    })
            
            return order_history
        except Exception as e:
            print(f"Failed to get order history: {e}")
            return []
    
    def disconnect(self):
        """Disconnect from IBKR"""
        if self.ib and self.is_connected():
            self.ib.disconnect()
            print("Disconnected from IBKR")

# Global client instance
ibkr_client = IBKRClient()

def submit_order_notional(symbol, notional, side='buy'):
    """Submit order with notional value (converts to quantity)"""
    if not ibkr_client.is_connected():
        print("IBKR client not connected")
        return None
    
    try:
        # Get current quote to calculate quantity
        quote = ibkr_client.get_quote(symbol)
        if not quote:
            print(f"Could not get quote for {symbol}")
            return None
        
        # Calculate quantity based on notional value
        price = quote.get('price', 0)
        if price <= 0:
            print(f"Invalid price for {symbol}: {price}")
            return None
        
        quantity = int(notional / price)  # Round down to whole shares
        if quantity <= 0:
            print(f"Calculated quantity too small: {quantity}")
            return None
        
        return ibkr_client.submit_order(symbol, quantity, side)
        
    except Exception as e:
        print(f"Error submitting order: {e}")
        return None

def get_account():
    """Get account information"""
    return ibkr_client.get_account()

def disconnect():
    """Disconnect from IBKR"""
    ibkr_client.disconnect()
