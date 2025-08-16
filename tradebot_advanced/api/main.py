# api/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import os
load_dotenv()
app = FastAPI()

class OrderReq(BaseModel):
    symbol: str
    notional: float
    dry_run: bool = True
    passphrase: str = None

@app.post('/orders')
def orders(req: OrderReq):
    if os.getenv('KILLED','false').lower()=='true':
        raise HTTPException(403, 'System killed')
    if not req.dry_run:
        if req.passphrase != os.getenv('ORDER_PASSPHRASE'):
            raise HTTPException(401, 'Invalid passphrase')
        # call IBKR client here (careful)
        from .ibkr_client import submit_order_notional
        resp = submit_order_notional(req.symbol, req.notional)
        return {'status':'submitted','raw': str(resp) if resp else 'Failed'}
    return {'status':'dry-run','order':req.dict()}

@app.get('/account')
def get_account():
    """Get account information"""
    from .ibkr_client import get_account
    account = get_account()
    return {'account': account}

@app.get('/positions')
def get_positions():
    """Get current positions"""
    from .ibkr_client import ibkr_client
    positions = ibkr_client.get_positions()
    return {'positions': positions}

@app.get('/quotes/{symbol}')
def get_quote(symbol: str):
    """Get current quote for a symbol"""
    from .ibkr_client import ibkr_client
    quote = ibkr_client.get_quote(symbol)
    return {'quote': quote}

@app.get('/status')
def get_status():
    """Get IBKR connection status"""
    from .ibkr_client import ibkr_client
    return {'connected': ibkr_client.is_connected()}
