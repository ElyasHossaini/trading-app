# 🌍 Interactive Brokers (IBKR) Setup Guide

This guide is for setting up the trading bot with Interactive Brokers (IBKR), which is available worldwide and provides comprehensive trading capabilities.

## 📋 Prerequisites

1. **IBKR Account**: You need an Interactive Brokers account
2. **TWS or IB Gateway**: Trader Workstation (TWS) or IB Gateway must be installed and running
3. **API Access**: API connections must be enabled in TWS/Gateway
4. **Market Data**: Ensure you have market data subscriptions for the symbols you want to trade

## 🔧 IBKR Setup

### 1. Create IBKR Account

1. Visit [interactivebrokers.com](https://interactivebrokers.com)
2. Sign up for a new account (Individual, Joint, or IRA)
3. Complete identity verification and account funding
4. Choose between IBKR Pro or IBKR Lite (Pro recommended for active trading)

### 2. Install TWS or IB Gateway

#### Option A: Trader Workstation (TWS)
1. Download TWS from [IBKR website](https://www.interactivebrokers.com/en/trading/tws.php)
2. Install and launch TWS
3. Log in with your IBKR credentials

#### Option B: IB Gateway (Recommended for automated trading)
1. Download IB Gateway from [IBKR website](https://www.interactivebrokers.com/en/trading/ib-api.php)
2. Install and launch IB Gateway
3. Log in with your IBKR credentials

### 3. Configure API Access

#### In TWS:
1. Go to **Edit** → **Global Configuration**
2. Navigate to **API** → **Settings**
3. Enable **Enable ActiveX and Socket Clients**
4. Set **Socket port** to `7497` (TWS) or `4001` (Gateway)
5. Add your local IP to **Trusted IPs** if needed

#### In IB Gateway:
1. Go to **Configure** → **API** → **Settings**
2. Enable **Enable ActiveX and Socket Clients**
3. Set **Socket port** to `4001`
4. Configure **Trusted IPs** as needed

### 4. Get Your Account Information

1. **Account ID**: Found in TWS/Gateway under **Account** tab
2. **Client ID**: Use `1` for the first connection (increment for multiple connections)
3. **Host**: `127.0.0.1` for local connections
4. **Port**: `7497` for TWS, `4001` for Gateway

### 5. Configure Environment Variables

Copy `.env.example` to `.env` and update:

```bash
# Interactive Brokers (IBKR)
IB_HOST=127.0.0.1
IB_PORT=7497          # 7497 for TWS, 4001 for Gateway
IB_CLIENT_ID=1
IB_ACCOUNT=your_account_id

# Trading settings
TRADE_SYMBOL=AAPL
PAPER_MODE=true       # Start with paper mode!
ORDER_PASSPHRASE=your_secure_passphrase
MAX_ORDER_NOTIONAL=50.0
```

## ⚠️ Important Notes for IBKR Users

### IBKR Advantages

1. **Global Access**: Available in most countries worldwide
2. **Comprehensive Markets**: Stocks, options, futures, forex, bonds
3. **Advanced Order Types**: Market, limit, stop, stop-limit, etc.
4. **Real-time Data**: High-quality market data and analytics
5. **Professional Tools**: Advanced trading capabilities

### IBKR Limitations

1. **Complex Setup**: Requires TWS/Gateway installation and configuration
2. **Learning Curve**: More complex than simpler brokers
3. **Minimum Balance**: Some account types have minimum balance requirements
4. **Market Hours**: Trades only during market hours (with some exceptions)

### Market Access

- **US Stocks**: Full access to NYSE, NASDAQ, etc.
- **International**: Access to global markets
- **Options**: Full options trading capabilities
- **Futures**: Available with appropriate permissions
- **Forex**: 24/5 forex trading

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Test IBKR Connection

```bash
python -c "
from api.ibkr_client import ibkr_client
print('IBKR client initialized:', ibkr_client.is_connected())
if ibkr_client.is_connected():
    account = ibkr_client.get_account()
    print('Account info:', account)
"
```

### 3. Run Demo Setup

```bash
python start_demo.py
```

### 4. Start Trading (Paper Mode First!)

```bash
# Terminal 1: Worker
python worker/inference_live_trader.py

# Terminal 2: Dashboard
streamlit run ui/dashboard.py
```

## 🔒 Security Best Practices

### For IBKR Users

1. **Use Paper Trading**: Start with paper trading account
2. **Small Amounts**: Begin with minimal trade sizes
3. **Monitor TWS/Gateway**: Keep TWS/Gateway running and connected
4. **API Security**: Use trusted IPs and secure connections
5. **Account Security**: Enable 2FA and use strong passwords

### Environment Security

1. **Never commit credentials**: Keep `.env` file out of version control
2. **Use secure connections**: Only connect from trusted networks
3. **Regular monitoring**: Check account activity regularly
4. **Backup data**: Keep backups of trading logs and decisions

## 📊 IBKR Market Considerations

### Trading Hours

- **US Markets**: 9:30 AM - 4:00 PM EST (Monday-Friday)
- **Pre-market**: 4:00 AM - 9:30 AM EST
- **After-hours**: 4:00 PM - 8:00 PM EST
- **International**: Varies by market

### Order Types

- **Market Orders**: Immediate execution at current market price
- **Limit Orders**: Execution at specified price or better
- **Stop Orders**: Triggered when price reaches specified level
- **Stop-Limit Orders**: Combination of stop and limit orders

### Risk Management

1. **Position Sizing**: Use appropriate position sizes
2. **Stop Losses**: Implement stop-loss orders
3. **Diversification**: Don't concentrate in single positions
4. **Monitoring**: Regularly review positions and performance

## 🆘 Troubleshooting

### Common Issues

1. **Connection Failed**: Ensure TWS/Gateway is running and API is enabled
2. **Port Issues**: Check if port 7497/4001 is available and not blocked
3. **Authentication**: Verify account credentials and permissions
4. **Market Data**: Ensure you have market data subscriptions
5. **Order Rejected**: Check account balance and trading permissions

### Support Resources

- **IBKR Support**: [support.interactivebrokers.com](https://support.interactivebrokers.com)
- **API Documentation**: [interactivebrokers.com/api](https://interactivebrokers.com/api)
- **TWS User Guide**: Available in TWS Help menu
- **Community Forums**: [ibkr.com/forum](https://ibkr.com/forum)

## 📈 Next Steps

1. **Paper Trading**: Test thoroughly in paper mode
2. **Small Live Trades**: Start with minimal amounts
3. **Monitor Performance**: Track results and adjust strategies
4. **Scale Gradually**: Increase trade sizes as confidence grows
5. **Advanced Features**: Explore options, futures, and other instruments

## 🔧 Advanced Configuration

### Multiple Accounts

If you have multiple IBKR accounts:

```bash
# Primary account
IB_ACCOUNT=U123456

# Secondary account (if needed)
IB_ACCOUNT_2=U789012
```

### Custom Ports

For custom port configurations:

```bash
# TWS default
IB_PORT=7497

# Gateway default
IB_PORT=4001

# Custom port
IB_PORT=4002
```

### Market Data Subscriptions

Ensure you have appropriate market data subscriptions:
- **US Equity and Options Add-On Streaming Bundle**
- **US Securities Snapshot and Futures Value Bundle**
- **Global Market Data Subscriptions** (for international trading)

---

**Disclaimer**: This software is for educational purposes. Trading involves substantial risk of loss and is not suitable for all investors. Past performance does not guarantee future results. Always consult with a financial advisor before making investment decisions.
