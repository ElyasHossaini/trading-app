# 🤖 TradeBot Advanced — Local Prototype

A comprehensive algorithmic trading system combining MLP neural networks and PPO reinforcement learning for automated trading decisions.

## 🚀 Quick Start (Automated)

The easiest way to get started is using the automated setup script:

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run automated setup
python start_demo.py
```

This will:
- ✅ Check dependencies
- 📊 Create toy data
- 🤖 Train MLP and PPO models
- 🚀 Provide instructions for starting services

## 🛠️ Manual Setup

If you prefer manual setup or want to customize the process:

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Create Toy Data
```bash
python -c "
import pandas as pd, numpy as np
rng = pd.date_range(end=pd.Timestamp.utcnow(), periods=390, freq='min')
price = 100 + np.cumsum(np.random.normal(0,0.1,len(rng)))
df = pd.DataFrame({'timestamp': rng, 'open': price, 'high': price+0.05, 'low': price-0.05, 'close': price, 'volume': np.random.randint(100,1000,len(rng))})
df.to_csv('data/TOY_1m.csv', index=False)
print('Created data/TOY_1m.csv')
"
```

### 3. Train Models
```bash
# Quick demo training
python train_production.py --epochs 10 --out checkpoints/demo_mlp_checkpoint.pth
python train_ppo.py --timesteps 10000 --checkpoint checkpoints/demo_ppo_policy.zip

# Production training (longer)
python train_production.py --epochs 500 --batch_size 1024 --lr 1e-4
python train_ppo.py --timesteps 1000000
```

### 4. Start Services
```bash
# Terminal 1: Inference worker
python worker/inference_live_trader.py

# Terminal 2: Dashboard
streamlit run ui/dashboard.py

# Terminal 3: API server (optional)
uvicorn api.main:app --reload
```

## 📁 Project Structure

```
tradebot_advanced/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .env.example             # Environment variables template
├── start_demo.py            # Automated setup script
├── test_setup.py            # Setup verification script
├── Dockerfile               # Container configuration
├── docker-compose.yml       # Multi-service deployment
├── data/                    # Data storage
│   └── TOY_1m.csv          # Toy market data
├── checkpoints/             # Model checkpoints
├── models/                  # ML models
│   └── signal_model.py     # MLP neural network
├── train_production.py      # MLP training script
├── train_ppo.py            # PPO training script
├── worker/                  # Trading worker
│   └── inference_live_trader.py
├── api/                     # REST API
│   ├── main.py             # FastAPI server
│   └── ibkr_client.py      # Interactive Brokers integration
└── ui/                      # Dashboard
    └── dashboard.py        # Streamlit interface
```

## 🧠 Model Architecture

### MLP Neural Network
- **Purpose**: Predict price movements from technical indicators
- **Features**: Returns, volatility, lagged returns, moving averages
- **Output**: Probability of positive price movement
- **Training**: Supervised learning on historical data

### PPO Reinforcement Learning
- **Purpose**: Learn optimal trading strategies
- **Environment**: Simulated market with realistic constraints
- **Actions**: Buy, Sell, Hold
- **Reward**: Portfolio value change
- **Training**: Reinforcement learning with policy optimization

## 📊 Dashboard Features

The Streamlit dashboard provides:
- 📈 Real-time trading decisions
- 📊 MLP probability trends
- 🎯 Decision distribution analysis
- 📈 Performance metrics
- 🔧 System status monitoring

## 🔧 Configuration

Copy `.env.example` to `.env` and configure:

```bash
# Basic settings
TRADE_SYMBOL=AAPL
TRADE_POLL_SECONDS=60
PAPER_MODE=true

# Interactive Brokers (IBKR)
IB_HOST=127.0.0.1
IB_PORT=7497
IB_CLIENT_ID=1
IB_ACCOUNT=your_account_id

# Safety controls
ORDER_PASSPHRASE=change_this_to_enable_live
MAX_ORDER_NOTIONAL=50.0
```

### IBKR Setup

1. **Create IBKR Account**: Sign up at [interactivebrokers.com](https://interactivebrokers.com)
2. **Install TWS or IB Gateway**: Download and install Trader Workstation (TWS) or IB Gateway
3. **Enable API Access**: In TWS/Gateway, go to Edit → Global Configuration → API → Settings
4. **Configure Connection**: Set port (7497 for TWS, 4001 for Gateway) and enable API connections
5. **Set Credentials**: Add your connection details to `.env`

## 🚨 Safety & Best Practices

### ⚠️ Critical Safety Measures
1. **Always start in PAPER_MODE** - Test thoroughly before live trading
2. **Set ORDER_PASSPHRASE** - Prevents accidental live orders
3. **Start small** - Begin with minimal amounts
4. **Monitor continuously** - Watch for unexpected behavior
5. **Have kill switches** - Set KILLED=true to stop all orders

### 📋 Pre-Live Checklist
- [ ] Paper trading for at least 1 month
- [ ] Backtesting with realistic data
- [ ] Risk management rules implemented
- [ ] Stop-loss and take-profit configured
- [ ] Account monitoring alerts set up
- [ ] Compliance requirements met

### 🔍 Monitoring
- Check `data/trading.log` for detailed logs
- Monitor `data/decisions_log.csv` for decision history
- Use dashboard for real-time monitoring
- Set up alerts for unusual activity

## 🐳 Docker Deployment

For production deployment:

```bash
# Build and run with Docker Compose
docker-compose up -d

# Or build individual services
docker build -t tradebot .
docker run -p 8000:8000 tradebot
```

## 🧪 Testing

Run the test script to verify setup:

```bash
python test_setup.py
```

## 🌍 Global Users

This trading bot now uses Interactive Brokers (IBKR) which is available worldwide. See the [IBKR Setup Guide](IBKR_SETUP.md) for detailed setup instructions.

## 📈 Performance Optimization

### For Production Training
- Use GPU acceleration: `CUDA_VISIBLE_DEVICES=0 python train_production.py`
- Increase batch sizes for faster training
- Use more epochs and timesteps for better models
- Implement cross-validation for robust evaluation

### For Live Trading
- Optimize polling frequency based on market conditions
- Implement proper error handling and retry logic
- Add position sizing and risk management
- Monitor execution quality and slippage

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is for educational purposes. Use at your own risk.

## ⚖️ Disclaimer

This software is for educational and research purposes only. Trading involves substantial risk of loss and is not suitable for all investors. Past performance does not guarantee future results. Always consult with a financial advisor before making investment decisions.
