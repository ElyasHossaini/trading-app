#!/usr/bin/env python3
"""
TradeBot Advanced - Demo Startup Script
This script automates the setup and training process for a quick demo.
"""
import os
import sys
import subprocess
import time
import argparse
from pathlib import Path

def run_command(cmd, description, check=True):
    """Run a command and handle errors"""
    print(f"\n🔄 {description}")
    print(f"Running: {cmd}")
    
    try:
        result = subprocess.run(cmd, shell=True, check=check, capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        if result.stderr and not check:
            print(f"Warning: {result.stderr}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error: {e}")
        if e.stdout:
            print(f"stdout: {e.stdout}")
        if e.stderr:
            print(f"stderr: {e.stderr}")
        return False

def check_dependencies():
    """Check if required packages are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'torch', 'pandas', 'numpy', 'stable_baselines3', 
        'gymnasium', 'dotenv', 'streamlit', 'plotly', 'ib_insync'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            if package == 'dotenv':
                import dotenv
            else:
                __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Please install them with: pip install -r requirements.txt")
        return False
    
    return True

def create_toy_data():
    """Create toy data if it doesn't exist"""
    data_file = Path('data/TOY_1m.csv')
    if data_file.exists():
        print("✅ Toy data already exists")
        return True
    
    print("📊 Creating toy data...")
    cmd = '''python -c "
import pandas as pd, numpy as np
rng = pd.date_range(end=pd.Timestamp.utcnow(), periods=390, freq='min')
price = 100 + np.cumsum(np.random.normal(0,0.1,len(rng)))
df = pd.DataFrame({'timestamp': rng, 'open': price, 'high': price+0.05, 'low': price-0.05, 'close': price, 'volume': np.random.randint(100,1000,len(rng))})
df.to_csv('data/TOY_1m.csv', index=False)
print('Created data/TOY_1m.csv')
"'''
    
    return run_command(cmd, "Creating toy data")

def train_models(epochs=10, timesteps=10000):
    """Train MLP and PPO models"""
    print("\n🤖 Training models...")
    
    # Create checkpoints directory
    os.makedirs('checkpoints', exist_ok=True)
    
    # Train MLP
    mlp_cmd = f"python train_production.py --epochs {epochs} --batch_size 64 --lr 1e-3 --out checkpoints/demo_mlp_checkpoint.pth"
    if not run_command(mlp_cmd, "Training MLP model"):
        return False
    
    # Train PPO
    ppo_cmd = f"python train_ppo.py --timesteps {timesteps} --checkpoint checkpoints/demo_ppo_policy.zip"
    if not run_command(ppo_cmd, "Training PPO policy"):
        return False
    
    return True

def start_services():
    """Start the trading services"""
    print("\n🚀 Starting services...")
    
    # Set environment variables for demo
    os.environ['DEMO_MLP_CHECKPOINT'] = 'checkpoints/mlp_prod_checkpoint.pth'
    os.environ['DEMO_PPO_POLICY'] = 'checkpoints/ppo_prod_policy.zip'
    os.environ['PAPER_MODE'] = 'true'
    os.environ['TRADE_SYMBOL'] = 'AAPL'
    os.environ['TRADE_POLL_SECONDS'] = '60'
    
    print("✅ Environment variables set for demo")
    print("\n📋 Next steps:")
    print("1. Start the inference worker:")
    print("   python worker/inference_live_trader.py")
    print("\n2. Start the dashboard (in another terminal):")
    print("   streamlit run ui/dashboard.py")
    print("\n3. Start the API server (optional):")
    print("   uvicorn api.main:app --reload")

def main():
    parser = argparse.ArgumentParser(description="TradeBot Advanced Demo Setup")
    parser.add_argument("--skip-deps", action="store_true", help="Skip dependency check")
    parser.add_argument("--skip-data", action="store_true", help="Skip data creation")
    parser.add_argument("--skip-training", action="store_true", help="Skip model training")
    parser.add_argument("--epochs", type=int, default=10, help="MLP training epochs")
    parser.add_argument("--timesteps", type=int, default=10000, help="PPO training timesteps")
    
    args = parser.parse_args()
    
    print("🤖 TradeBot Advanced - Demo Setup")
    print("=" * 50)
    
    # Check dependencies
    if not args.skip_deps:
        if not check_dependencies():
            return 1
    
    # Create toy data
    if not args.skip_data:
        if not create_toy_data():
            return 1
    
    # Train models
    if not args.skip_training:
        if not train_models(args.epochs, args.timesteps):
            return 1
    
    # Start services
    start_services()
    
    print("\n🎉 Demo setup complete!")
    print("=" * 50)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
