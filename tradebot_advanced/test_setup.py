#!/usr/bin/env python3
"""
Test script to verify the trading bot setup
"""
import sys
import os
import pandas as pd
import numpy as np

def test_imports():
    """Test that all required modules can be imported"""
    print("Testing imports...")
    
    try:
        import torch
        print("✓ PyTorch imported successfully")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        from models.signal_model import MLP, make_features_from_df
        print("✓ Models imported successfully")
    except ImportError as e:
        print(f"✗ Models import failed: {e}")
        return False
    
    try:
        from stable_baselines3 import PPO
        print("✓ Stable-baselines3 imported successfully")
    except ImportError as e:
        print(f"✗ Stable-baselines3 import failed: {e}")
        return False
    
    try:
        from dotenv import load_dotenv
        print("✓ Python-dotenv imported successfully")
    except ImportError as e:
        print(f"✗ Python-dotenv import failed: {e}")
        return False
    
    try:
        import gymnasium as gym
        print("✓ Gymnasium imported successfully")
    except ImportError as e:
        print(f"✗ Gymnasium import failed: {e}")
        print("  Install with: pip install gymnasium")
        return False
    
    try:
        from ib_insync import IB
        print("✓ IB_insync imported successfully")
    except ImportError as e:
        print(f"✗ IB_insync import failed: {e}")
        print("  Install with: pip install ib_insync")
        return False
    
    return True

def test_data():
    """Test that the toy data exists and can be loaded"""
    print("\nTesting data...")
    
    data_file = 'data/TOY_1m.csv'
    if not os.path.exists(data_file):
        print(f"✗ Data file {data_file} not found")
        return False
    
    try:
        df = pd.read_csv(data_file, parse_dates=['timestamp'])
        print(f"✓ Data loaded successfully: {len(df)} rows")
        print(f"  Columns: {list(df.columns)}")
        return True
    except Exception as e:
        print(f"✗ Data loading failed: {e}")
        return False

def test_feature_engineering():
    """Test the feature engineering functionality"""
    print("\nTesting feature engineering...")
    
    try:
        df = pd.read_csv('data/TOY_1m.csv', parse_dates=['timestamp'])
        from models.signal_model import make_features_from_df
        
        X, y, feature_cols = make_features_from_df(df)
        print(f"✓ Feature engineering successful")
        print(f"  Features shape: {X.shape}")
        print(f"  Target shape: {y.shape}")
        print(f"  Feature columns: {feature_cols}")
        return True
    except Exception as e:
        print(f"✗ Feature engineering failed: {e}")
        return False

def test_model_creation():
    """Test that models can be created"""
    print("\nTesting model creation...")
    
    try:
        from models.signal_model import MLP
        model = MLP(n_in=8)  # 8 features from default lags
        print(f"✓ MLP model created successfully")
        print(f"  Model parameters: {sum(p.numel() for p in model.parameters())}")
        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False

def main():
    """Run all tests"""
    print("TradeBot Advanced - Setup Test")
    print("=" * 40)
    
    tests = [
        test_imports,
        test_data,
        test_feature_engineering,
        test_model_creation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 40)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! Setup is ready.")
        print("\nNext steps:")
        print("1. Create virtual environment: python -m venv .venv")
        print("2. Activate it: .venv\\Scripts\\activate (Windows) or source .venv/bin/activate (Unix)")
        print("3. Install dependencies: pip install -r requirements.txt")
        print("4. Train models: python train_production.py --epochs 10")
        print("5. Run worker: python worker/inference_live_trader.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
