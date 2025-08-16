# models/signal_model.py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

def make_features_from_df(df, lags=[1,2,3,5,10]):
    df = df.copy()
    df['return'] = df['close'].pct_change().fillna(0)
    df['volatility'] = df['return'].rolling(10).std().fillna(0)
    for l in lags:
        df[f'ret_lag_{l}'] = df['return'].shift(l).fillna(0)
    df['ma_5'] = df['close'].rolling(5).mean().bfill()
    df['ma_20'] = df['close'].rolling(20).mean().bfill()
    df['ma_diff'] = (df['ma_5'] - df['ma_20']) / df['close']
    feature_cols = ['return','volatility'] + [f'ret_lag_{l}' for l in lags] + ['ma_diff']
    X = df[feature_cols].values.astype(np.float32)
    y = df['close'].pct_change().shift(-1).fillna(0).values.astype(np.float32)
    return X, y, feature_cols

class MLP(nn.Module):
    def __init__(self, n_in, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def train(X_train, y_train, n_epochs=30, batch_size=256, lr=1e-3, device='cpu'):
    ds = TimeSeriesDataset(X_train, y_train)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = MLP(X_train.shape[1]).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for epoch in range(n_epochs):
        running = 0.0
        model.train()
        for xb, yb in dl:
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            running += loss.item()
        if (epoch+1) % 5 == 0 or epoch==0:
            print(f'Epoch {epoch+1}/{n_epochs}, loss={running/len(dl):.6f}')
    return model
