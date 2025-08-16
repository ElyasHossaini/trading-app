# train_production.py
import argparse, os
import sys
import pandas as pd, torch

# Add the project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from models.signal_model import make_features_from_df, train

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/TOY_1m.csv')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--out', default='checkpoints/mlp_prod_checkpoint.pth')
    args = p.parse_args()
    
    df = pd.read_csv(args.data, parse_dates=['timestamp'])
    X, y, feature_cols = make_features_from_df(df)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = train(X, y, n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(), 'feature_cols': feature_cols}, args.out)
    print('Saved MLP checkpoint to', args.out)

if __name__=='__main__':
    main()
