# train_ppo.py
import argparse, math, random, numpy as np
import sys
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import gymnasium as gym
from gymnasium import spaces

# Add the project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

class SimMarketEnv(gym.Env):
    def __init__(self, length=100, init_price=100.0, sigma=0.8, fee=0.001):
        super().__init__()
        self.length = length; self.init_price = init_price; self.sigma = sigma; self.fee = fee
        self.action_space = spaces.Discrete(3) # sell, hold, buy
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0; self.price = self.init_price; self.shares = 0.0; self.cash = 1000.0
        self.history = [self.price]; 
        return self._obs(), {}
    
    def step(self, action):
        prev_value = self.cash + self.shares * self.price
        # execute
        if action == 2 and self.cash > self.price:
            self.shares += 1.0; self.cash -= self.price * (1 + self.fee)
        elif action == 0 and self.shares >= 1.0:
            self.shares -= 1.0; self.cash += self.price * (1 - self.fee)
        # price dynamics
        self.t += 1
        self.price *= math.exp(random.gauss(0, self.sigma/100.0))
        self.history.append(self.price)
        done = self.t >= self.length
        value = self.cash + self.shares * self.price
        reward = value - prev_value
        return self._obs(), reward, done, False, {}
    
    def _obs(self):
        h = self.history[-6:]
        while len(h) < 6:
            h = [self.price] + h
        arr = np.array(h)/self.init_price - 1.0
        return arr.astype(np.float32)

def make_env():
    return SimMarketEnv(length=200)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=100000)
    parser.add_argument('--checkpoint', default='checkpoints/ppo_prod_policy.zip')
    args = parser.parse_args()
    
    # Create checkpoints directory if it doesn't exist
    os.makedirs(os.path.dirname(args.checkpoint) or '.', exist_ok=True)
    
    env = DummyVecEnv([make_env])
    model = PPO('MlpPolicy', env, verbose=1)
    model.learn(total_timesteps=args.timesteps)
    model.save(args.checkpoint)
    print('Saved PPO policy to', args.checkpoint)

if __name__=='__main__':
    main()
