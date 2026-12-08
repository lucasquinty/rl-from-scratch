import sys
import os
#adds the parent folder to the places where python looks for modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents import PPOAgent

import gymnasium as gym
import numpy as np


env = gym.make("MountainCar-v0")

#size of the state vector : position, speed
state_dim = 2
#push left, do nothing, push right
n_actions = 3

#bounds : position [-1.2, 0.6], speed [-0.07, 0.07]
lows = env.observation_space.low
highs = env.observation_space.high

#same hyperparameters as cartpole
agent = PPOAgent(state_dim, n_actions, lr_actor=0.0003, lr_critic=0.001, gamma=0.99,
        lam=0.95, clip_eps=0.2, n_steps=2048, n_epochs=10, batch_size=64, entropy_coef=0.01)

n_episodes = 500


for episode in range(n_episodes):
    obs, info = env.reset()
    #rescale between -1 and 1 : the speed is 13 times smaller than the position,
    #without this the network almost ignores it
    state = (obs - lows) / (highs - lows) * 2 - 1

    total_reward = 0
    done = False
    while not done:
        action = agent.act(state)
        obs, reward, terminated, truncated, info = env.step(action)
        next_state = (obs - lows) / (highs - lows) * 2 - 1

        agent.learn(state, action, reward, next_state, terminated, truncated)

        state = next_state
        total_reward += reward
        done = terminated or truncated

    if (episode % 10 == 0):
        print("episode", episode, "| return :", total_reward, "| flag reached :", terminated)

env.close()



#second environment to watch the trained agent
env_show = gym.make("MountainCar-v0", render_mode="human")

for episode in range(5):
    obs, info = env_show.reset()
    state = (obs - lows) / (highs - lows) * 2 - 1
    total_reward = 0
    done = False
    while not done:
        action = agent.act(state)
        obs, reward, terminated, truncated, info = env_show.step(action)
        state = (obs - lows) / (highs - lows) * 2 - 1
        total_reward += reward
        done = terminated or truncated
    print("demo episode", episode, "| return :", total_reward, "| flag reached :", terminated)

env_show.close()