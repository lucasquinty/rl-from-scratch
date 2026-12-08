import sys
import os
#adds the parent folder to the places where python looks for modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents import PPOAgent

import gymnasium as gym
import numpy as np


env = gym.make("CartPole-v1")

#size of the state vector : position, speed, angle, angular speed
state_dim = 4
n_actions = 2

#the critic learns faster 
agent = PPOAgent(state_dim, n_actions, lr_actor=0.0003, lr_critic=0.001, gamma=0.99,
        lam=0.95, clip_eps=0.2, n_steps=2048, n_epochs=10, batch_size=64, entropy_coef=0.01)

n_episodes = 1000


for episode in range(n_episodes):
    state, info = env.reset()

    total_reward = 0
    done = False
    while not done:
        action = agent.act(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        agent.learn(state, action, reward, next_state, terminated, truncated)

        state = next_state
        total_reward += reward
        done = terminated or truncated

    if (episode % 20 == 0):
        print("episode", episode, "| return :", total_reward)

env.close()



#second environment to watch the trained agent
env_show = gym.make("CartPole-v1", render_mode="human")

for episode in range(5):
    state, info = env_show.reset()
    total_reward = 0
    done = False
    while not done:
        action = agent.act(state)
        state, reward, terminated, truncated, info = env_show.step(action)
        total_reward += reward
        done = terminated or truncated
    print("demo episode", episode, "| return :", total_reward)

env_show.close()