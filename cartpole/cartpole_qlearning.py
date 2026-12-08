import sys
import os
#adds the parent folder to the places where python looks for modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents import QLearningAgent

import gymnasium as gym
import numpy as np


env = gym.make("CartPole-v1")

#nb of bins for each of the 4 values of the state
n_bins = 6
#one cell per combination of bins : 6*6*6*6 = 1296
n_states = n_bins ** 4
n_actions = 2

#bounds : position [-2.4, 2.4], speed [-3, 3], angle [-0.21, 0.21], angular speed [-3.5, 3.5]
lows = np.array([-2.4, -3.0, -0.21, -3.5])
highs = np.array([2.4, 3.0, 0.21, 3.5])

agent = QLearningAgent(n_states, n_actions, alpha=0.1, gamma=0.99, epsilon=1.0)

n_episodes = 10000


for episode in range(n_episodes):
    obs, info = env.reset()

    #discretisation : each value -> a bin number between 0 and n_bins-1
    #verif to stay in the bins with clip
    bins = np.clip(((obs - lows) / (highs - lows) * n_bins).astype(int), 0, n_bins - 1)
    #from (i0,i1,i2,i3) to one cell number, like row * n_columns + col in the gridworld
    state = np.ravel_multi_index(bins, (n_bins, n_bins, n_bins, n_bins))

    total_reward = 0
    done = False
    while not done:
        action = agent.act(state)
        obs, reward, terminated, truncated, info = env.step(action)

        #same discretisation for the next state
        bins = np.clip(((obs - lows) / (highs - lows) * n_bins).astype(int), 0, n_bins - 1)
        next_state = np.ravel_multi_index(bins, (n_bins, n_bins, n_bins, n_bins))

        #terminated and not done : when the episode is only cut by the clock,
        #the next state still has a value
        agent.learn(state, action, reward, next_state, terminated)

        state = next_state
        total_reward += reward
        done = terminated or truncated

    #explore a lot at the beginning, then less and less
    agent.epsilon = max(0.01, agent.epsilon * 0.998)

    if (episode % 100 == 0):
        print("episode", episode, "| return :", total_reward, "| epsilon :", round(agent.epsilon, 3))

env.close()



#second environment, only to watch the trained agent
env_show = gym.make("CartPole-v1", render_mode="human")
#no exploration : the agent only plays its best actions
agent.epsilon = 0.0

for episode in range(5):
    obs, info = env_show.reset()
    bins = np.clip(((obs - lows) / (highs - lows) * n_bins).astype(int), 0, n_bins - 1)
    state = np.ravel_multi_index(bins, (n_bins, n_bins, n_bins, n_bins))

    total_reward = 0
    done = False
    while not done:
        action = agent.act(state)
        obs, reward, terminated, truncated, info = env_show.step(action)
        bins = np.clip(((obs - lows) / (highs - lows) * n_bins).astype(int), 0, n_bins - 1)
        state = np.ravel_multi_index(bins, (n_bins, n_bins, n_bins, n_bins))
        total_reward += reward
        done = terminated or truncated
    print("demo episode", episode, "| return :", total_reward)

env_show.close()