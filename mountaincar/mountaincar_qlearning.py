import sys
import os
#adds the parent folder to the places where python looks for modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents import QLearningAgent

import gymnasium as gym
import numpy as np


env = gym.make("MountainCar-v0")

#nb of bins for each of the 2 values of the state (position, speed)
n_bins = 20
#one cell per combination of bins : 20*20 = 400
n_states = n_bins ** 2
#push left, do nothing, push right
n_actions = 3

#bounds : position [-1.2, 0.6], speed [-0.07, 0.07]
#they are finite here, so I take them directly from gymnasium
lows = env.observation_space.low
highs = env.observation_space.high

#try epsilon=1.0 then epsilon=0.0 and compare the first episode where the flag is reached
agent = QLearningAgent(n_states, n_actions, alpha=0.1, gamma=0.99, epsilon=1.0)

n_episodes = 5000

for episode in range(n_episodes):
    obs, info = env.reset()

    #discretisation 
    #verif to stay in the bins with clip
    bins = np.clip(((obs - lows) / (highs - lows) * n_bins).astype(int), 0, n_bins - 1)
    #from (i0,i1) to one cell number, like row * n_columns + col in the gridworld
    state = np.ravel_multi_index(bins, (n_bins, n_bins))

    total_reward = 0
    done = False
    while not done:
        action = agent.act(state)
        obs, reward, terminated, truncated, info = env.step(action)

        #same discretisation for the next state
        bins = np.clip(((obs - lows) / (highs - lows) * n_bins).astype(int), 0, n_bins - 1)
        next_state = np.ravel_multi_index(bins, (n_bins, n_bins))

        #terminated = flag reached, the only real end
        #truncated = 200 steps reached, just the clock : the next state still has a value
        agent.learn(state, action, reward, next_state, terminated)

        state = next_state
        total_reward += reward
        done = terminated or truncated

    #explore a lot at the beginning, then less and less
    agent.epsilon = max(0.0, agent.epsilon * 0.999)

    if (episode % 100 == 0):
        print("episode", episode, "| return :", total_reward, "| flag reached :", terminated,
              "| epsilon :", round(agent.epsilon, 3))

env.close()


#second environment, only to watch the trained agent
env_show = gym.make("MountainCar-v0", render_mode="human")
#no exploration : the agent only plays its best actions
agent.epsilon = 0.0

for episode in range(5):
    obs, info = env_show.reset()
    bins = np.clip(((obs - lows) / (highs - lows) * n_bins).astype(int), 0, n_bins - 1)
    state = np.ravel_multi_index(bins, (n_bins, n_bins))

    total_reward = 0
    done = False
    while not done:
        action = agent.act(state)
        obs, reward, terminated, truncated, info = env_show.step(action)
        bins = np.clip(((obs - lows) / (highs - lows) * n_bins).astype(int), 0, n_bins - 1)
        state = np.ravel_multi_index(bins, (n_bins, n_bins))
        total_reward += reward
        done = terminated or truncated
    print("demo episode", episode, "| return :", total_reward, "| flag reached :", terminated)

env_show.close()