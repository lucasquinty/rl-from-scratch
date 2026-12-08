import sys
import os
#adds the parent folder to the places where python looks for modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents import DQNAgentGym

import gymnasium as gym
import numpy as np


env = gym.make("CartPole-v1")

#size of the state vector : position, speed, angle, angular speed
state_dim = 4
n_actions = 2

agent = DQNAgentGym(state_dim, n_actions, lr=0.001, gamma=0.99, epsilon=1.0,
                    batch_size=64, memory_size=50000, learning_starts=1000, target_update=500)

n_episodes = 500


for episode in range(n_episodes):
    #no discretisation : the network takes the 4 floats directly
    state, info = env.reset()

    total_reward = 0
    done = False
    while not done:
        action = agent.act(state)
        next_state, reward, terminated, truncated, info = env.step(action)

        #terminated and not done : when the episode is only cut by the clock,
        #the next state still has a value
        agent.learn(state, action, reward, next_state, terminated)

        state = next_state
        total_reward += reward
        done = terminated or truncated

    #explore a lot at the beginning, then less and less
    agent.epsilon = max(0.05, agent.epsilon * 0.99)

    if (episode % 10 == 0):
        print("episode", episode, "| return :", total_reward, "| epsilon :", round(agent.epsilon, 3))

env.close()



#second environment, only to watch the trained agent
env_show = gym.make("CartPole-v1", render_mode="human")
#no exploration : the agent only plays its best actions
agent.epsilon = 0.0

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