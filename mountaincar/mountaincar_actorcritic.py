import sys
import os
#adds the parent folder to the places where python looks for modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents import ActorCriticAgent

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

#the critic learns faster : the actor needs a reliable judge
agent = ActorCriticAgent(state_dim, n_actions, lr_actor=0.001, lr_critic=0.005, gamma=0.99)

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

        #terminated = flag reached, the only real end
        #truncated = 200 steps reached, just the clock : the next state still has a value
        agent.learn(state, action, reward, next_state, terminated, truncated)

        state = next_state
        total_reward += reward
        done = terminated or truncated

    if (episode % 10 == 0):
        print("episode", episode, "| return :", total_reward, "| flag reached :", terminated)

env.close()



#second environment, only to watch the trained agent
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