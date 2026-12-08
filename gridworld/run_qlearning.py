import sys
import os
#adds the parent folder to the places where python looks for modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import QLearningAgent
from gridworld import GridWorld

import numpy as np
import matplotlib.pyplot as plt


#environment
gw = GridWorld()
#agent
q_learning_agent = QLearningAgent(gw.n_states,gw.n_actions,0.01,0.9,0.9)

#episods
all_rewards=[]
episode_reward = 0

for i in range(1000):

    #initialization
    state = gw.reset()
    episode_reward = 0

    while True:
        #agent plays
        action = q_learning_agent.act(state)
        #env answers
        next_state, current_reward, goal_reached, truncated = gw.step(action)
        #agent learns
        q_learning_agent.learn(state, action, current_reward, next_state, goal_reached)
        #move on
        state = next_state
        episode_reward+=current_reward

        #verif if end 
        if(goal_reached or truncated):
            break
    
    all_rewards.append(episode_reward)
    #less exploration after each episode, never below 0.05
    q_learning_agent.epsilon = max(0.05, q_learning_agent.epsilon*0.9995)

#debug
print(np.mean(all_rewards))

#learning curve 
window = 100
moving_avg = np.convolve(all_rewards, np.ones(window) / window, mode="valid")
#chart
plt.plot(all_rewards, label="Total reward per episode")
plt.plot(range(window - 1, len(all_rewards)), moving_avg, label=f"Moving average ({window} episodes)")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()
plt.show()