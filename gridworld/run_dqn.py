import sys
import os
#adds the parent folder to the places where python looks for modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents import DQNAgent
from gridworld import GridWorld
import numpy as np
import matplotlib.pyplot as plt
import time


#environment
gw = GridWorld()
#agent : lr, gamma, epsilon, batch_size, memory_size, learning_starts, target_update
dqn_agent = DQNAgent(gw.n_states, gw.n_actions, 0.001, 0.9, 1.0, 64, 10000, 500, 200)

#episods
all_rewards=[]
episode_reward = 0
start_time = time.time()

for i in range(500):

    #initialization
    state = gw.reset()
    episode_reward = 0

    while True:
        #agent plays
        action = dqn_agent.act(state)
        #env answers
        next_state, current_reward, goal_reached, truncated = gw.step(action)
        #agent learns
        dqn_agent.learn(state, action, current_reward, next_state, goal_reached)
        #move on
        state = next_state
        episode_reward+=current_reward

        #verif if end 
        if(goal_reached or truncated):
            break
    
    all_rewards.append(episode_reward)
    #less exploration after each episode, never below 0.05
    dqn_agent.epsilon = max(0.05, dqn_agent.epsilon*0.99)

    #follow the training every 50 episodes
    if (i % 50 == 0):
        print("episode", i, "| reward", episode_reward, "| epsilon", round(dqn_agent.epsilon, 3))

#debug
print(np.mean(all_rewards))

#learning curve 
window = 20
moving_avg = np.convolve(all_rewards, np.ones(window) / window, mode="valid")
#chart
plt.plot(all_rewards, label="Total reward per episode")
plt.plot(range(window - 1, len(all_rewards)), moving_avg, label=f"Moving average ({window} episodes)")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("DQN")
plt.legend()
plt.show()