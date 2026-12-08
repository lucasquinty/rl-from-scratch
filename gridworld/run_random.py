from agents import RandomAgent
from gridworld import GridWorld
import numpy as np
import matplotlib.pyplot as plt


#environment
gw = GridWorld()
#agent
random_agent = RandomAgent(gw.n_actions)

#episods
all_rewards=[]
episode_reward = 0


for i in range(1000):

    #initialization
    state = gw.reset()
    episode_reward = 0

    while True:
        #agent plays
        action = random_agent.act(state)
        pos, current_reward, goal_reached, truncated = gw.step(action)
        #move on
        episode_reward+=current_reward
        
        #verif if end 
        if(goal_reached or truncated):
            print(episode_reward)
            break
    
    all_rewards.append(episode_reward)
    

#debug
#print(np.mean(all_rewards))

#learning curve (none obviously)
window = 50
moving_avg = np.convolve(all_rewards, np.ones(window) / window, mode="valid")
#chart
plt.plot(all_rewards, label="Total reward per episode")
plt.plot(range(window - 1, len(all_rewards)), moving_avg, label=f"Moving average ({window} episodes)")
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.legend()
plt.show()