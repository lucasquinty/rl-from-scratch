import sys
import os
#adds the parent folder to the places where python looks for modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents import DQNAgentGym

import gymnasium as gym
import numpy as np
import wandb


#same script as mountaincar_dqn.py, with two changes :
#the reward is shaped so the agent gets a signal before it reaches the flag
#every curve is sent to weights and biases instead of being printed

#default hyperparameters
#when this script is started by a sweep agent, wandb replaces them by the ones of the sweep
default_config = {
    "lr" : 0.001,
    "gamma" : 0.99,
    "batch_size" : 64,
    "memory_size" : 50000,
    "learning_starts" : 1000,
    "target_update" : 500,
    "epsilon_min" : 0.02,
    "epsilon_decay" : 0.995,
    "n_episodes" : 600,
    "max_episode_steps" : 1000,
    #weight of the shaping : one energy unit is tiny next to the -1 of the environment
    "shaping_coef" : 100.0,
    #False = the original reward, to show the agent does not learn at all
    "use_shaping" : True
}

#"python mountaincar_dqn_shaped.py noshaping" runs exactly the same thing with the original
#reward, which is the baseline that stays at -200 for every episode
if (len(sys.argv) > 1 and sys.argv[1] == "noshaping"):
    default_config["use_shaping"] = False

run = wandb.init(project="dissertation-mountaincar", config=default_config)
config = wandb.config

lr = config["lr"]
gamma = config["gamma"]
batch_size = config["batch_size"]
memory_size = config["memory_size"]
learning_starts = config["learning_starts"]
target_update = config["target_update"]
epsilon_min = config["epsilon_min"]
epsilon_decay = config["epsilon_decay"]
n_episodes = config["n_episodes"]
max_episode_steps = config["max_episode_steps"]
shaping_coef = config["shaping_coef"]
use_shaping = config["use_shaping"]


#200 steps is too short to ever see a first success, so the clock is pushed to 1000
#the final result is still reported on the standard 200 steps version at the end
env = gym.make("MountainCar-v0", max_episode_steps=max_episode_steps)

#size of the state vector : position, speed
state_dim = 2
#push left, do nothing, push right
n_actions = 3

#bounds : position [-1.2, 0.6], speed [-0.07, 0.07]
lows = env.observation_space.low
highs = env.observation_space.high

agent = DQNAgentGym(state_dim, n_actions, lr=lr, gamma=gamma, epsilon=1.0,
                    batch_size=batch_size, memory_size=memory_size,
                    learning_starts=learning_starts, target_update=target_update)

#these two lines send the weights and the gradients of the network to wandb
wandb.watch(agent.q_net, log="all", log_freq=1000)

global_step = 0

for episode in range(n_episodes):
    obs, info = env.reset()
    #rescale between -1 and 1 : the speed is 13 times smaller than the position,
    #without this the network almost ignores it
    state = (obs - lows) / (highs - lows) * 2 - 1

    #potential of the starting state
    #height of the track at position x : 0.45 * sin(3x) + 0.55, from 0.10 in the valley to 0.999 at the flag
    #kinetic part : 0.5 * (v / 0.07) ** 2, so the speed counts as much as the height
    height = 0.45 * np.sin(3 * obs[0]) + 0.55
    kinetic = 0.5 * (obs[1] / 0.07) ** 2
    phi = shaping_coef * (height + kinetic)

    total_reward = 0
    total_shaped_reward = 0
    n_steps = 0
    done = False
    while not done:
        action = agent.act(state)
        obs, reward, terminated, truncated, info = env.step(action)
        next_state = (obs - lows) / (highs - lows) * 2 - 1

        #potential of the state we just landed in
        height = 0.45 * np.sin(3 * obs[0]) + 0.55
        kinetic = 0.5 * (obs[1] / 0.07) ** 2
        next_phi = shaping_coef * (height + kinetic)

        #potential based reward shaping, Ng Harada and Russell 1999 :
        #adding gamma * phi(s') - phi(s) keeps the same optimal policy, it only makes the signal dense
        #swinging higher on either side now pays, which is what teaches the car to build momentum
        #float() because obs is made of float32, and the numpy float32 that comes out of
        #the line below is refused by the tensors of DQNAgentGym.learn
        if (use_shaping):
            shaped_reward = float(reward + gamma * next_phi - phi)
        else:
            shaped_reward = float(reward)

        #terminated = flag reached, the only real end
        #truncated = the clock, just the clock : the next state still has a value
        #the agent learns on the shaped reward only
        agent.learn(state, action, shaped_reward, next_state, terminated)

        state = next_state
        phi = next_phi
        #the true return of the environment, this is the one I report
        total_reward += reward
        total_shaped_reward += shaped_reward
        n_steps += 1
        global_step += 1
        done = terminated or truncated

    #explore a lot at the beginning, then less and less
    agent.epsilon = max(epsilon_min, agent.epsilon * epsilon_decay)

    wandb.log({
        "episode" : episode,
        "episode_return" : total_reward,
        "episode_shaped_return" : total_shaped_reward,
        "episode_length" : n_steps,
        "flag_reached" : int(terminated),
        "epsilon" : agent.epsilon
    }, step=global_step)

env.close()


#final evaluation, no exploration and the standard 200 steps limit
#this is the number that can be compared with the literature
env_eval = gym.make("MountainCar-v0")
agent.epsilon = 0.0
eval_returns = []
eval_successes = 0

for episode in range(20):
    obs, info = env_eval.reset()
    state = (obs - lows) / (highs - lows) * 2 - 1
    total_reward = 0
    done = False
    while not done:
        action = agent.act(state)
        obs, reward, terminated, truncated, info = env_eval.step(action)
        state = (obs - lows) / (highs - lows) * 2 - 1
        total_reward += reward
        done = terminated or truncated
    eval_returns.append(total_reward)
    if (terminated):
        eval_successes += 1

env_eval.close()

wandb.run.summary["eval_mean_return"] = float(np.mean(eval_returns))
wandb.run.summary["eval_success_rate"] = eval_successes / 20.0
print("eval mean return :", float(np.mean(eval_returns)), "| success rate :", eval_successes / 20.0)

run.finish()
