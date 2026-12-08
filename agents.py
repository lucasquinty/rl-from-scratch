import random
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import torch
import torch.nn as nn
from torch.distributions import Categorical


class Agent:

    def __init__(self,n_actions):
        self.n_actions = n_actions

    #must be implemented by every agent
    def act(self, state):
        raise NotImplementedError
    #same
    def learn(self, state, action, reward, next_state, done):
        #by default the learning is None
        pass


class RandomAgent(Agent):
    #picks a random action and does not learn
    def act(self, state):
        return random.randrange(self.n_actions)


class QLearningAgent(Agent):

    def __init__(self, n_states, n_actions, alpha, gamma, epsilon):
        #heritage that defines n_actions and replaces mother constructor
        super().__init__(n_actions)

        self.n_states = n_states
        #learn rate
        self.alpha = alpha
        #discount factor
        self.gamma = gamma
        #exploration probability, 
        #needs to be big then small to explore first, and exploit after
        self.epsilon = epsilon
        #Q table : one row per state, one col per action
        self.q_table = np.zeros((self.n_states,self.n_actions))


    def act(self, state):

        #exploration or exploitation choice
        rand_number = random.random()
        if (rand_number < self.epsilon):
            #like the random agent, we explore in a random direction
            return random.randrange(self.n_actions)
        
        else:
            #all actions knowing the current state
            q_row = self.q_table[state]
            #returns the pos where actions have the best value
            pos_best_values = np.flatnonzero(q_row == q_row.max())
            #pick a random one in the best ones
            pos_choice = random.choice(pos_best_values)
            return pos_choice


    def learn(self, state, action, reward, next_state, done):
        #the target
        if(done):
            target = reward
        else:
            target = reward + self.gamma*self.q_table[next_state].max()

        #the TD error
        td_error = target - self.q_table[state, action]
        #correction 
        self.q_table[state, action] += self.alpha * td_error


        
class DQNAgent(Agent):

    def __init__(self, n_states, n_actions, lr, gamma, epsilon,
                 batch_size, memory_size, learning_starts, target_update):
       
        super().__init__(n_actions)    

        self.n_states = n_states
        #learning rate of the optimiser (replaces alpha)
        self.lr = lr
        #discount factor
        self.gamma = gamma
        #exploration probability 
        self.epsilon = epsilon
        #nb of transitions used at each lr
        self.batch_size = batch_size
        #no learning before the memory holds this many transition
        self.learning_starts = learning_starts
        #nb of learning steps btw two copies into target network
        self.target_update = target_update

        #main network that replaces the Q table
        #the input is one hot state : 36
        #the output is one value per action : 4
        self.q_net = nn.Sequential(
            nn.Linear(n_states, 64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.ReLU(),
            nn.Linear(64, n_actions)
        )
        #target network has the same architecture =
        # = used as a copy to compute targets
        self.target_net = nn.Sequential(
                nn.Linear(n_states, 64),
                nn.ReLU(),
                nn.Linear(64,64),
                nn.ReLU(),
                nn.Linear(64, n_actions)
            )
        #same weights as the main network 
        self.target_net.load_state_dict(self.q_net.state_dict())

        #replay memory : the oldest transitions are deleted when full
        self.memory = deque(maxlen=memory_size)
        #optimizer : only the main network is trained
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.lr)
        #loss : mean of the squared td erros of the mini batch
        self.loss_fn = nn.MSELoss()
        #counts the lr steps 
        self.learn_steps=0


    def act(self, state):

        #exploration or exploitation choice
        rand_number = random.random()
        if (rand_number < self.epsilon):
            #like the random agent, we explore in a random direction
            return random.randrange(self.n_actions)
        
        else:
            #one-hot encoding : 36 zeros and a 1 at the position of the state
            state_tensor = torch.zeros(self.n_states)
            state_tensor[state] = 1.0
            #all actions knowing the current state (no gradient needed to choose)
            with torch.no_grad():
                q_row = self.q_net(state_tensor)
            #returns the pos of the best value
            pos_choice = int(q_row.argmax())
            return pos_choice
        

    def learn(self, state, action, reward, next_state, done):
        #store the transition in the memory
        self.memory.append((state, action, reward, next_state, done))

        #wait until the memory holds enough transitions
        if (len(self.memory) < self.learning_starts):
            return

        #pick a random minibatch of transitions
        batch = random.sample(self.memory, self.batch_size)

        #convert the minibatch into tensors
        states = torch.zeros(self.batch_size, self.n_states)
        next_states = torch.zeros(self.batch_size, self.n_states)
        actions = torch.zeros(self.batch_size, dtype=torch.long)
        rewards = torch.zeros(self.batch_size)
        dones = torch.zeros(self.batch_size)
        for i in range(self.batch_size):
            s, a, r, next_s, d = batch[i]
            #one-hot encoding of both states
            states[i, s] = 1.0
            next_states[i, next_s] = 1.0
            actions[i] = a
            rewards[i] = r
            dones[i] = float(d)

        #predicted values for the actions really played
        q_values = self.q_net(states)                                 #shape (64, 4)
        q_pred = q_values[torch.arange(self.batch_size), actions]     #shape (64)

        #targets
        with torch.no_grad():
            next_q_max = self.target_net(next_states).max(dim=1).values   #shape (64)
            targets = rewards + self.gamma * next_q_max * (1 - dones)     #shape (64)

        #the loss and the correction (gradient descent)
        loss = self.loss_fn(q_pred, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        #copy the main network into the target network every target_update steps
        self.learn_steps += 1
        if (self.learn_steps % self.target_update == 0):
            self.target_net.load_state_dict(self.q_net.state_dict())


class DQNAgentGym(Agent):

    def __init__(self, state_dim, n_actions, lr, gamma, epsilon,
                 batch_size, memory_size, learning_starts, target_update):

        super().__init__(n_actions)

        #size of the state vector : 4 for cartpole, 2 for mountain car
        #(replaces n_states : no one-hot anymore, the state is already a vector of floats)
        self.state_dim = state_dim
        #learning rate of the optimiser (replaces alpha)
        self.lr = lr
        #discount factor
        self.gamma = gamma
        #exploration probability
        self.epsilon = epsilon
        #nb of transitions used at each lr
        self.batch_size = batch_size
        #no learning before the memory holds this many transition
        self.learning_starts = learning_starts
        #nb of learning steps btw two copies into target network
        self.target_update = target_update

        #main network that replaces the Q table
        #the input is the state vector : 4 or 2
        #the output is one value per action : 2 or 3
        self.q_net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.ReLU(),
            nn.Linear(64, n_actions)
        )
        #target network has the same architecture =
        # = used as a copy to compute targets
        self.target_net = nn.Sequential(
                nn.Linear(state_dim, 64),
                nn.ReLU(),
                nn.Linear(64,64),
                nn.ReLU(),
                nn.Linear(64, n_actions)
            )
        #same weights as the main network
        self.target_net.load_state_dict(self.q_net.state_dict())

        #replay memory : the oldest transitions are deleted when full
        self.memory = deque(maxlen=memory_size)
        #optimizer : only the main network is trained
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.lr)
        #loss : mean of the squared td erros of the mini batch
        self.loss_fn = nn.MSELoss()
        #counts the lr steps
        self.learn_steps=0


    def act(self, state):

        #exploration or exploitation choice
        rand_number = random.random()
        if (rand_number < self.epsilon):
            #like the random agent, we explore in a random direction
            return random.randrange(self.n_actions)

        else:
            #the state is already a vector of floats : we just convert it into a tensor
            state_tensor = torch.tensor(state, dtype=torch.float32)
            #all actions knowing the current state (no gradient needed to choose)
            with torch.no_grad():
                q_row = self.q_net(state_tensor)
            #returns the pos of the best value
            pos_choice = int(q_row.argmax())
            return pos_choice


    def learn(self, state, action, reward, next_state, done):
        #store the transition in the memory
        self.memory.append((state, action, reward, next_state, done))

        #wait until the memory holds enough transitions
        if (len(self.memory) < self.learning_starts):
            return

        #pick a random minibatch of transitions
        batch = random.sample(self.memory, self.batch_size)

        #convert the minibatch into tensors
        states = torch.zeros(self.batch_size, self.state_dim)
        next_states = torch.zeros(self.batch_size, self.state_dim)
        actions = torch.zeros(self.batch_size, dtype=torch.long)
        rewards = torch.zeros(self.batch_size)
        dones = torch.zeros(self.batch_size)
        for i in range(self.batch_size):
            s, a, r, next_s, d = batch[i]
            #the whole state vector goes in row i
            states[i] = torch.tensor(s, dtype=torch.float32)
            next_states[i] = torch.tensor(next_s, dtype=torch.float32)
            actions[i] = a
            rewards[i] = r
            dones[i] = float(d)

        #predicted values for the actions really played
        q_values = self.q_net(states)                                 #shape (64, n_actions)
        q_pred = q_values[torch.arange(self.batch_size), actions]     #shape (64)

        #targets
        with torch.no_grad():
            next_q_max = self.target_net(next_states).max(dim=1).values   #shape (64)
            targets = rewards + self.gamma * next_q_max * (1 - dones)     #shape (64)

        #the loss and the correction (gradient descent)
        loss = self.loss_fn(q_pred, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        #copy the main network into the target network every target_update steps
        self.learn_steps += 1
        if (self.learn_steps % self.target_update == 0):
            self.target_net.load_state_dict(self.q_net.state_dict())





class ActorCriticAgent(Agent):


    def __init__(self, state_dim, n_actions, lr_actor, lr_critic, gamma):

        super().__init__(n_actions)

        #size of the state vector : 4 for cartpole, 2 for mountain car
        self.state_dim = state_dim
        #discount factor
        self.gamma = gamma

        #actor : state -> one probability per action (the policy pi(a|s))
        #softmax turns the outputs into positive numbers that sum to 1
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
            nn.Softmax(dim=-1)
        )
        #critic : state -> one value V(s), the expected return from this state
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        #one optimizer per network, each with its own learning rate
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

        #transitions of the current episode : the update is done at the end of the episode
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []


    def act(self, state):
        state_tensor = torch.tensor(state, dtype=torch.float32)
        #probabilities of each action (no gradient needed to choose)
        with torch.no_grad():
            probs = self.actor(state_tensor)
        #draw an action according to the probabilities : no epsilon needed,
        #the exploration comes from the randomness of the draw
        action = int(torch.multinomial(probs, 1))
        return action


    def learn(self, state, action, reward, next_state, terminated, truncated):
        #store the transition of this step
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)

        #no update before the end of the episode
        if (not terminated and not truncated):
            return

        #return v_t of each step, computed backwards : v_t = r_t + gamma * v_t+1
        #if the episode is only cut by the clock, the future is estimated by the critic
        if (terminated):
            future = 0.0
        else:
            with torch.no_grad():
                future = float(self.critic(torch.tensor(next_state, dtype=torch.float32))[0])
        returns = np.zeros(len(self.rewards))
        for t in reversed(range(len(self.rewards))):
            future = self.rewards[t] + self.gamma * future
            returns[t] = future

        #the whole episode as tensors
        states = torch.tensor(np.array(self.states), dtype=torch.float32)        #shape (T, state_dim)
        actions = torch.tensor(self.actions, dtype=torch.long)                    #shape (T)
        returns = torch.tensor(returns, dtype=torch.float32)                      #shape (T)

        #value of each state predicted by the critic
        values = self.critic(states).squeeze(1)                                   #shape (T)

        #the advantage : better or worse than what the critic expected ?
        #A(s,a) = v_t - V(s) (david silver, lecture 7)
        advantages = returns - values

        #critic correction : make V(s) closer to the real return
        critic_loss = (advantages ** 2).mean()
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        #actor correction : raise log pi(a|s) if the advantage is > 0, lower it if < 0
        probs = self.actor(states)                                                #shape (T, n_actions)
        #small number added to avoid log(0)
        log_probs = torch.log(probs[torch.arange(len(self.actions)), actions] + 1e-8)
        #detach : the advantage is a constant for the actor
        actor_loss = -(log_probs * advantages.detach()).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        #empty the memory for the next episode
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []



class PPOAgent(Agent):


    def __init__(self, state_dim, n_actions, lr_actor, lr_critic, gamma, lam, clip_eps, n_steps, n_epochs, batch_size, entropy_coef):

        super().__init__(n_actions)

        #size of the state vector : 4 for cartpole, 2 for mountain car
        self.state_dim = state_dim
        #discount factor
        self.gamma = gamma
        #lambda of the GAE : 0 -> only the TD error, 1 -> the real return of the episode
        self.lam = lam
        #epsilon of the clip : the ratio new/old policy must stay in [1 - eps, 1 + eps]
        self.clip_eps = clip_eps
        #nb of steps collected before each update (can contain several episodes)
        self.n_steps = n_steps
        #nb of passes on the same collected data
        self.n_epochs = n_epochs
        #size of the small pieces (minibatches) of the collected data
        self.batch_size = batch_size
        #weight of the entropy bonus : keeps the policy a bit random to keep exploring
        self.entropy_coef = entropy_coef

        #actor : state -> one probability per action (the policy pi(a|s))
        #softmax turns the outputs into positive numbers that sum to 1
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
            nn.Softmax(dim=-1)
        )
        #critic : state -> one value V(s), the expected return from this state
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        #one optimizer per network, each with its own learning rate
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

        #transitions collected 
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        #needed now because the memory can contain several episodes
        self.terminateds = []
        self.truncateds = []


    def act(self, state):
        state_tensor = torch.tensor(state, dtype=torch.float32)
        #probabilities of each action (no gradient needed to choose)
        with torch.no_grad():
            probs = self.actor(state_tensor)
        #draw an action according to the probabilities : no epsilon needed,
        #the exploration comes from the randomness of the draw
        action = int(torch.multinomial(probs, 1))
        return action


    def learn(self, state, action, reward, next_state, terminated, truncated):
        #store the transition of this step
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.terminateds.append(terminated)
        self.truncateds.append(truncated)

        #no update before n_steps steps are collected
        if (len(self.states) < self.n_steps):
            return

        #the collected data as tensors
        states = torch.tensor(np.array(self.states), dtype=torch.float32)          #shape (T, state_dim)
        next_states = torch.tensor(np.array(self.next_states), dtype=torch.float32) #shape (T, state_dim)
        actions = torch.tensor(self.actions, dtype=torch.long)                      #shape (T)
        T = len(self.states)

        #everything computed with the OLD policy and the OLD critic, frozen before the epochs
        with torch.no_grad():
            values = self.critic(states).squeeze(1)                                 #shape (T)
            next_values = self.critic(next_states).squeeze(1)                       #shape (T)
            old_probs = self.actor(states)                                          #shape (T, n_actions)
            old_log_probs = torch.log(old_probs[torch.arange(T), actions] + 1e-8)   #shape (T)

        #GAE, computed backwards :
        #delta_t = r_t + gamma * V(s_t+1) - V(s_t)
        #A_t = delta_t + gamma * lambda * A_t+1
        advantages = np.zeros(T)
        gae = 0.0
        for t in reversed(range(T)):
            #if the episode really ended, there is no future
            #if it is only cut by the clock, the future is estimated by the critic
            if (self.terminateds[t]):
                next_value = 0.0
            else:
                next_value = float(next_values[t])
            delta = self.rewards[t] + self.gamma * next_value - float(values[t])
            #end of an episode : the A_t+1 kept in gae belongs to another episode, forget it
            if (self.terminateds[t] or self.truncateds[t]):
                gae = 0.0
            gae = delta + self.gamma * self.lam * gae
            advantages[t] = gae

        advantages = torch.tensor(advantages, dtype=torch.float32)                  #shape (T)
        #target of the critic : A = target - V(s) so target = A + V(s)
        returns = advantages + values                                               #shape (T)
        #normalisation : mean 0 and std 1, the size of the steps no longer depends on the scale of the rewards
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        #several passes on the same data, the clip makes it safe
        for epoch in range(self.n_epochs):
            #shuffle the steps, then cut them in minibatches
            permutation = np.random.permutation(T)
            for start in range(0, T, self.batch_size):
                idx = torch.tensor(permutation[start:start + self.batch_size], dtype=torch.long)

                #actor correction with the clipped objective
                probs = self.actor(states[idx])                                     #shape (B, n_actions)
                #small number added to avoid log(0)
                log_probs = torch.log(probs[torch.arange(len(idx)), actions[idx]] + 1e-8)
                #ratio pi_new(a|s) / pi_old(a|s), with exp(log a - log b) = a / b
                ratio = torch.exp(log_probs - old_log_probs[idx])
                unclipped = ratio * advantages[idx]
                clipped = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages[idx]
                #entropy : big when the probabilities are close to each other, 0 when one action is sure
                entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()
                #min : always the pessimistic version, - because the optimizer minimises
                actor_loss = -torch.min(unclipped, clipped).mean() - self.entropy_coef * entropy
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                #critic correction : make V(s) closer to the target
                new_values = self.critic(states[idx]).squeeze(1)                    #shape (B)
                critic_loss = ((returns[idx] - new_values) ** 2).mean()
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()

        #empty the memory for the next collection
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.terminateds = []
        self.truncateds = []


