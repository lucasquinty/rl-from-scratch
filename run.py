# experiment harness: same hyperparameters as Lucas's scripts, records return and loss per episode
import sys, random, numpy as np, torch, gymnasium as gym
torch.set_num_threads(1)
from agents import RandomAgent, QLearningAgent, DQNAgent, DQNAgentGym, ActorCriticAgent
from gridworld.gridworld import GridWorld
game, kind, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

# loss-returning copies of learn (same maths as the agents, only the loss value is kept)
def q_learn(agent, s, a, r, ns, done):
    target = r if done else r + agent.gamma * agent.q_table[ns].max()
    td = target - agent.q_table[s, a]
    agent.q_table[s, a] += agent.alpha * td
    return abs(td)

def dqn_learn(agent, s, a, r, ns, done, dim, onehot):
    agent.memory.append((s, a, r, ns, done))
    if len(agent.memory) < agent.learning_starts: return None
    batch = random.sample(agent.memory, agent.batch_size)
    S = torch.zeros(agent.batch_size, dim); NS = torch.zeros(agent.batch_size, dim)
    A = torch.zeros(agent.batch_size, dtype=torch.long); R = torch.zeros(agent.batch_size); Dn = torch.zeros(agent.batch_size)
    for i in range(agent.batch_size):
        bs, ba, br, bns, bd = batch[i]
        if onehot: S[i, bs] = 1.0; NS[i, bns] = 1.0
        else: S[i] = torch.tensor(bs, dtype=torch.float32); NS[i] = torch.tensor(bns, dtype=torch.float32)
        A[i] = ba; R[i] = br; Dn[i] = float(bd)
    qp = agent.q_net(S)[torch.arange(agent.batch_size), A]
    with torch.no_grad():
        tg = R + agent.gamma * agent.target_net(NS).max(dim=1).values * (1 - Dn)
    loss = agent.loss_fn(qp, tg)
    agent.optimizer.zero_grad(); loss.backward(); agent.optimizer.step()
    agent.learn_steps += 1
    if agent.learn_steps % agent.target_update == 0:
        agent.target_net.load_state_dict(agent.q_net.state_dict())
    return loss.item()

def ac_learn(agent, s, a, r, ns, te, tr):
    # same as ActorCriticAgent.learn, returns (critic loss, entropy) at the end of the episode
    agent.states.append(s); agent.actions.append(a); agent.rewards.append(r); agent.next_states.append(ns)
    if not te and not tr: return None
    if te: fut = 0.0
    else:
        with torch.no_grad(): fut = float(agent.critic(torch.tensor(ns, dtype=torch.float32))[0])
    G = np.zeros(len(agent.rewards))
    for t in reversed(range(len(agent.rewards))):
        fut = agent.rewards[t] + agent.gamma * fut; G[t] = fut
    S = torch.tensor(np.array(agent.states), dtype=torch.float32)
    A = torch.tensor(agent.actions, dtype=torch.long); G = torch.tensor(G, dtype=torch.float32)
    adv = G - agent.critic(S).squeeze(1)
    cl = (adv ** 2).mean()
    agent.critic_optimizer.zero_grad(); cl.backward(); agent.critic_optimizer.step()
    P = agent.actor(S)
    lp = torch.log(P[torch.arange(len(agent.actions)), A] + 1e-8)
    al = -(lp * adv.detach()).mean()
    agent.actor_optimizer.zero_grad(); al.backward(); agent.actor_optimizer.step()
    ent = float(-(P * torch.log(P + 1e-8)).sum(dim=1).mean())
    agent.states = []; agent.actions = []; agent.rewards = []; agent.next_states = []
    return cl.item(), ent

# environment setup
if game == "gridworld":
    gw = GridWorld(); n_actions = 4
    def reset(ep): return gw.reset()
    def step(a): return gw.step(a)
else:
    env = gym.make("CartPole-v1" if game == "cartpole" else "MountainCar-v0")
    n_actions = env.action_space.n
    def reset(ep): return env.reset(seed=seed * 100000 + ep)[0]
    def step(a):
        o, r, te, tr, _ = env.step(a); return o, r, te, tr
lows = highs = None
if game == "cartpole":
    lows = np.array([-2.4, -3.0, -0.21, -3.5]); highs = np.array([2.4, 3.0, 0.21, 3.5]); nb = (6, 6, 6, 6)
if game == "mountaincar":
    lows = env.observation_space.low; highs = env.observation_space.high; nb = (20, 20)

def prep(o):
    # converts the raw observation into what each agent expects
    if game == "gridworld":
        if kind == "ac":
            v = np.zeros(36, dtype=np.float32); v[o] = 1.0; return v
        return o
    if kind == "tabular":
        b = np.clip(((o - lows) / (highs - lows) * np.array(nb)).astype(int), 0, np.array(nb) - 1)
        return int(np.ravel_multi_index(b, nb))
    if game == "mountaincar" and kind in ("dqn", "ac"):
        return (o - lows) / (highs - lows) * 2 - 1
    return o

# agents and episodes, copied from Lucas's scripts
if kind == "random":
    agent = RandomAgent(n_actions); n_ep = {"gridworld": 1000, "cartpole": 1000, "mountaincar": 500}[game]
elif kind == "tabular":
    if game == "gridworld":
        agent = QLearningAgent(36, 4, 0.01, 0.9, 0.9); n_ep = 1000; emin, edec = 0.05, 0.9995
    elif game == "cartpole":
        agent = QLearningAgent(1296, 2, alpha=0.1, gamma=0.99, epsilon=1.0); n_ep = 10000; emin, edec = 0.01, 0.998
    else:
        agent = QLearningAgent(400, 3, alpha=0.1, gamma=0.99, epsilon=1.0); n_ep = 5000; emin, edec = 0.0, 0.999
elif kind == "dqn":
    if game == "gridworld":
        agent = DQNAgent(36, 4, 0.001, 0.9, 1.0, 64, 10000, 500, 200); dim = 36
    else:
        dim = 4 if game == "cartpole" else 2
        agent = DQNAgentGym(dim, n_actions, lr=0.001, gamma=0.99, epsilon=1.0,
                            batch_size=64, memory_size=50000, learning_starts=1000, target_update=500)
    n_ep = 500; emin, edec = 0.05, 0.99
else:
    if game == "gridworld":
        agent = ActorCriticAgent(36, 4, lr_actor=0.001, lr_critic=0.005, gamma=0.9); n_ep = 1000
    elif game == "cartpole":
        agent = ActorCriticAgent(4, 2, lr_actor=0.001, lr_critic=0.005, gamma=0.99); n_ep = 1000
    else:
        agent = ActorCriticAgent(2, 3, lr_actor=0.001, lr_critic=0.005, gamma=0.99); n_ep = 500

returns = []; losses = []; entropies = []; success = []
for ep in range(n_ep):
    s = prep(reset(ep)); tot = 0; done = False; ep_losses = []; ent = np.nan
    while not done:
        a = agent.act(s)
        o, r, te, tr = step(a)
        ns = prep(o)
        if kind == "tabular": ep_losses.append(q_learn(agent, s, a, r, ns, te))
        elif kind == "dqn":
            l = dqn_learn(agent, s, a, r, ns, te, dim, game == "gridworld")
            if l is not None: ep_losses.append(l)
        elif kind == "ac":
            out = ac_learn(agent, s, a, r, ns, te, tr)
            if out is not None: ep_losses.append(out[0]); ent = out[1]
        s = ns; tot += r; done = te or tr
    if kind in ("tabular", "dqn"): agent.epsilon = max(emin, agent.epsilon * edec)
    returns.append(tot); success.append(bool(te))
    losses.append(np.mean(ep_losses) if ep_losses else np.nan); entropies.append(ent)
np.savez("results/%s_%s_%d.npz" % (game, kind, seed), returns=np.array(returns), losses=np.array(losses),
         entropies=np.array(entropies), success=np.array(success))
print(game, kind, seed, "episodes", n_ep, "last 100 mean", round(float(np.mean(returns[-100:])), 1),
      "successes", int(np.sum(success)), flush=True)