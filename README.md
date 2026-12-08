# rl-from-scratch

Tabular Q-learning, DQN, actor-critic and PPO written from the equations in PyTorch, for anyone who wants to read small, single-file RL agents side by side.

## Why

Library agents hide the details that make RL fail: target networks, advantage estimation, clipping, reward scale. I implemented each one myself to understand those failures before applying RL to bus line regulation in my master's thesis.

## Demo

![CartPole: return and loss per episode](docs/cartpole_learning_and_loss.png)
![MountainCar: return and loss per episode](docs/mountaincar_learning_and_loss.png)
![PPO on CartPole and MountainCar](docs/ppo_learning_curves.png)

## Stack

Python, PyTorch, Gymnasium (CartPole-v1, MountainCar-v0), NumPy, Matplotlib, Weights & Biases for the sweeps.

## Run it

```bash
git clone https://github.com/lucasquinty/rl-from-scratch && cd rl-from-scratch
pip install -r requirements.txt
python cartpole/cartpole_ppo.py
```

## Results and limitations

**What works**
- CartPole: actor-critic reaches the maximum return of 500 around episode 450 and holds it. PPO first reaches 500 at episode 300 and scores 500 on the 5 evaluation episodes.
- MountainCar: PPO reaches the flag for the first time at episode 290, with a mean of -147.4 over 5 evaluation episodes. Tabular Q-learning on a discretised state space starts improving after about 1,500 episodes and reaches about -163 after 5,000.

**What does not work**
- DQN on CartPole peaks around 200 and stays unstable, it never reaches 500 within 500 episodes.
- Tabular Q-learning on CartPole plateaus between 160 and 220: the discretisation loses too much information.
- DQN and actor-critic on MountainCar stay at -200 for all 500 episodes. **Why DQN fails:** the reward is -1 per step, so every failed episode returns exactly -200, and epsilon-greedy exploration never reaches the flag by chance. The replay buffer only holds failures, so the network fits a flat target. That is why its loss goes down to about 1e-3 while the return does not move. It is an exploration problem, not a bug ([full diagnosis](docs/mountaincar_dqn_diagnosis.md)).

**What I would do differently**
- Give every algorithm the same episode budget and more seeds. The budgets differ here, so the curves are not a fair comparison, and the PPO curve comes from a single run.
- Report greedy evaluation returns separately from training returns everywhere.
- Finish and report the potential-based reward shaping experiment for MountainCar (`mountaincar/mountaincar_dqn_shaped.py`), which is still in progress.
