import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


#folder with one .npz file per (game, agent, seed) : returns, losses, entropies
RESULTS = "results"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)

games = ["gridworld", "cartpole", "mountaincar"]
game_titles = {"gridworld": "Gridworld", "cartpole": "CartPole", "mountaincar": "MountainCar"}
agents = ["tabular", "dqn", "ac"]
agent_titles = {"tabular": "Tabular Q-learning", "dqn": "DQN", "ac": "Actor-critic"}
#one fixed color per agent, the same in every figure
colors = {"tabular": "#2a78d6", "dqn": "#eb6834", "ac": "#1baf7a"}
#name of the loss for each agent
loss_titles = {"tabular": "|TD error|",
               "dqn": "MSE loss",
               "ac": "critic loss"}
#best possible return, drawn as a reference line
#gridworld : 8 moves minimum from (3,0) to (0,5), so 7 x (-1) + 100 = 93
best = {"gridworld": 93, "cartpole": 500, "mountaincar": None}
seeds = [0, 1, 2]

INK = "#1f1f1e"
MUTED = "#6b6a63"
GRID = "#e4e3dd"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160,
})


def load(game, agent, key):
    #one row per seed
    runs = []
    for s in seeds:
        path = os.path.join(RESULTS, game + "_" + agent + "_" + str(s) + ".npz")
        if os.path.exists(path):
            runs.append(np.load(path)[key])
    return np.array(runs)


def smooth(x, window):
    #moving average that ignores missing values (nan)
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        chunk = x[max(0, i - window + 1): i + 1]
        chunk = chunk[~np.isnan(chunk)]
        if len(chunk) > 0:
            out[i] = chunk.mean()
    return out


def band(ax, runs, color, window, label):
    #mean over the seeds (line) and min / max over the seeds (band)
    curves = np.array([smooth(r, window) for r in runs])
    x = np.arange(1, curves.shape[1] + 1)
    with np.errstate(all="ignore"):
        mean = np.nanmean(curves, axis=0)
        low = np.nanmin(curves, axis=0)
        high = np.nanmax(curves, axis=0)
    ax.fill_between(x, low, high, color=color, alpha=0.18, linewidth=0)
    ax.plot(x, mean, color=color, linewidth=2, label=label)
    return mean


#figure 1 per game : learning curve (top) and loss (bottom) for each agent
for game in games:
    random_runs = load(game, "random", "returns")
    random_level = random_runs.mean() if len(random_runs) else None

    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5))
    #same y axis for the 3 learning curves of a game, so they can be compared at a glance
    axes[0, 1].sharey(axes[0, 0])
    axes[0, 2].sharey(axes[0, 0])
    for j, agent in enumerate(agents):
        returns = load(game, agent, "returns")
        losses = load(game, agent, "losses")
        n_ep = returns.shape[1]
        window = max(10, n_ep // 25)

        ax = axes[0, j]
        mean = band(ax, returns, colors[agent], window, agent_titles[agent])
        if random_level is not None:
            ax.axhline(random_level, color=MUTED, linestyle="--", linewidth=1.2)
            ax.text(n_ep, random_level, " random", color=MUTED, va="center", fontsize=9)
        if best[game] is not None:
            ax.axhline(best[game], color=INK, linestyle=":", linewidth=1)
            ax.text(n_ep, best[game], " max", color=MUTED, va="center", fontsize=9)
        ax.set_title(agent_titles[agent] + ": return", fontsize=11, loc="left")
        ax.set_xlabel("episode")
        if j == 0:
            ax.set_ylabel("return")

        ax = axes[1, j]
        band(ax, losses, colors[agent], window, agent_titles[agent])
        if agent != "tabular":
            ax.set_yscale("log")
        ax.set_title(agent_titles[agent] + ": " + loss_titles[agent], fontsize=11, loc="left")
        ax.set_xlabel("episode")
        if j == 0:
            ax.set_ylabel("loss")

    fig.suptitle(game_titles[game],
                 fontsize=13, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, game + "_learning_and_loss.png"))
    plt.close(fig)


#figure 2 per game : all agents on the same axis, x = environment steps (fair comparison)
for game in games:
    fig, ax = plt.subplots(figsize=(9, 5))
    for agent in agents:
        returns = load(game, agent, "returns")
        curves_x = []
        curves_y = []
        for r in returns:
            #length of each episode = number of steps (from the return and the rewards of the game)
            if game == "cartpole":
                lengths = r
            elif game == "mountaincar":
                lengths = -r
            else:
                #gridworld : -1 per step, +100 at the goal
                lengths = np.where(r > -200, 101 - r, 200)
            curves_x.append(np.cumsum(lengths))
            curves_y.append(smooth(r, max(10, len(r) // 25)))
        #common grid of steps, then mean over the seeds
        grid = np.linspace(0, min(c[-1] for c in curves_x), 300)
        ys = np.array([np.interp(grid, cx, cy) for cx, cy in zip(curves_x, curves_y)])
        mean = ys.mean(axis=0)
        ax.fill_between(grid, ys.min(axis=0), ys.max(axis=0), color=colors[agent], alpha=0.18, linewidth=0)
        ax.plot(grid, mean, color=colors[agent], linewidth=2, label=agent_titles[agent])
    random_runs = load(game, "random", "returns")
    ax.axhline(random_runs.mean(), color=MUTED, linestyle="--", linewidth=1.2, label="random")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("return")
    ax.set_title(game_titles[game] + ": return vs environment steps",
                 fontsize=12, loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, game + "_comparison.png"))
    plt.close(fig)


#figure 3 : entropy of the actor-critic policy, one panel per game
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for j, game in enumerate(games):
    ent = load(game, "ac", "entropies")
    window = max(10, ent.shape[1] // 25)
    band(axes[j], ent, colors["ac"], window, "entropy")
    n_actions = {"gridworld": 4, "cartpole": 2, "mountaincar": 3}[game]
    axes[j].axhline(np.log(n_actions), color=MUTED, linestyle="--", linewidth=1.2)
    axes[j].text(ent.shape[1], np.log(n_actions), " max", color=MUTED, va="center", fontsize=9)
    axes[j].set_ylim(bottom=0)
    axes[j].set_title(game_titles[game], fontsize=11, loc="left")
    axes[j].set_xlabel("episode")
    if j == 0:
        axes[j].set_ylabel("policy entropy")
fig.suptitle("Actor-critic: policy entropy",
             fontsize=13, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "actor_critic_entropy.png"))
plt.close(fig)


#summary table printed in the terminal
print("game | agent | mean of last 100 episodes per seed")
for game in games:
    for agent in ["random"] + agents:
        r = load(game, agent, "returns")
        print(game, "|", agent, "|", [round(float(x[-100:].mean()), 1) for x in r])