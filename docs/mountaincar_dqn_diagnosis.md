# Why DQN does not learn on MountainCar

I ran my DQN agent on MountainCar for 500 episodes. The return stays at -200 for
every single episode and the flag is never reached, while the same agent solves
CartPole. Here is the reason, which is not a bug in my code.

## 1. The reward carries no information

MountainCar gives -1 at every step until the car passes position 0.5, and the
episode is cut after 200 steps. So every episode that fails returns exactly -200.
Two very different policies get the same return, which means the targets of my
network are flat. The network converges to the same Q value everywhere, which is
-1 / (1 - gamma), so about -100 with gamma = 0.99, and the greedy policy on top of
that is arbitrary. This is a sparse reward problem, which is the opposite of
CartPole where I get +1 at every step so the signal is dense from the first episode.

## 2. Random exploration cannot solve the task

To reach the flag the car needs to build momentum, which takes around 100 actions
that are correlated with each other, where I push in the direction of the current
speed. Epsilon greedy picks uniform random actions, so the pushes cancel out and
the car stays at the bottom of the valley. In 200 steps the probability of
reaching the flag by chance is close to zero. Nothing ever lands in the replay
buffer except failures, so there is nothing to propagate back.

## 3. The two inputs have very different scales

The position lives in [-1.2, 0.6] and the speed in [-0.07, 0.07], which is about
17 times smaller. Without rescaling the network almost ignores the speed, and the
speed is the variable that decides the right action. I already rescale both inputs
to [-1, 1] in my scripts, so this one is fixed, but it would hide the two problems
above if it was not.

## What I do about it

I keep the reward of the environment to report my results, and I add a shaping
term only during training. I use potential based reward shaping from Ng, Harada
and Russell (1999), which adds

    gamma * phi(next_state) - phi(state)

to the reward, where phi is a potential over states. This form does not change
which policy is optimal, it only makes the signal dense, so I can still compare my
numbers with the literature.

I take phi as the mechanical energy of the car, which is the height of the track
plus the kinetic energy

    height(x)  = 0.45 * sin(3x) + 0.55
    kinetic(v) = 0.5 * (v / 0.07) ** 2
    phi        = shaping_coef * (height + kinetic)

The height goes from about 0.10 at the bottom of the valley to 0.999 at the flag,
so a car that swings higher on either side gets a positive reward. This is exactly
the "proportional to the highs and the lows" idea from the meeting.

Two details matter. First the coefficient, because one raw energy unit is tiny
next to the -1 of the environment, so I sweep shaping_coef over 10, 50, 100 and
300. Second the episode length, because 200 steps is short for a first success, so
I train with max_episode_steps = 1000 and I report the result on the standard 200
step version.

I also report the true return, which is the number of steps to the flag, and never
the shaped return, otherwise my curves compare to nothing.
