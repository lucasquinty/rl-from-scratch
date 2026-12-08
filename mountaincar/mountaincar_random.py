import gymnasium as gym

#humain pour voir la fenetre
env = gym.make("MountainCar-v0", render_mode="human")

print("observation space :", env.observation_space)
print("action space :", env.action_space)


for episode in range(5):
    obs, info = env.reset(seed=episode)
    total_reward = 0
    done = False

    while not done :
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward 
        done = terminated or truncated

        print("episode", episode, "récompense :", total_reward, "terminated :", terminated, "truncated :", truncated)




env.close()

