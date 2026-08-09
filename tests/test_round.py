from core.environment import CardGameEnvironment


env = CardGameEnvironment(
    dataset="airplane"
)


obs, info = env.reset()


print(obs)


for i in range(5):

    action = 0

    obs, reward, done, truncated, info = env.step(action)

    print("\nRound:", i+1)
    print("Reward:", reward)
    print("Info:", info)

    env.render()

    if done:
        break