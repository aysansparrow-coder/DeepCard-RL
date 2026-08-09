from core.environment import CardGameEnvironment


env = CardGameEnvironment(
    dataset="airplane"
)


obs, info = env.reset()


print("Actions:")
print(env.action_space.get_actions())


print("Action size:")
print(env.action_space.size())


print("Feature of action 0:")
print(
    env.action_space.get_feature(0)
)