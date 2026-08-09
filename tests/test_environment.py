from core.environment import CardGameEnvironment


# Create environment
env = CardGameEnvironment(
    dataset="motorcycle"
)

cards = env.loader.load()

print(cards[0].features.keys())
print(cards[0].directions.keys())

# Start a new game
observation, info = env.reset()


print("\n===== Environment Test =====")

print("Dataset:")
print(env.dataset_name)


print("\nTotal cards:")
print(env.total_cards)


print("\nFeatures:")
print(env.feature_names)


print("\nPlayer 1:")
print(env.player1)

print("Cards:")
print(env.player1.card_count())


print("\nPlayer 2:")
print(env.player2)

print("Cards:")
print(env.player2.card_count())


print("\nCurrent player:")
print(env.current_player)


print("\nObservation:")
print(observation)


print("\nInfo:")
print(info)