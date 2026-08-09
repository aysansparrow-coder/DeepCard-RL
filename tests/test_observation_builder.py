from core.environment import CardGameEnvironment
from utils.observation_builder import ObservationBuilder

env = CardGameEnvironment(dataset="airplane")

obs, info = env.reset()

builder = env.observation_builder

observation = builder.build(
    player=env.player1,
    opponent=env.player2,
    round_number=env.round
)

print("Observation length:")
print(len(observation))

print("\nObservation:")
print(observation)