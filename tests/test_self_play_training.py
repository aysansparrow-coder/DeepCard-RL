"""
Test self-play training episode.
"""

from training.self_play_trainer import SelfPlayTrainer


print("===== Self Play Training Test =====")


trainer = SelfPlayTrainer(
    dataset="motorcycle"
)


print("\nAgent:")
print(trainer.agent)


print("\nOpponent:")
print(trainer.opponent)


print("\nStarting episode...")


reward, length = trainer.train_episode()


print("\nEpisode finished")

print("Reward:")
print(reward)

print("Length:")
print(length)


print("\nReplay buffer size:")
print(len(trainer.agent.memory))


assert length > 0

assert len(trainer.agent.memory) > 0


print("\nSelf-play training episode test passed.")