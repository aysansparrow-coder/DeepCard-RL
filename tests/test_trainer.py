from training.trainer import Trainer

trainer = Trainer()

print("Trainer created successfully.")

print("Episodes:")
print(trainer.episodes)

print("Observation size:")
print(trainer.agent.observation_size)

print("Action size:")
print(trainer.agent.action_size)