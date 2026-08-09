from training.trainer import Trainer

trainer = Trainer()

for i in range(5):

    reward, length = trainer.train_episode()

    print(
        f"Episode {i+1}:",
        "Reward =", reward,
        "Length =", length
    )


print("Replay Buffer:", len(trainer.agent.memory))

print("Loss count:", len(trainer.loss_history))

print("Episode finished.")

print("Reward:", reward)

print("Length:", length)

print("Replay Buffer:", len(trainer.agent.memory))

print("Loss values:", len(trainer.loss_history))