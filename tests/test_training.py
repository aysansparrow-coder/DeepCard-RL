from training.trainer import Trainer


trainer = Trainer()


stats = trainer.train()


print("Training finished.")

print(
    "Episodes:",
    len(stats["rewards"])
)

print(
    "Final reward:",
    stats["rewards"][-1]
)