"""
train.py

Entry point for DQN training.
"""

from training.trainer import Trainer


# ==========================================
# Select Dataset
# ==========================================

DATASET = "airplane"
# DATASET = "motorcycle"


def main():

    print("=================================")
    print("DQN TRAINING")
    print("=================================")
    print(f"Dataset : {DATASET}")

    trainer = Trainer(
        dataset=DATASET
    )

    results = trainer.train()

    print("\n=================================")
    print("TRAINING FINISHED")
    print("=================================")

    print(f"Episodes      : {len(results['rewards'])}")
    print(f"Final Reward  : {results['rewards'][-1]}")

    print(
        f"Model Saved : models/{DATASET}_dqn.pt"
    )


if __name__ == "__main__":
    main()