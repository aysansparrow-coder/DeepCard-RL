import pandas as pd
import matplotlib.pyplot as plt


# ==================================
# Load training results
# ==================================

file_path = "results/motorcycle_selfplay_training.csv"

data = pd.read_csv(file_path)


print("Columns:")
print(data.columns)

print(data.head())


# ==================================
# Reward Curve
# ==================================

plt.figure(figsize=(10,5))

plt.plot(
    data["Episode"],
    data["Reward"]
)

plt.title(
    "Average Reward During Self-Play Training"
)

plt.xlabel(
    "Episode"
)

plt.ylabel(
    "Reward"
)

plt.grid(True)

plt.savefig(
    "results/motorcycle_reward_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()



# ==================================
# Loss Curve
# ==================================

plt.figure(figsize=(10,5))

plt.plot(
    data["Episode"],
    data["Average Loss"]
)

plt.title(
    "DQN Training Loss During Self-Play"
)

plt.xlabel(
    "Episode"
)

plt.ylabel(
    "Average Loss"
)

plt.grid(True)

plt.savefig(
    "results/motorcycle_loss_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()



# ==================================
# Episode Length
# ==================================

plt.figure(figsize=(10,5))

plt.plot(
    data["Episode"],
    data["Episode Length"]
)

plt.title(
    "Average Episode Length During Training"
)

plt.xlabel(
    "Episode"
)

plt.ylabel(
    "Number of Steps"
)

plt.grid(True)

plt.savefig(
    "results/motorcycle_episode_length.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()