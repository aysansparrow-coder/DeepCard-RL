import torch

state = torch.load(
    "models/selfplay_dqn_final.pt",
    map_location="cpu"
)

print("Input layer weight shape:")
print(state["network.0.weight"].shape)

print()

print("Output layer weight shape:")
print(state["network.4.weight"].shape)