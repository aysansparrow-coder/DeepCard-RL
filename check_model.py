import torch


model = torch.load(
    "models/dqn_final.pt",
    map_location="cpu"
)


print(
    model["network.0.weight"].shape
)

print(
    model["network.4.weight"].shape
)