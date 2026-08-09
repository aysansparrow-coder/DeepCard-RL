import torch

from models.q_network import QNetwork



input_size = 15

action_size = 6



network = QNetwork(
    input_size,
    action_size
)



dummy_state = torch.randn(
    input_size
)



q_values = network(
    dummy_state
)



print("Network:")
print(network)


print("\nOutput:")
print(q_values)


print("\nOutput shape:")
print(q_values.shape)