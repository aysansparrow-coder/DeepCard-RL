"""
test_self_play.py

Tests:
- SelfPlayTrainer creation
- Agent and opponent initialization
- Network synchronization
- Environment opponent connection
"""

import torch

from training.self_play_trainer import SelfPlayTrainer


print("===== Self Play Test =====")


# --------------------------------------------------
# Create trainer
# --------------------------------------------------

trainer = SelfPlayTrainer(
    dataset="motorcycle"
)


# --------------------------------------------------
# Check agents
# --------------------------------------------------

print("\nAgent created:")
print(trainer.agent)


print("\nOpponent created:")
print(trainer.opponent)



assert trainer.agent is not None
assert trainer.opponent is not None



# --------------------------------------------------
# Compare parameters before update
# --------------------------------------------------

different = False


for p1, p2 in zip(
    trainer.agent.policy_network.parameters(),
    trainer.opponent.policy_network.parameters()
):

    if not torch.equal(p1, p2):
        different = True
        break



print(
    "\nNetworks different before update:",
    different
)



# --------------------------------------------------
# Modify agent weights
# --------------------------------------------------

with torch.no_grad():

    for param in trainer.agent.policy_network.parameters():

        param.add_(1.0)

        break



# --------------------------------------------------
# Update opponent
# --------------------------------------------------

trainer.update_opponent()



# --------------------------------------------------
# Check synchronization
# --------------------------------------------------

synchronized = True


for p1, p2 in zip(
    trainer.agent.policy_network.parameters(),
    trainer.opponent.policy_network.parameters()
):

    if not torch.equal(p1, p2):

        synchronized = False
        break



print(
    "Networks synchronized after update:",
    synchronized
)



assert synchronized



# --------------------------------------------------
# Check environment
# --------------------------------------------------

print(
    "\nEnvironment agent:"
)

print(
    trainer.environment.agent
)


assert trainer.environment.agent is trainer.opponent



print(
    "\nSelf Play test passed."
)