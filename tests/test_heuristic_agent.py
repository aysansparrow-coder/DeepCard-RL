"""
Simple test for HeuristicAgent.
"""

import numpy as np

from agents.heuristic_agent import HeuristicAgent


# ----------------------------------------------------
# Fake observation
#
# Observation format:
# [value1, dir1,
#  value2, dir2,
#  ...
#  player_cards,
#  opponent_cards,
#  round]
# ----------------------------------------------------

observation = np.array(
    [
        0.95,  1,      # Speed
        0.60,  1,      # Power
        0.20, -1,      # Fuel consumption
        0.80,  1,      # Acceleration
        0.45, -1,      # Weight

        16,            # player cards
        16,            # opponent cards
        0.10           # normalized round
    ],
    dtype=np.float32
)


agent = HeuristicAgent(
    action_space_size=5
)


action = agent.select_action(
    observation
)


print("Selected action:", action)

assert 0 <= action < 5

print("HeuristicAgent test passed.")