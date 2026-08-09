"""
heuristic_agent.py

Responsibilities
----------------
This module defines the HeuristicAgent.

The HeuristicAgent is a rule-based agent that selects actions according
to predefined heuristics instead of learning from experience.

Its purpose is to provide a stronger baseline than the RandomAgent for
evaluating reinforcement learning agents.

Main Responsibilities
---------------------
- Receive the current observation.
- Apply predefined decision rules.
- Select an action according to those rules.
- Produce deterministic behavior.

Common Agent Interface
----------------------
This agent follows the same public interface as other agents.

Typical Operations
------------------
select_action(observation)
    Choose an action using heuristic rules.

reset()
    Reset temporary internal state.

save(path)
    No operation.

load(path)
    No operation.

Input
-----
Observation vector produced by ObservationBuilder.

Output
------
A valid action.

Design Principles
-----------------
- No learning.
- No replay buffer.
- No neural networks.
- Deterministic decisions.
"""

import numpy as np


class HeuristicAgent:
    """
    Rule-based baseline agent.

    The agent always selects the strongest feature of the
    current visible card according to the feature direction.

    If

        direction = 1

    larger normalized values are preferred.

    If

        direction = -1

    smaller normalized values are preferred.
    """


    def __init__(self, action_space_size):

        self.action_space_size = action_space_size

    def select_action(self, observation):
        """
        Select the best feature according to a fixed heuristic.

        Parameters
        ----------
        observation : numpy.ndarray

        Returns
        -------
        int
            Selected feature index.
        """

        # Observation format:
        #
        # value_1
        # direction_1
        # value_2
        # direction_2
        # ...
        #
        # Last three entries are:
        #
        # player_card_count
        # opponent_card_count
        # normalized_round

        feature_count = (len(observation) - 3) // 2

        scores = []

        for i in range(feature_count):

            value = observation[2 * i]

            direction = observation[2 * i + 1]

            # Larger is better
            if direction > 0:
                score = value

            # Smaller is better
            else:
                score = 1.0 - value

            scores.append(score)

        return int(np.argmax(scores))

    def reset(self):
        """
        Reset internal state.

        This agent has no internal state.
        """
        pass

    def save(self, path):
        """
        Save agent.

        No operation is required.
        """
        pass

    def load(self, path):
        """
        Load agent.

        No operation is required.
        """
        pass