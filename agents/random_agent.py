"""
random_agent.py

===============================================================================
                            Random Baseline Agent
===============================================================================

Responsibilities
-----------------

This module defines a simple random agent used as a baseline
for evaluating the performance of learning-based agents.

The RandomAgent does not learn from experience.
It does not maintain memory, update parameters, or use observations.

At every step, it selects an action uniformly at random from
the available action space.


Main Responsibilities
---------------------

select_action(observation)
    Return a random valid action.


This module MUST NOT
--------------------

- Learn from environment interactions.
- Store experiences.
- Update neural networks.
- Compute rewards.
- Use game rules.
- Build observations.
- Normalize features.


Dependencies
------------

- random


Used By
-------

- Evaluator
- Baseline experiments
- Environment testing


Purpose
-------

The RandomAgent provides a performance baseline.

A trained DQN agent should achieve significantly better
performance compared with this agent.

Example:

Random Agent:

    Average Reward = X


DQN Agent:

    Average Reward = Y


If:

    Y > X

then the learning algorithm has successfully discovered
a useful policy.


Design Principles
-----------------

- Keep baseline implementation minimal.
- Follow the same interface as learning agents.
- Avoid dependencies on the training pipeline.


Notes
-----

The observation input is intentionally ignored because the
agent has no decision-making strategy.

The action distribution is:

    P(action) = 1 / number_of_actions

for every available action.
"""


import random



class RandomAgent:
    """
    Baseline agent that selects actions randomly.
    """


    def __init__(
        self,
        action_space_size
    ):
        """
        Initialize random agent.

        Parameters
        ----------
        action_space_size : int
            Number of available actions.
        """

        self.action_space_size = action_space_size



    def select_action(
        self,
        observation
    ):
        """
        Select a random action.

        Parameters
        ----------
        observation : numpy.ndarray
            Current environment observation.

            Ignored by this agent.

        Returns
        -------
        int
            Random valid action index.
        """


        return random.randint(
            0,
            self.action_space_size - 1
        )