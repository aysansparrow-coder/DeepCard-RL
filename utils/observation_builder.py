"""
observation_builder.py

Responsibilities
----------------
This module defines the ObservationBuilder.

The ObservationBuilder converts the current visible game state into a
fixed-length numerical observation vector that can be used as the input
to a reinforcement learning agent.

It acts as the bridge between the card game environment and the neural
network while remaining completely independent from both the game logic
and the learning algorithm.

Main Responsibilities
---------------------
- Extract observable information from the current game state.
- Normalize every card feature independently.
- Encode feature directions.
- Encode public environment information.
- Construct a fixed-length observation vector.
- Preserve a consistent feature ordering.

Internal Processing Pipeline
----------------------------

1. Feature Extraction

    - Read the current visible card.
    - Read public environment information.

2. Feature Preprocessing

    - Normalize numerical feature values.
    - Encode feature directions.
    - Normalize environment values.

3. Observation Construction

    - Concatenate all processed values.
    - Produce one numerical vector.
    - Preserve a fixed ordering.

Observation Structure
---------------------

Observation =
    Current Card Representation
    +
    Environment Representation

Current Card Representation
---------------------------

For every feature:

    (normalized_value, direction)

Example

Speed
    normalized value
    direction

Weight
    normalized value
    direction

...

Environment Representation
--------------------------

Includes

- Agent card count
- Opponent card count
- Normalized round number

Typical Operations
------------------

build(...)
    Build the complete observation vector.

extract_card_features(...)
    Extract raw card values.

normalize_features(...)
    Normalize card values.

encode_directions(...)
    Encode comparison directions.

build_environment_features(...)
    Build environment information.

This module MUST NOT
--------------------
- Implement game rules.
- Compare cards.
- Compute rewards.
- Choose actions.
- Read datasets.
- Train neural networks.
- Store replay experiences.
- Access hidden opponent cards.

Dependencies
------------
- Card
- Player
- Normalizer
- config.py

Used By
-------
- Environment

Input
-----

Current visible card

Player information

Opponent public information

Current round number

Output
------

One NumPy observation vector.

Design Principles
-----------------
- Include only observable information.
- Never expose hidden cards.
- Keep preprocessing independent from learning.
- Keep observation size fixed for a given dataset.
- Separate feature extraction from preprocessing.

Notes
-----
The ObservationBuilder prepares observations but never performs
learning.

Its only responsibility is converting raw game information into a
consistent numerical vector.
"""

import numpy as np




class ObservationBuilder:
    """
    Builds observations for the reinforcement learning agent.
    """

    def __init__(
        self,
        max_rounds,
        normalizer
    ):
        """
        Parameters
        ----------
        max_rounds : int
            Maximum number of rounds.

        normalizer : Normalizer
            Fitted feature normalizer.
        """

        self.max_rounds = max_rounds

        self.normalizer = normalizer

        self.observation_size = (
            len(self.normalizer.minimum) * 2 + 3
        )


    def build(
        self,
        player,
        opponent,
        round_number
    ):
        """
        Build the observation vector.

        Parameters
        ----------
        player : Player

        opponent : Player

        round_number : int

        Returns
        -------
        numpy.ndarray
        """

        card = player.get_top_card()

        if card is None:
            return np.zeros(
                self.observation_size,
                dtype=np.float32
            )

        observation = []

            # ------------------------------------
        # Card features
        # ------------------------------------

        for feature, value in card.features.items():

            direction = card.directions[feature]

            value = self.normalizer.normalize(
                feature,
                value
            )

            observation.append(value)

            observation.append(direction)

        # ------------------------------------
        # Environment features
        # ------------------------------------

        observation.append(player.card_count())

        observation.append(opponent.card_count())

        observation.append(
            round_number / self.max_rounds
        )

        return np.array(
            observation,
            dtype=np.float32
        )