"""
card.py

Responsibilities
----------------
This module defines the Card entity.

A Card represents a single game card and stores only the raw information
associated with that card.

The Card class is a data container and MUST NOT contain any game logic
or machine learning logic.

Main Responsibilities
---------------------
- Store the card identifier.
- Store the raw feature values.
- Store the direction of each feature.
- Provide access to the stored information.

Example
-------
Card
 ├── id
 ├── name (optional)
 ├── features
 │     ├── Speed
 │     ├── Power
 │     ├── Fuel
 │     └── ...
 └── directions
       ├── Higher is Better (+1)
       └── Lower is Better (-1)

This module MUST NOT
--------------------
- Normalize feature values.
- Compare cards.
- Determine the winner of a round.
- Compute rewards.
- Build observations.
- Know anything about DQN or neural networks.
- Read card datasets.

Dependencies
------------
None

Used By
-------
- CardLoader
- Deck
- ObservationBuilder
- Environment

Notes
-----
Feature values must always remain in their original (raw) form.
Normalization is performed later by the preprocessing pipeline.

The Card class should remain independent from the learning algorithm,
allowing the same game implementation to be used with DQN, PPO,
Q-Learning, or any other reinforcement learning algorithm.
"""
"""
card.py

Defines the Card entity.

The Card class stores raw card information only.
It does not contain game logic or learning logic.
"""


class Card:
    """
    Represents a single game card.

    A Card only stores information.
    It does not compare cards, calculate rewards,
    or interact with the environment.
    """

    def __init__(self, card_id, name, features, directions):
        """
        Initialize a Card object.

        Parameters
        ----------
        card_id : int or str
            Unique identifier of the card.

        name : str
            Card name.

        features : dict
            Raw feature values.

            Example:
            {
                "Speed_kmh": 800,
                "Power_kn": 234
            }

        directions : dict
            Feature comparison directions.

            Example:
            {
                "Speed_kmh": 1,
                "Weight_kg": -1
            }

            +1 means higher value is better.
            -1 means lower value is better.
        """

        self.id = card_id
        self.name = name
        self.features = features
        self.directions = directions


    def get_feature(self, feature_name):
        """
        Return raw value of a feature.

        No normalization or transformation is performed.
        """

        return self.features[feature_name]


    def get_direction(self, feature_name):
        """
        Return comparison direction of a feature.
        """

        return self.directions[feature_name]


    def get_features(self):
        """
        Return all raw feature values.
        """

        return self.features


    def get_directions(self):
        """
        Return all feature directions.
        """

        return self.directions


    def __repr__(self):
        """
        Developer-friendly representation.
        """

        return f"Card(id={self.id}, name='{self.name}')"

   