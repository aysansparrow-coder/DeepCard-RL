"""
normalizer.py

Responsibilities
----------------
This module defines the Normalizer.

The Normalizer transforms raw numerical feature values into normalized
values suitable for neural network input.

Each feature is normalized independently using statistics computed from
the selected card dataset.

The Normalizer performs only numerical preprocessing and remains
completely independent from both the game logic and the reinforcement
learning algorithm.

Main Responsibilities
---------------------
- Normalize feature values.
- Normalize each feature independently.
- Store normalization statistics.
- Preserve numerical ordering.
- Return normalized values.

Typical Operations
------------------

fit(cards)
    Compute normalization statistics from the dataset.

normalize(feature_name, value)
    Normalize a single feature value.

normalize_card(card)
    Normalize all features of one card.

normalize_vector(feature_dict)
    Normalize a dictionary of feature values.

Input
-----

Raw feature values.

Output
------

Normalized numerical values.

This module MUST NOT
--------------------
- Read JSON files.
- Build observations.
- Compare cards.
- Implement game rules.
- Compute rewards.
- Train neural networks.
- Choose actions.
- Modify feature directions.

Dependencies
------------
- numpy

Used By
-------
- ObservationBuilder

Design Principles
-----------------
- Follow the Single Responsibility Principle.
- Normalize each feature independently.
- Preserve ordering.
- Be deterministic.
- Remain independent from reinforcement learning.
- Reuse normalization statistics during the entire episode.

Architecture Notes
------------------
The Normalizer computes feature statistics once after the dataset has
been loaded.

During the game it simply applies the stored normalization parameters.

The ObservationBuilder decides which features are included in the final
observation.

Interaction Diagram
-------------------

          Loaded Cards
                │
                ▼
         fit(cards)
                │
                ▼
        Feature Statistics
                │
                ▼
          Normalizer
                │
                ▼
     Normalized Features
                │
                ▼
     ObservationBuilder
                │
                ▼
     Observation Vector

Notes
-----
Each feature is normalized independently using Min-Max normalization:

normalized =
(value - minimum) / (maximum - minimum)

The normalization statistics remain fixed throughout training on a given
dataset.

Feature directions are not modified by the Normalizer.
"""

import numpy as np


class Normalizer:
    """
    Performs feature-wise Min-Max normalization.
    """

    def __init__(self):

        self.minimum = {}

        self.maximum = {}


    def fit(self, cards):
        """
        Compute min/max for every feature.

        Parameters
        ----------
        cards : list[Card]
        """

        feature_names = cards[0].features.keys()

        for feature in feature_names:

            values = [
                card.features[feature]
                for card in cards
            ]

            self.minimum[feature] = min(values)

            self.maximum[feature] = max(values)


    def normalize(self, feature_name, value):

        minimum = self.minimum[feature_name]

        maximum = self.maximum[feature_name]

        if maximum == minimum:
            return 0.0

        return (value - minimum) / (maximum - minimum)


    def normalize_card(self, card):
        """
        Normalize all features of one card.
        """

        normalized = {}

        for feature, value in card.features.items():

            normalized[feature] = self.normalize(
                feature,
                value
            )

        return normalized


    def normalize_vector(self, feature_dict):
        """
        Normalize a dictionary of feature values.
        """

        normalized = {}

        for feature, value in feature_dict.items():

            normalized[feature] = self.normalize(
                feature,
                value
            )

        return normalized