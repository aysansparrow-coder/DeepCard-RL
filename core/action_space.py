"""
action_space.py

Defines available actions for the card game.

The agent does not choose a card.
The agent chooses which feature of the current card
should be used for comparison.
"""


class ActionSpace:
    """
    Manages available actions.

    Each action corresponds to selecting
    one card feature.
    """


    def __init__(self, feature_names):

        self.feature_names = feature_names


    def size(self):
        """
        Return number of possible actions.
        """

        return len(self.feature_names)



    def get_feature(self, action):

        """
        Convert action index into feature name.
        """

        return self.feature_names[action]



    def get_actions(self):

        """
        Return all available actions.
        """

        return list(range(len(self.feature_names)))