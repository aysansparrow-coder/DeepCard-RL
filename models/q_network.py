"""
q_network.py

Defines the neural network used by DQN.

The network estimates Q-values:

Q(state, action)

Input:
    Observation vector

Output:
    One Q-value for each possible action

This module contains only the neural network.
It does not:
- select actions
- store experiences
- train itself
- interact with environment
"""


import torch
import torch.nn as nn

from config import HIDDEN_LAYERS



class QNetwork(nn.Module):
    """
    Fully connected neural network for DQN.
    """


    def __init__(
        self,
        input_size,
        output_size
    ):
        """
        Parameters
        ----------
        input_size:
            Size of observation vector.

        output_size:
            Number of possible actions.
        """

        super().__init__()



        layers = []


        previous_size = input_size



        for hidden_size in HIDDEN_LAYERS:

            layers.append(
                nn.Linear(
                    previous_size,
                    hidden_size
                )
            )

            layers.append(
                nn.ReLU()
            )


            previous_size = hidden_size



        # Final layer:
        # one neuron per action

        layers.append(
            nn.Linear(
                previous_size,
                output_size
            )
        )


        self.network = nn.Sequential(
            *layers
        )



    def forward(self, state):
        """
        Forward pass.

        Parameters
        ----------
        state:
            Observation tensor.


        Returns
        -------
        Q-values for all actions.
        """

        return self.network(state)