"""
replay_buffer.py

Stores agent experiences for DQN training.

The replay buffer is independent from:
- environment
- neural network
- optimization
"""


import random
from collections import deque


class ReplayBuffer:
    """
    Experience replay memory.
    """


    def __init__(self, capacity):

        self.buffer = deque(
            maxlen=capacity
        )



    def push(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):
        """
        Store one transition.
        """

        self.buffer.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )



    def sample(self, batch_size):
        """
        Randomly sample experiences.
        """

        return random.sample(
            self.buffer,
            batch_size
        )



    def __len__(self):

        return len(self.buffer)