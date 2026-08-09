"""
dqn_agent.py

===============================================================================
                         Deep Q-Network Agent
===============================================================================

Defines the DQN-based reinforcement learning agent.

The agent is responsible for:
- Selecting actions using epsilon-greedy policy.
- Storing experiences in replay memory.
- Updating the policy network.
- Maintaining the target network.
- Saving and loading trained models.

The agent does NOT:
- Implement game rules.
- Compute rewards.
- Manage cards.
- Build observations.
- Normalize input features.

Architecture
------------

Observation
      |
      v
  DQN Agent
      |
 -----------------------
 |          |           |
 v          v           v
Policy    Target    Replay
Network   Network   Buffer


Dependencies
------------
- config.py
- models.q_network
- memory.replay_buffer
- torch
- numpy
- random
- copy

"""


import copy
import random

import numpy as np
import torch


from config import (
    BUFFER_SIZE,
    BATCH_SIZE,
    GAMMA,
    LEARNING_RATE,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY
)


from memory.replay_buffer import ReplayBuffer
from models.q_network import QNetwork



class DQNAgent:
    """
    Deep Q-Network reinforcement learning agent.
    """


    def __init__(
        self,
        observation_size,
        action_size
    ):
        """
        Initialize DQN agent.

        Parameters
        ----------
        observation_size : int
            Size of observation vector.

        action_size : int
            Number of available actions.
        """


        self.observation_size = observation_size

        self.action_size = action_size



        # =================================================
        # Networks
        # =================================================

        self.policy_network = QNetwork(
            observation_size,
            action_size
        )


        self.target_network = copy.deepcopy(
            self.policy_network
        )


        self.target_network.eval()



        # =================================================
        # Optimizer
        # =================================================

        self.optimizer = torch.optim.Adam(
            self.policy_network.parameters(),
            lr=LEARNING_RATE
        )


        self.loss_fn = torch.nn.MSELoss()



        # =================================================
        # Replay Buffer
        # =================================================

        self.memory = ReplayBuffer(
            BUFFER_SIZE
        )



        # =================================================
        # Hyperparameters
        # =================================================

        self.gamma = GAMMA

        self.batch_size = BATCH_SIZE


        self.epsilon = EPSILON_START

        self.epsilon_min = EPSILON_END

        self.epsilon_decay = EPSILON_DECAY



    # =====================================================
    # LEARNING
    # =====================================================

    def learn(self):
        """
        Perform one DQN optimization step.

        Returns
        -------
        float or None
            Training loss.
        """


        if len(self.memory) < self.batch_size:

            return None



        batch = self.memory.sample(
            self.batch_size
        )


        states, actions, rewards, next_states, dones = zip(
            *batch
        )



        states = torch.FloatTensor(
            np.array(states)
        )


        actions = torch.LongTensor(
            np.array(actions)
        ).unsqueeze(1)


        rewards = torch.FloatTensor(
            np.array(rewards)
        ).unsqueeze(1)


        next_states = torch.FloatTensor(
            np.array(next_states)
        )


        dones = torch.FloatTensor(
            np.array(dones)
        ).unsqueeze(1)



        # Current Q values

        current_q = self.policy_network(
            states
        ).gather(
            1,
            actions
        )



        # Target Q values

        with torch.no_grad():

            next_q = self.target_network(
                next_states
            ).max(
                1
            )[0].unsqueeze(1)



            target_q = (
                rewards
                +
                self.gamma * next_q * (1 - dones)
            )



        # Loss

        loss = self.loss_fn(
            current_q,
            target_q
        )


        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()



        return loss.item()



    # =====================================================
    # ACTION SELECTION
    # =====================================================

    def select_action(
        self,
        observation,
        evaluate=False
    ):
        """
        Select action.

        Parameters
        ----------
        observation :
            Environment observation.

        evaluate : bool
            If True, disable exploration.

        Returns
        -------
        int
            Selected action.
        """


        if not evaluate:


            if random.random() < self.epsilon:

                return random.randrange(
                    self.action_size
                )



        state = torch.FloatTensor(
            observation
        ).unsqueeze(0)



        with torch.no_grad():

            q_values = self.policy_network(
                state
            )



        return torch.argmax(
            q_values,
            dim=1
        ).item()



    # =====================================================
    # MEMORY
    # =====================================================

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):
        """
        Store transition in replay buffer.
        """


        self.memory.push(
            state,
            action,
            reward,
            next_state,
            done
        )



    # =====================================================
    # TARGET NETWORK UPDATE
    # =====================================================

    def update_target_network(self):
        """
        Synchronize target network.
        """


        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )



    # =====================================================
    # EPSILON DECAY
    # =====================================================

    def decay_epsilon(self):
        """
        Reduce exploration rate.
        """


        if self.epsilon > self.epsilon_min:


            self.epsilon *= self.epsilon_decay



            if self.epsilon < self.epsilon_min:

                self.epsilon = self.epsilon_min



    # =====================================================
    # SAVE MODEL
    # =====================================================

    def save(
        self,
        path
    ):
        """
        Save policy network weights.
        """


        torch.save(
            self.policy_network.state_dict(),
            path
        )



    # =====================================================
    # LOAD MODEL
    # =====================================================

    def load(
        self,
        path
    ):
        """
        Load trained model weights.
        """


        self.policy_network.load_state_dict(
            torch.load(
                path,
                map_location=torch.device("cpu")
            )
        )


        self.update_target_network()


        self.policy_network.eval()
        self.target_network.eval()