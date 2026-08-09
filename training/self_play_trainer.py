"""
self_play_trainer.py

===============================================================================
                         DQN Self-Play Training Coordinator
===============================================================================

Responsibilities
----------------
This module coordinates self-play training for the Deep Q-Network (DQN)
agent in the card game environment.

Main Responsibilities
---------------------
- Create the self-play environment.
- Initialize learning and opponent agents.
- Synchronize opponent periodically.
- Execute self-play training episodes.
- Store experiences.
- Train the policy network.
- Save checkpoints.
- Save the final model.
- Save training statistics.
- Plot training curves.

This module MUST NOT
--------------------
- Implement game rules.
- Build observations.
- Compute rewards manually.
- Implement the replay buffer.
- Implement the neural network.

Dependencies
------------
- core.environment
- agents.dqn_agent
- numpy
- matplotlib
- copy
- os
"""

import os
import csv
import copy

import numpy as np
import matplotlib.pyplot as plt

from core.environment import CardGameEnvironment
from agents.dqn_agent import DQNAgent


class SelfPlayTrainer:
    """
    Coordinates DQN Self-Play training.
    """

    def __init__(
        self,
        dataset="airplane",
        episodes=1000,
        opponent_update_frequency=50
    ):

        # =====================================================
        # Training configuration
        # =====================================================

        self.dataset = dataset

        self.episodes = episodes

        self.opponent_update_frequency = (
            opponent_update_frequency
        )

        # =====================================================
        # Temporary environment
        # =====================================================

        temp_env = CardGameEnvironment(
            dataset=self.dataset
        )

        observation, _ = temp_env.reset()

        self.observation_size = len(
            observation
        )

        self.action_size = (
            temp_env.action_space_size
        )

        del temp_env

        # =====================================================
        # Learning agent
        # =====================================================

        self.agent = DQNAgent(
            self.observation_size,
            self.action_size
        )

        # =====================================================
        # Opponent agent
        # =====================================================

        self.opponent = copy.deepcopy(
            self.agent
        )

        # Opponent always acts greedily

        self.opponent.epsilon = 0.0

        # =====================================================
        # Environment
        # =====================================================

        self.environment = CardGameEnvironment(
            dataset=self.dataset,
            opponent=self.opponent
        )

        # =====================================================
        # Statistics
        # =====================================================

        self.rewards = []

        self.lengths = []

        self.losses = []

        self.epsilon_history = []

        self.training_history = []

        # =====================================================
        # Directories
        # =====================================================

        self.model_dir = "models"

        self.result_dir = "results"

        self.checkpoint_dir = os.path.join(
            "checkpoints",
            "self_play",
            self.dataset
        )

        os.makedirs(
            self.model_dir,
            exist_ok=True
        )

        os.makedirs(
            self.result_dir,
            exist_ok=True
        )

        os.makedirs(
            self.checkpoint_dir,
            exist_ok=True
        )

        # =====================================================
        # Information
        # =====================================================

        print("=" * 60)
        print("DQN Self-Play Trainer")
        print("=" * 60)
        print(f"Dataset          : {self.dataset}")
        print(f"Episodes         : {self.episodes}")
        print(f"Observation Size : {self.observation_size}")
        print(f"Action Size      : {self.action_size}")
        print("=" * 60)

    # =====================================================
    # UPDATE OPPONENT
    # =====================================================

    def update_opponent(self):
        """
        Synchronize opponent with the current policy network.
        """

        self.opponent.policy_network.load_state_dict(
            self.agent.policy_network.state_dict()
        )

        self.opponent.update_target_network()

        # Opponent always acts greedily
        self.opponent.epsilon = 0.0


    # =====================================================
    # TRAIN ONE EPISODE
    # =====================================================

    def train_episode(self):
        """
        Execute one complete self-play episode.

        Returns
        -------
        tuple
            (
                total_reward,
                episode_length,
                average_loss
            )
        """

        observation, _ = self.environment.reset()

        done = False

        total_reward = 0.0

        episode_length = 0

        losses = []


        while not done:

            # -----------------------------------------
            # Select action
            # -----------------------------------------

            action = self.agent.select_action(
                observation
            )

            # -----------------------------------------
            # Environment step
            # -----------------------------------------

            (
                next_observation,
                reward,
                terminated,
                truncated,
                info
            ) = self.environment.step(
                action
            )

            done = terminated or truncated

            # -----------------------------------------
            # Store transition
            # -----------------------------------------

            self.agent.remember(
                observation,
                action,
                reward,
                next_observation,
                done
            )

            # -----------------------------------------
            # Learn
            # -----------------------------------------

            loss = self.agent.learn()

            if loss is not None:

                losses.append(loss)

            # -----------------------------------------
            # Next state
            # -----------------------------------------

            observation = next_observation

            total_reward += reward

            episode_length += 1

        # -----------------------------------------
        # Update target network
        # -----------------------------------------

        self.agent.update_target_network()

        # -----------------------------------------
        # Average loss
        # -----------------------------------------

        if len(losses) > 0:

            average_loss = float(
                np.mean(losses)
            )

        else:

            average_loss = 0.0

        return (
            total_reward,
            episode_length,
            average_loss
        )

    # =====================================================
    # UPDATE OPPONENT
    # =====================================================

    def update_opponent(self):
        """
        Synchronize opponent network with current agent.
        """

        self.opponent.policy_network.load_state_dict(
            self.agent.policy_network.state_dict()
        )

        self.opponent.update_target_network()

        self.opponent.epsilon = 0


    # =====================================================
    # TRAIN ONE EPISODE
    # =====================================================

    def train_episode(self):
        """
        Run one complete self-play episode.

        Returns
        -------
        tuple
            (reward, episode_length, average_loss)
        """

        observation, _ = self.environment.reset()

        done = False

        total_reward = 0

        episode_length = 0

        losses = []


        while not done:

            action = self.agent.select_action(
                observation
            )

            (
                next_observation,
                reward,
                terminated,
                truncated,
                info
            ) = self.environment.step(
                action
            )

            done = terminated or truncated

            self.agent.remember(
                observation,
                action,
                reward,
                next_observation,
                done
            )

            loss = self.agent.learn()

            if loss is not None:
                losses.append(loss)

            observation = next_observation

            total_reward += reward

            episode_length += 1


        self.agent.update_target_network()


        if len(losses) > 0:

            average_loss = float(
                np.mean(losses)
            )

        else:

            average_loss = 0.0


        return (
            total_reward,
            episode_length,
            average_loss
        )

    # =====================================================
    # TRAIN
    # =====================================================

    def train(self):
        """
        Run complete self-play training.
        """

        print("\n===== Self Play Training =====\n")

        for episode in range(
            1,
            self.episodes + 1
        ):

            reward, length, loss = (
                self.train_episode()
            )

            self.rewards.append(
                reward
            )

            self.lengths.append(
                length
            )

            self.losses.append(
                loss
            )


            # ----------------------------------------
            # Epsilon decay
            # ----------------------------------------

            self.agent.decay_epsilon()


            # ----------------------------------------
            # Update opponent periodically
            # ----------------------------------------

            if (
                episode %
                self.opponent_update_frequency
                == 0
            ):

                self.update_opponent()

                print(
                    f"Opponent synchronized "
                    f"(Episode {episode})"
                )


            # ----------------------------------------
            # Save checkpoint
            # ----------------------------------------

            if (
                episode % 100 == 0
            ):

                self.save_checkpoint(
                    episode
                )


            # ----------------------------------------
            # Print progress
            # ----------------------------------------

            if (
                episode % 10 == 0
            ):

                avg_reward = np.mean(
                    self.rewards[-10:]
                )

                avg_length = np.mean(
                    self.lengths[-10:]
                )

                avg_loss = np.mean(
                    self.losses[-10:]
                )

                print(

                    f"Episode {episode}/{self.episodes}"

                    f" | Reward: {avg_reward:.2f}"

                    f" | Length: {avg_length:.2f}"

                    f" | Loss: {avg_loss:.5f}"

                    f" | Epsilon: {self.agent.epsilon:.3f}"

                )


        print("\n===== Self Play Finished =====\n")


        self.save_final_model()


        return {

            "rewards":
                self.rewards,

            "lengths":
                self.lengths,

            "losses":
                self.losses

        }

    # =====================================================
    # SAVE CHECKPOINT
    # =====================================================

    def save_checkpoint(
        self,
        episode
    ):
        """
        Save intermediate checkpoint.
        """

        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f"self_play_episode_{episode}.pt"
        )

        self.agent.save(
            checkpoint_path
        )

        print(
            f"Checkpoint saved: {checkpoint_path}"
        )


    # =====================================================
    # SAVE FINAL MODEL
    # =====================================================

    def save_final_model(
        self
    ):
        """
        Save final trained self-play model.
        """

        os.makedirs(
            self.model_dir,
            exist_ok=True
        )

        model_path = os.path.join(
            self.model_dir,
            f"{self.dataset}_selfplay.pt"
        )

        self.agent.save(
            model_path
        )

        print("\n========================================")
        print(
            f"Self-play model saved to:\n{model_path}"
        )
        print("========================================\n")

        self.save_statistics()

        self.plot_training_curves()

    # =====================================================
    # SAVE TRAINING STATISTICS
    # =====================================================

    def save_statistics(self):
        """
        Save training statistics to CSV.
        """

        csv_path = os.path.join(
            self.result_dir,
            f"{self.dataset}_selfplay_training.csv"
        )

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Episode",
                "Reward",
                "Episode Length",
                "Average Loss"
            ])

            for i in range(
                len(self.rewards)
            ):

                writer.writerow([
                    i + 1,
                    self.rewards[i],
                    self.lengths[i],
                    self.losses[i]
                ])

        print(
            f"Training statistics saved: {csv_path}"
        )


    # =====================================================
    # PLOT TRAINING CURVES
    # =====================================================

    def plot_training_curves(self):
        """
        Save reward, episode length and loss curves.
        """

        # -------------------------------
        # Reward
        # -------------------------------

        plt.figure(figsize=(8,4))

        plt.plot(
            self.rewards
        )

        plt.title(
            f"{self.dataset.capitalize()} Self-Play Reward"
        )

        plt.xlabel("Episode")

        plt.ylabel("Reward")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.result_dir,
                f"{self.dataset}_selfplay_reward.png"
            )
        )

        plt.close()


        # -------------------------------
        # Episode Length
        # -------------------------------

        plt.figure(figsize=(8,4))

        plt.plot(
            self.lengths
        )

        plt.title(
            f"{self.dataset.capitalize()} Episode Length"
        )

        plt.xlabel("Episode")

        plt.ylabel("Length")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.result_dir,
                f"{self.dataset}_selfplay_length.png"
            )
        )

        plt.close()


        # -------------------------------
        # Loss
        # -------------------------------

        plt.figure(figsize=(8,4))

        plt.plot(
            self.losses
        )

        plt.title(
            f"{self.dataset.capitalize()} Training Loss"
        )

        plt.xlabel("Episode")

        plt.ylabel("Loss")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.result_dir,
                f"{self.dataset}_selfplay_loss.png"
            )
        )

        plt.close()

        print(
            "Training plots saved."
        )