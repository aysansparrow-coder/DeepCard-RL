"""
trainer.py

Training Coordinator for DQN Card Game Agent

Responsibilities:
- Coordinate Environment and Agent interaction
- Execute training episodes
- Collect training statistics
- Update target network
- Save checkpoints
- Export training history
"""

import os
import csv
import time
import numpy as np


from core.environment import CardGameEnvironment
from agents.dqn_agent import DQNAgent


from config import (
    EPISODES,
    TARGET_UPDATE,
    SAVE_FREQUENCY
)


class Trainer:
    """
    Coordinates DQN training pipeline.
    """


    def __init__(
        self,
        dataset="airplane"
    ):
        self.dataset = dataset


        # =============================
        # Environment
        # =============================

        self.environment = CardGameEnvironment(
            dataset=dataset
        )


        observation, _ = (
            self.environment.reset()
        )


        observation_size = len(observation)


        action_size = (
            self.environment.action_space_size
        )


        # =============================
        # Agent
        # =============================

        self.agent = DQNAgent(
            observation_size,
            action_size
        )


        # =============================
        # Training Parameters
        # =============================

        self.episodes = EPISODES

        self.target_update = TARGET_UPDATE

        self.save_frequency = SAVE_FREQUENCY



        # =============================
        # Statistics
        # =============================

        self.rewards_history = []

        self.episode_lengths = []

        self.loss_history = []

        self.epsilon_history = []

        self.win_history = []

        self.win_rate_history = []

        self.training_history = []



        # =============================
        # Directories
        # =============================

        self.checkpoint_dir = (
            "checkpoints"
        )

        self.result_dir = (
            "results"
        )


        os.makedirs(
            self.checkpoint_dir,
            exist_ok=True
        )


        os.makedirs(
            self.result_dir,
            exist_ok=True
        )



    # =====================================================
    # TRAIN ONE EPISODE
    # =====================================================

    def train_episode(self):


        observation, _ = (
            self.environment.reset()
        )


        done = False

        total_reward = 0

        length = 0

        win = False



        while not done:


            action = (
                self.agent.select_action(
                    observation
                )
            )



            (
                next_observation,
                reward,
                done,
                truncated,
                info
            ) = self.environment.step(
                action
            )



            self.agent.remember(
                observation,
                action,
                reward,
                next_observation,
                done
            )



            loss = (
                self.agent.learn()
            )


            if loss is not None:

                self.loss_history.append(
                    loss
                )



            observation = (
                next_observation
            )


            total_reward += reward

            length += 1



            if done:

                if reward > 0:

                    win = True



        return (
            total_reward,
            length,
            win
        )



    # =====================================================
    # SAVE CHECKPOINT
    # =====================================================

    def save_checkpoint(
        self,
        episode
    ):


        path = (
            f"{self.checkpoint_dir}/"
            f"dqn_episode_{episode}.pt"
        )


        self.agent.save(path)


        print(
            f"Checkpoint saved: {path}"
        )



    # =====================================================
    # SAVE FINAL MODEL
    # =====================================================

    def save_final_model(self):

        os.makedirs(
            "models",
            exist_ok=True
        )

        path = (
            f"models/{self.dataset}_dqn.pt"
        )

        self.agent.save(path)

        print(
            f"Final model saved: {path}"
        )



    # =====================================================
    # SAVE TRAINING HISTORY
    # =====================================================

    def save_training_history(
        self,
        path="results/dqn_training_history.csv"
    ):


        with open(
            path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:


            writer = csv.writer(file)



            writer.writerow(
                [
                    "episode",
                    "reward",
                    "length",
                    "epsilon",
                    "win_rate"
                ]
            )



            for row in self.training_history:


                writer.writerow(
                    [
                        row["episode"],
                        row["reward"],
                        row["length"],
                        row["epsilon"],
                        row["win_rate"]
                    ]
                )


        print(
            f"Training history saved: {path}"
        )



    # =====================================================
    # SAVE LOSS HISTORY
    # =====================================================

    def save_loss_history(
        self,
        path="results/loss_history.csv"
    ):


        with open(
            path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:


            writer = csv.writer(file)


            writer.writerow(
                [
                    "step",
                    "loss"
                ]
            )


            for i, loss in enumerate(
                self.loss_history
            ):


                writer.writerow(
                    [
                        i,
                        loss
                    ]
                )


        print(
            f"Loss history saved: {path}"
        )



    # =====================================================
    # SAVE TRAINING TIME
    # =====================================================

    def save_training_time(
        self,
        training_time
    ):


        with open(
            "results/training_time.txt",
            "w",
            encoding="utf-8"
        ) as file:


            file.write(
                str(training_time)
            )



    # =====================================================
    # TRAIN
    # =====================================================

    def train(self):


        start_time = time.time()


        print(
            "===== DQN Training ====="
        )



        for episode in range(
            1,
            self.episodes + 1
        ):



            reward, length, win = (
                self.train_episode()
            )



            self.rewards_history.append(
                reward
            )


            self.episode_lengths.append(
                length
            )


            self.win_history.append(
                1 if win else 0
            )



            # Moving average win rate

            window = 100


            win_rate = np.mean(
                self.win_history[-window:]
            )


            self.win_rate_history.append(
                win_rate
            )



            # epsilon decay

            self.agent.decay_epsilon()



            self.epsilon_history.append(
                self.agent.epsilon
            )



            self.training_history.append(
                {
                    "episode": episode,
                    "reward": reward,
                    "length": length,
                    "epsilon": self.agent.epsilon,
                    "win_rate": win_rate
                }
            )



            # Target update

            if episode % self.target_update == 0:


                self.agent.update_target_network()



            # Save checkpoint

            if episode % self.save_frequency == 0:


                self.save_checkpoint(
                    episode
                )



            # Print

            if episode % 10 == 0:


                avg_reward = np.mean(
                    self.rewards_history[-10:]
                )


                print(
                    f"Episode {episode}/{self.episodes} | "
                    f"Average Reward: {avg_reward:.2f} | "
                    f"Win Rate: {win_rate:.2f} | "
                    f"Epsilon: {self.agent.epsilon:.3f}"
                )



        # =============================
        # Finish
        # =============================


        end_time = time.time()


        training_time = (
            end_time - start_time
        )



        self.save_final_model()

        self.save_training_history()

        self.save_loss_history()

        self.save_training_time(
            training_time
        )



        print(
            f"\nTraining Time: {training_time:.2f} seconds"
        )


        print(
            "\n===== Training Finished ====="
        )



        return {


            "rewards":
                self.rewards_history,


            "lengths":
                self.episode_lengths,


            "wins":
                self.win_history,


            "win_rates":
                self.win_rate_history,


            "losses":
                self.loss_history,


            "epsilon":
                self.epsilon_history

        }