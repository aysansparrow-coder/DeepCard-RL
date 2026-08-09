"""
evaluator.py

Evaluation module for trained DQN agents.

Tests:
- DQN vs RandomAgent
- DQN vs HeuristicAgent

Metrics:
- Win rate
- Loss rate
- Draw rate
- Average reward
- Average game length
"""


import os
import csv

import numpy as np
import matplotlib.pyplot as plt
import torch


from core.environment import CardGameEnvironment

from agents.dqn_agent import DQNAgent
from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent





class Evaluator:


    def __init__(
        self,
        dataset,
        model_path
    ):


        self.dataset = dataset

        self.model_path = model_path


        # ---------------------------------
        # Create temporary environment
        # ---------------------------------

        env = CardGameEnvironment(
            dataset=self.dataset
        )


        observation, _ = env.reset()


        self.observation_size = len(
            observation
        )


        self.action_size = (
            env.action_space_size
        )


        del env



        # ---------------------------------
        # Load DQN
        # ---------------------------------


        self.dqn_agent = DQNAgent(
            self.observation_size,
            self.action_size
        )


        self.dqn_agent.load(
            self.model_path
        )


        self.dqn_agent.epsilon = 0



        self.result_dir = "results"


        os.makedirs(
            self.result_dir,
            exist_ok=True
        )



        print("="*60)

        print("Evaluator Initialized")

        print("="*60)

        print(
            f"Dataset : {self.dataset}"
        )

        print(
            f"Observation size : {self.observation_size}"
        )

        print(
            f"Action size : {self.action_size}"
        )

        print("="*60)





    # =====================================================
    # RUN ONE EPISODE
    # =====================================================


    def run_episode(
        self,
        agent,
        opponent
    ):


        env = CardGameEnvironment(
            dataset=self.dataset,
            opponent=opponent
        )


        observation, _ = env.reset()


        total_reward = 0

        length = 0



        while True:


            action = agent.select_action(
                observation,
                evaluate=True
            )


            observation, reward, done, _, info = env.step(
                action
            )


            total_reward += reward

            length += 1



            if done:

                break



        winner = info["winner"]



        if winner == 1:

            result = 1


        elif winner == -1:

            result = 2


        else:

            result = 0



        return (
            total_reward,
            result,
            length
        )





    # =====================================================
    # EVALUATE
    # =====================================================


    def evaluate(
        self,
        opponent_type="random",
        episodes=100
    ):


        wins = 0

        losses = 0

        draws = 0


        rewards = []

        lengths = []



        for _ in range(episodes):


            if opponent_type == "random":


                opponent = RandomAgent(
                    self.action_size
                )


            elif opponent_type == "heuristic":


                opponent = HeuristicAgent(
                    self.action_size
                )


            else:

                raise ValueError(
                    "Unknown opponent"
                )



            reward, winner, length = self.run_episode(
                self.dqn_agent,
                opponent
            )


            rewards.append(
                reward
            )

            lengths.append(
                length
            )


            if winner == 1:

                wins += 1


            elif winner == 2:

                losses += 1


            else:

                draws += 1




        results = {


            "Dataset":
                self.dataset,


            "Opponent":
                opponent_type,


            "Episodes":
                episodes,


            "Wins":
                wins,


            "Losses":
                losses,


            "Draws":
                draws,


            "Win Rate":
                wins / episodes,


            "Loss Rate":
                losses / episodes,


            "Draw Rate":
                draws / episodes,


            "Average Reward":
                np.mean(rewards),


            "Average Length":
                np.mean(lengths)

        }



        return results





    # =====================================================
    # SAVE RESULTS
    # =====================================================


    def save_results(
        self,
        results
    ):


        path = os.path.join(
            self.result_dir,
            "evaluation_results.csv"
        )


        exists = os.path.exists(
            path
        )


        with open(
            path,
            "a",
            newline="",
            encoding="utf-8"
        ) as f:


            writer = csv.DictWriter(
                f,
                fieldnames=results.keys()
            )


            if not exists:

                writer.writeheader()


            writer.writerow(
                results
            )


        print(
            f"Evaluation results saved: {path}"
        )





    # =====================================================
    # PLOT
    # =====================================================


    def plot_results(
        self,
        results
    ):


        labels = [
            "Win",
            "Loss",
            "Draw"
        ]


        values = [

            results["Win Rate"],

            results["Loss Rate"],

            results["Draw Rate"]

        ]



        plt.figure(
            figsize=(6,4)
        )


        plt.bar(
            labels,
            values
        )


        plt.ylim(
            0,
            1
        )


        plt.title(
            f'{results["Dataset"]} vs {results["Opponent"]}'
        )


        path = os.path.join(

            self.result_dir,

            f'{results["Dataset"]}_{results["Opponent"]}.png'

        )


        plt.savefig(
            path,
            dpi=200,
            bbox_inches="tight"
        )


        plt.close()


        print(
            f"Plot saved: {path}"
        )