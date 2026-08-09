"""
evaluate_self_play.py

Evaluate trained Self-Play DQN agent.
"""

import numpy as np

from core.environment import CardGameEnvironment

from agents.dqn_agent import DQNAgent
from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent



MODEL_PATH = "models/selfplay_dqn_final.pt"


def create_selfplay_agent(dataset="motorcycle"):

    """
    Load trained self-play DQN agent.
    """

    env = CardGameEnvironment(
        dataset=dataset
    )

    observation, _ = env.reset()


    agent = DQNAgent(
        observation_size=len(observation),
        action_size=env.action_space_size
    )


    agent.load(
        MODEL_PATH
    )


    # disable exploration
    agent.epsilon = 0.0


    return agent



def evaluate(
    agent,
    opponent,
    dataset="motorcycle",
    episodes=100
):

    """
    Evaluate one agent against opponent.
    """


    rewards = []

    lengths = []

    wins = 0



    for _ in range(episodes):


        env = CardGameEnvironment(
            dataset=dataset,
            opponent=opponent
        )


        observation, _ = env.reset()


        total_reward = 0

        length = 0

        done = False



        while not done:


            action = agent.select_action(
                observation
            )


            (
                observation,
                reward,
                done,
                truncated,
                info
            ) = env.step(action)


            total_reward += reward

            length += 1



        rewards.append(
            total_reward
        )


        lengths.append(
            length
        )


        if total_reward > 0:

            wins += 1



    return {

        "mean_reward":
            np.mean(rewards),

        "max_reward":
            np.max(rewards),

        "min_reward":
            np.min(rewards),

        "win_rate":
            wins / episodes * 100,

        "average_length":
            np.mean(lengths)

    }



def main():


    dataset = "motorcycle"

    env = CardGameEnvironment(
        dataset=dataset
    )

    env.reset()

    action_size = env.action_space_size


    print(
        "===== Self Play DQN Evaluation ====="
    )



    agent = create_selfplay_agent(
        dataset
    )


    print(
        "\nSelfPlay DQN loaded."
    )



    opponents = {

        "RandomAgent":
            RandomAgent(
                action_space_size=action_size
            ),


        "HeuristicAgent":
            HeuristicAgent(
                action_space_size=action_size
            )

    }



    for name, opponent in opponents.items():


        print(
            "\nEvaluating against:",
            name
        )


        result = evaluate(
            agent,
            opponent,
            dataset=dataset,
            episodes=100
        )


        print(
            "\nResult:"
        )


        for key, value in result.items():

            print(
                f"{key}: {value}"
            )



if __name__ == "__main__":

    main()