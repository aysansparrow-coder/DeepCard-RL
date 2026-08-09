"""
compare_agents.py

===============================================================================
                        Agent Comparison Experiment
===============================================================================

Purpose
-------
Compare different agents on the same card game environment.

Agents evaluated:

1. RandomAgent
   - Random baseline.
   - Provides a lower performance bound.

2. HeuristicAgent
   - Rule-based baseline.
   - Provides a manually designed strategy baseline.

3. DQNAgent
   - Learned reinforcement learning agent.
   - Represents the proposed method.

The experiment follows the project requirements:

- Evaluate agents under identical conditions.
- Measure quantitative performance.
- Compare reward and game efficiency.
- Provide results for scientific analysis.

Metrics
-------

- Mean Reward
- Maximum Reward
- Minimum Reward
- Average Episode Length
- Win Rate


Pipeline
--------

Agent
 |
 ▼
Evaluator
 |
 ▼
Run Episodes
 |
 ▼
Collect Statistics
 |
 ▼
Compare Results


This file MUST NOT
------------------

- Implement game rules.
- Train agents.
- Modify environments.
- Compute rewards manually.
- Contain neural network code.


Dependencies
------------

- Evaluator
- numpy


Usage
-----

From project root:

python -m experiments.compare_agents


"""


import numpy as np

from evaluation.evaluator import Evaluator



# ============================================================
# Configuration
# ============================================================


EPISODES = 100


DATASET = "airplane"



# Change this path to your trained model checkpoint

DQN_MODEL_PATH = (
    "checkpoints/dqn_episode_500.pt"
)



# ============================================================
# Evaluation Function
# ============================================================


def evaluate_agent(
    agent_type,
    model_path=None
):
    """
    Evaluate one agent.

    Parameters
    ----------
    agent_type : str
        Agent name.

    model_path : str
        Trained DQN model path.

    Returns
    -------
    dict
        Evaluation statistics.
    """


    evaluator = Evaluator(
        agent_type=agent_type,
        model_path=model_path,
        episodes=EPISODES,
        dataset=DATASET
    )


    results = evaluator.evaluate()


    return results



# ============================================================
# Win Rate Calculation
# ============================================================


def calculate_win_rate(rewards):
    """
    Estimate win rate.

    Positive reward:
        Agent win

    Negative reward:
        Agent loss

    Zero reward:
        Draw
    """


    wins = sum(
        1 for r in rewards
        if r > 0
    )


    return wins / len(rewards)




# ============================================================
# Main Experiment
# ============================================================


def main():

    agents = {

        "RandomAgent": {
            "type": "random",
            "model": None
        },


        "HeuristicAgent": {
            "type": "heuristic",
            "model": None
        },


        "DQNAgent": {
            "type": "dqn",
            "model": DQN_MODEL_PATH
        }

    }



    results = {}



    print("\nAgent Comparison")
    print("=" * 50)



    for name, config in agents.items():


        print(
            f"\nEvaluating {name} ..."
        )


        evaluation = evaluate_agent(
            agent_type=config["type"],
            model_path=config["model"]
        )


        win_rate = calculate_win_rate(
            evaluation["rewards"]
        )



        results[name] = {

            "mean_reward":
                float(
                    evaluation["mean_reward"]
                ),

            "max_reward":
                float(
                    evaluation["max_reward"]
                ),

            "min_reward":
                float(
                    evaluation["min_reward"]
                ),

            "mean_length":
                float(
                    evaluation["mean_length"]
                ),

            "win_rate":
                float(
                    win_rate
                )

        }



        print(
            f"""
{name}

Mean Reward:
{results[name]["mean_reward"]:.2f}

Win Rate:
{results[name]["win_rate"]*100:.2f} %

Average Length:
{results[name]["mean_length"]:.2f}

"""
        )



    # ========================================================
    # Final Summary Table
    # ========================================================


    print("\nFinal Comparison")
    print("=" * 70)


    print(
        f"{'Agent':20}"
        f"{'Reward':15}"
        f"{'Win Rate':15}"
        f"{'Length':15}"
    )


    print("-" * 70)


    for name, result in results.items():

        print(
            f"{name:20}"
            f"{result['mean_reward']:15.2f}"
            f"{result['win_rate']*100:14.2f}%"
            f"{result['mean_length']:15.2f}"
        )



    return results





if __name__ == "__main__":

    main()