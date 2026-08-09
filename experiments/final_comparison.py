"""
final_comparison.py

Compare all implemented agents.
"""

from evaluation.evaluator import Evaluator


def evaluate(name, agent_type, model_path=None):

    evaluator = Evaluator(
        dataset="motorcycle",
        agent_type=agent_type,
        model_path=model_path,
        episodes=100
    )

    result = evaluator.evaluate()

    return {
        "Agent": name,
        "Reward": round(result["mean_reward"], 2),
        "WinRate": round(result["win_rate"], 2),
        "Length": round(result["mean_length"], 2)
    }


def main():

    print("\n===== FINAL AGENT COMPARISON =====\n")

    results = []

    results.append(
        evaluate(
            "Random",
            "random"
        )
    )

    results.append(
        evaluate(
            "Heuristic",
            "heuristic"
        )
    )

    results.append(
        evaluate(
            "DQN",
            "dqn",
            "models/dqn_final.pt"
        )
    )

    results.append(
        evaluate(
            "SelfPlay DQN",
            "dqn",
            "models/selfplay_dqn_final.pt"
        )
    )

    print(
        "{:<18} {:>12} {:>12} {:>12}".format(
            "Agent",
            "Reward",
            "Win Rate",
            "Length"
        )
    )

    print("-" * 58)

    for r in results:

        print(
            "{:<18} {:>12} {:>11}% {:>12}".format(
                r["Agent"],
                r["Reward"],
                r["WinRate"],
                r["Length"]
            )
        )


if __name__ == "__main__":
    main()