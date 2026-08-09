"""
evaluate.py

===============================================================================
                         Final Evaluation Entry Point
===============================================================================

Runs final experiments for trained Self-Play DQN agents.

Experiments
------------

1. DQN vs Random Agent

2. DQN vs Heuristic Agent


Datasets
--------

- motorcycle
- airplane


Metrics
-------

- Win Rate
- Loss Rate
- Draw Rate
- Average Reward
- Average Game Length


Outputs
-------

results/evaluation_results.csv

results/*.png


===============================================================================
"""


import os


from evaluation.evaluator import Evaluator



# =====================================================
# RUN ONE DATASET EVALUATION
# =====================================================


def run_evaluation(
    dataset,
    model_path,
    episodes=10
):


    print("\n")
    print("=" * 60)
    print(
        f"EVALUATION STARTED: {dataset}"
    )
    print("=" * 60)



    evaluator = Evaluator(
        dataset=dataset,
        model_path=model_path
    )



    all_results = []



    # =================================================
    # RANDOM AGENT
    # =================================================


    print("\nTesting against Random Agent...")


    random_results = evaluator.evaluate(
        opponent_type="random",
        episodes=episodes
    )


    evaluator.save_results(
        random_results
    )


    evaluator.plot_results(
        random_results
    )


    all_results.append(
        random_results
    )


    print(random_results)



    # =================================================
    # HEURISTIC AGENT
    # =================================================


    print("\nTesting against Heuristic Agent...")


    heuristic_results = evaluator.evaluate(
        opponent_type="heuristic",
        episodes=episodes
    )


    evaluator.save_results(
        heuristic_results
    )


    evaluator.plot_results(
        heuristic_results
    )


    all_results.append(
        heuristic_results
    )


    print(heuristic_results)



    print("\n")
    print("=" * 60)

    print(
        f"EVALUATION FINISHED: {dataset}"
    )

    print("=" * 60)



    return all_results





# =====================================================
# MAIN
# =====================================================


def main():



    # ---------------------------------------------
    # Remove old results
    # ---------------------------------------------


    result_file = os.path.join(
        "results",
        "evaluation_results.csv"
    )


    if os.path.exists(result_file):

        os.remove(
            result_file
        )

        print(
            "Old evaluation results removed."
        )



    # ---------------------------------------------
    # Models
    # ---------------------------------------------


    experiments = [


        {
            "dataset":
                "motorcycle",

            "model":
                "models/motorcycle_selfplay.pt"
        },


        {
            "dataset":
                "airplane",

            "model":
                "models/airplane_selfplay.pt"
        }

    ]



    # ---------------------------------------------
    # TEST MODE
    #
    # بعد از اطمینان تغییر بده به 1000
    #
    # ---------------------------------------------


    episodes = 1000



    final_results = []



    for exp in experiments:


        results = run_evaluation(

            dataset=exp["dataset"],

            model_path=exp["model"],

            episodes=episodes

        )


        final_results.extend(
            results
        )



    # =================================================
    # FINAL SUMMARY
    # =================================================


    print("\n")
    print("=" * 60)
    print(
        "FINAL EVALUATION SUMMARY"
    )
    print("=" * 60)



    for result in final_results:

        print("\n")

        print(
            f'Dataset   : {result["Dataset"]}'
        )

        print(
            f'Opponent  : {result["Opponent"]}'
        )

        print(
            f'Win Rate  : {result["Win Rate"]:.2f}'
        )

        print(
            f'Loss Rate : {result["Loss Rate"]:.2f}'
        )

        print(
            f'Draw Rate : {result["Draw Rate"]:.2f}'
        )

        print(
            f'Avg Reward: {result["Average Reward"]:.2f}'
        )



    print("\n")
    print("=" * 60)

    print(
        "ALL EVALUATIONS COMPLETED"
    )

    print("=" * 60)





if __name__ == "__main__":

    main()