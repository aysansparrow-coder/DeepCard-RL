"""
self_play.py

Entry point for DQN Self-Play Training

Runs self-play training separately
for motorcycle and airplane datasets.
"""


from training.self_play_trainer import SelfPlayTrainer



def run_self_play(dataset):

    print("\n")
    print("=" * 60)
    print(f"STARTING SELF-PLAY TRAINING: {dataset}")
    print("=" * 60)


    trainer = SelfPlayTrainer(
        dataset=dataset,
        episodes=1000,                 # TEST MODE
        opponent_update_frequency=50
    )


    results = trainer.train()


    print("\n")
    print("=" * 60)
    print(f"SELF-PLAY FINISHED: {dataset}")
    print("=" * 60)


    print(
        f"Total Episodes: {len(results['rewards'])}"
    )


    print(
        f"Final Reward: {results['rewards'][-1]}"
    )


    print(
        f"Average Reward: "
        f"{sum(results['rewards']) / len(results['rewards']):.2f}"
    )


    print("=" * 60)




def main():


    datasets = [
        "motorcycle",
        "airplane"
    ]


    for dataset in datasets:

        run_self_play(dataset)



if __name__ == "__main__":

    main()