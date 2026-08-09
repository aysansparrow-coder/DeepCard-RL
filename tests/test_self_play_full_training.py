"""
Test full self-play training pipeline.

Checks:
- Trainer initialization
- Agent and opponent creation
- Multiple training episodes
- Opponent synchronization
- Replay buffer growth
- Reward collection
"""


from training.self_play_trainer import SelfPlayTrainer



if __name__ == "__main__":


    print("===== Self Play Full Training Test =====")


    # ---------------------------------
    # Create trainer
    # ---------------------------------

    trainer = SelfPlayTrainer(
        dataset="motorcycle"
    )


    print("\nAgent:")
    print(trainer.agent)


    print("\nOpponent:")
    print(trainer.opponent)



    # ---------------------------------
    # Initial state
    # ---------------------------------

    initial_memory = len(
        trainer.agent.memory
    )


    initial_epsilon = (
        trainer.agent.epsilon
    )


    print("\nInitial Replay Buffer:")
    print(initial_memory)


    print("\nInitial Epsilon:")
    print(initial_epsilon)



    # ---------------------------------
    # Run training
    # ---------------------------------

    print("\nStarting self-play training...\n")


    history = trainer.train(
        episodes=100,
        opponent_update_frequency=20
    )



    # ---------------------------------
    # Results
    # ---------------------------------

    print("\n===== Training Finished =====")


    print(
        "Episodes:"
    )

    print(
        len(history["rewards"])
    )


    print(
        "\nFinal Replay Buffer:"
    )

    print(
        len(trainer.agent.memory)
    )


    print(
        "\nFinal Epsilon:"
    )

    print(
        trainer.agent.epsilon
    )


    print(
        "\nAverage Reward:"
    )

    print(
        sum(history["rewards"]) /
        len(history["rewards"])
    )



    # ---------------------------------
    # Basic checks
    # ---------------------------------

    assert len(history["rewards"]) == 100


    assert len(trainer.agent.memory) > initial_memory


    assert trainer.agent.epsilon < initial_epsilon



    print(
        "\nSelf-play full training test passed."
    )