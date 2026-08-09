"""
play.py

===============================================================================
                    DQN Self-Play Demonstration
===============================================================================

Runs one complete game between:

    Trained DQN Agent
            VS
    Heuristic Agent

Purpose:
- Demonstrate the trained reinforcement learning agent.
- Show the learned policy in a real game.
- No training is performed.

The model is loaded from a saved checkpoint.
Exploration is disabled (epsilon = 0), therefore the agent
acts greedily according to the learned Q-values.

===============================================================================
"""


import time

from core.environment import CardGameEnvironment

from agents.dqn_agent import DQNAgent

from agents.heuristic_agent import HeuristicAgent



def main():


    print("=" * 60)
    print("        DQN CARD GAME DEMONSTRATION")
    print("=" * 60)



    # =====================================================
    # Configuration
    # =====================================================

    dataset = "motorcycle"

    model_path = (
        "models/motorcycle_selfplay.pt"
    )



    # =====================================================
    # Initialize environment
    # =====================================================


    env = CardGameEnvironment(
        dataset=dataset
    )


    observation, info = env.reset()



    observation_size = len(observation)

    action_size = env.action_space_size



    print("\nEnvironment initialized")

    print(
        "Dataset:",
        dataset
    )

    print(
        "Observation size:",
        observation_size
    )

    print(
        "Action size:",
        action_size
    )



    # =====================================================
    # Create opponent
    # =====================================================


    opponent = HeuristicAgent(
        action_size
    )


    env.agent = opponent



    # =====================================================
    # Create DQN agent
    # =====================================================


    agent = DQNAgent(
        observation_size,
        action_size
    )


    agent.load(
        model_path
    )


    agent.epsilon = 0



    print(
        "\nTrained DQN model loaded successfully"
    )


    print(
        "Opponent: Heuristic Agent"
    )



    # =====================================================
    # Initial statistics
    # =====================================================


    initial_dqn_cards = (
        env.player1.card_count()
    )


    initial_opponent_cards = (
        env.player2.card_count()
    )



    total_reward = 0

    done = False



    print("\n")
    print("=" * 60)
    print("GAME START")
    print("=" * 60)



    # =====================================================
    # Game loop
    # =====================================================


    while not done:


        env.render()


        print()


        action = agent.select_action(
            observation,
            evaluate=True
        )


        print(
            "DQN selected feature:",
            action
        )


        observation, reward, done, _, info = env.step(
            action
        )


        total_reward += reward



        print(
            "Reward:",
            reward
        )


        print("-" * 40)



        time.sleep(1)



    # =====================================================
    # Final result
    # =====================================================


    print("\n")
    print("=" * 60)
    print("GAME FINISHED")
    print("=" * 60)



    print(
        "Rounds played:",
        env.round
    )


    print("\nInitial cards:")

    print(
        "DQN:",
        initial_dqn_cards
    )


    print(
        "Opponent:",
        initial_opponent_cards
    )



    print("\nFinal cards:")


    print(
        "DQN:",
        env.player1.card_count()
    )


    print(
        "Opponent:",
        env.player2.card_count()
    )



    print(
        "\nTotal reward:",
        total_reward
    )



    # -------------------------------------------------
    # Winner
    # -------------------------------------------------

    if env.player1.card_count() > env.player2.card_count():

        print(
            "\nWinner: DQN Agent"
        )


    elif env.player2.card_count() > env.player1.card_count():

        print(
            "\nWinner: Heuristic Agent"
        )


    else:

        print(
            "\nResult: Draw"
        )



    print("=" * 60)



if __name__ == "__main__":

    main()