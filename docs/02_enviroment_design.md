# Environment Design

## 1. Purpose

The Environment is the central component of the project.

Its responsibility is to simulate the complete card game while providing a standard Reinforcement Learning interface.

The Environment represents the game itself. It knows every aspect of the game state and applies the official game rules, but it remains completely independent of the learning algorithm.

Its role is to receive an action from an agent, execute one game step, update the game state, compute the reward, build the next observation, and determine whether the episode has ended.

---

# 2. Design Objectives

The Environment should:

* Simulate the complete game.
* Follow the official game rules.
* Hide all unobservable information from the agent.
* Follow the Gymnasium API.
* Remain deterministic after initialization.
* Be reusable with different RL algorithms.
* Keep the implementation modular and maintainable.

---

# 3. Scope of Responsibility

The Environment is responsible for:

* Initializing new games.
* Managing both players.
* Managing game progression.
* Executing one complete round.
* Comparing card features.
* Determining the round winner.
* Transferring cards.
* Updating the internal game state.
* Computing rewards.
* Detecting episode termination.
* Returning observations.

The Environment is **not** responsible for:

* Neural networks.
* Experience Replay.
* Q-value computation.
* Backpropagation.
* Exploration policies.
* Feature normalization.
* Dataset loading.

---

# 4. Internal Components

The Environment interacts with the following modules:

Player

* Stores the player's deck.
* Provides deck operations.

Deck

* Manages card order.
* Draws and receives cards.

Card

* Represents one game card.

ObservationBuilder

* Converts the internal game state into an observation.

Normalizer

* Normalizes numerical feature values.

CardLoader

* Loads cards from the dataset.

---

# 5. Internal State

The Environment maintains the complete game state.

Main attributes:

* player
* opponent
* current_player
* current_cards
* round_number
* max_rounds
* winner
* terminated
* truncated

The Environment has access to all information in the game.

The agent receives only the observation produced by the ObservationBuilder.

---

# 6. Public Interface

The Environment exposes only the following public methods.

## reset()

Responsibilities:

* Initialize a new game.
* Load cards.
* Shuffle if required.
* Split cards between players.
* Reset internal variables.
* Return the initial observation.

---

## step(action)

Responsibilities:

* Receive the agent's action.
* Obtain the opponent's action.
* Reveal the current cards.
* Compare the selected feature.
* Determine the round winner.
* Transfer cards.
* Update the game state.
* Compute the reward.
* Build the next observation.
* Check whether the game has ended.
* Return Gymnasium outputs.

Returns:

* observation
* reward
* terminated
* truncated
* info

---

## render()

Optional visualization of the current game.

---

## get_observation()

Delegates observation construction to the ObservationBuilder.

---

# 7. Private Methods

The internal logic is divided into small specialized methods.

## _initialize_game()

Prepare a new episode.

---

## _get_top_cards()

Retrieve the current cards from both players.

---

## _get_opponent_action()

Request the opponent's selected feature.

---

## _compare_cards()

Determine the winner of the round.

---

## _transfer_cards()

Move played cards to the winner.

---

## _compute_reward()

Compute the reward according to the designed reward function.

---

## _update_state()

Update internal variables after each round.

---

## _check_game_over()

Determine whether the episode has ended.

---

# 8. Execution Flow

One call to step(action) performs the following sequence:

1. Receive the agent action.
2. Request the opponent action.
3. Retrieve both top cards.
4. Compare the selected feature.
5. Determine the winner.
6. Transfer cards.
7. Update the game state.
8. Compute the reward.
9. Build the next observation.
10. Check termination conditions.
11. Return (observation, reward, terminated, truncated, info).

---

# 9. Information Flow

The complete game state remains inside the Environment.

Only observable information is passed to the ObservationBuilder.

The ObservationBuilder generates the observation returned to the agent.

This design preserves the Partially Observable nature of the environment.

---

# 10. Design Principles

The Environment follows the following principles:

* Single Responsibility Principle
* Information Hiding
* Modularity
* Deterministic State Transition
* Gymnasium Compatibility
* Algorithm Independence

---

# 11. Interaction Diagram

Trainer
│
▼
Agent
│
▼
Environment.step(action)
│
├── Get opponent action
├── Compare cards
├── Transfer cards
├── Update state
├── Compute reward
├── Build observation
└── Check termination
│
▼
Return

* observation
* reward
* terminated
* truncated
* info

---

# 12. Future Extensibility

The Environment is intentionally independent of the reinforcement learning algorithm.

Therefore, it can later be used with:

* DQN
* Double DQN
* Dueling DQN
* PPO
* A2C
* SARSA
* Classical Q-Learning

without changing the game implementation.

---

# Final Architecture Decision

The Environment acts as the orchestrator of the game.

It coordinates the interaction between the game components while delegating specialized tasks to dedicated modules.

The Environment owns the complete game state but exposes only valid observations to the learning agent, preserving the Partially Observable Markov Decision Process (POMDP) formulation.
