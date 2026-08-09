"""
===============================================================================
                Deep Reinforcement Learning Card Game Project
                              Configuration File
===============================================================================

Author : Aysan Farajzadeh
Course : Deep Reinforcement Learning
Algorithm : Deep Q-Network (DQN)

Description
-----------
This file contains ALL configurable parameters of the project.

Important Design Principles
---------------------------
1. No game logic should be implemented here.
2. No card information should be hard-coded.
3. All tunable hyperparameters belong here.
4. Card information will be loaded dynamically from the dataset.
5. The environment and the agent should read their parameters only from this file.
"""

# =============================================================================
#                             GAME CONFIGURATION
# =============================================================================

# Maximum number of rounds in one episode.
MAX_ROUNDS = 500

# These values are unknown until the card dataset is loaded.
# They will be initialized automatically.

TOTAL_CARDS = None          # Number of cards in the dataset
NUM_FEATURES = None         # Number of attributes per card

# =============================================================================
#                         OBSERVATION CONFIGURATION
# =============================================================================

# Every feature will be normalized independently.
# Maximum values will be computed automatically from the dataset.

NORMALIZE_FEATURES = True

# Direction encoding
#
# +1 : Higher value is better
# -1 : Lower value is better

HIGHER_IS_BETTER = 1
LOWER_IS_BETTER = -1

# Environment information included in the observation

USE_CARD_COUNT = True
USE_ROUND_NUMBER = True
USE_CURRENT_PLAYER = True

# =============================================================================
#                          REWARD CONFIGURATION
# =============================================================================

# ----------------------------
# Immediate (Round) Reward
# ----------------------------

ROUND_WIN_REWARD = 1.0
ROUND_LOSS_REWARD = -1.0

# ----------------------------
# State Reward
# ----------------------------

# Weight of normalized card difference:
#
# R_state = (MyCards - OpponentCards) / TotalCards

STATE_REWARD_WEIGHT = 0.5

# ----------------------------
# Terminal Reward
# ----------------------------

# Weight of final game result

TERMINAL_REWARD_WEIGHT = 10.0

# ----------------------------
# Dynamic Loss Penalty
# ----------------------------

# Alpha coefficient in:
#
# R_loss = -1 - α × (1 - MyCards / TotalCards)

LOSS_PENALTY_ALPHA = 0.5

# =============================================================================
#                         DQN HYPERPARAMETERS
# =============================================================================

# Discount factor

GAMMA = 0.99

# Optimizer learning rate

LEARNING_RATE = 1e-3

# Number of transitions sampled from replay buffer

BATCH_SIZE = 64

# Maximum replay buffer capacity

BUFFER_SIZE = 100_000

# Minimum replay buffer size before learning starts

MIN_REPLAY_SIZE = 1_000

# Synchronize Target Network every N optimization steps

EPISODES = 500


# Target network update frequency
TARGET_UPDATE = 10

SAVE_FREQUENCY = 100

# =============================================================================
#                          EXPLORATION SETTINGS
# =============================================================================

# ε-Greedy exploration

EPSILON_START = 1.0

EPSILON_END = 0.05

EPSILON_DECAY = 0.995

# =============================================================================
#                        NEURAL NETWORK SETTINGS
# =============================================================================

# Hidden layer architecture

HIDDEN_LAYERS = [128, 128]

# Activation function

ACTIVATION = "ReLU"

# =============================================================================
#                           TRAINING SETTINGS
# =============================================================================

NUM_EPISODES = 5000

MAX_STEPS_PER_EPISODE = MAX_ROUNDS

SAVE_INTERVAL = 100

EVALUATION_INTERVAL = 200

# =============================================================================
#                          SELF-PLAY SETTINGS
# =============================================================================

ENABLE_SELF_PLAY = True

# Copy current model every N episodes
# and use it as the opponent.

SELF_PLAY_UPDATE_INTERVAL = 200

# =============================================================================
#                          EVALUATION SETTINGS
# =============================================================================

NUM_EVALUATION_GAMES = 100

# =============================================================================
#                        RANDOMNESS CONTROL
# =============================================================================

# Ensures reproducible experiments

RANDOM_SEED = 42

# =============================================================================
#                           DEVICE SETTINGS
# =============================================================================

# Automatically selects:
#
# CUDA -> if available
# CPU  -> otherwise

DEVICE = None

# =============================================================================
#                             LOGGING SETTINGS
# =============================================================================

VERBOSE = True

PRINT_TRAINING_PROGRESS = True

SAVE_BEST_MODEL = True

# =============================================================================
#                           DATASET SETTINGS
# =============================================================================

DEFAULT_DATASET = "airplane"

DATASETS = {
    "airplane": {
        "cards": "datasets/airplane_cards.json",
        "rules": "datasets/airplane_rules.json",
    },

    "motorcycle": {
        "cards": "datasets/motorcycle_cards.json",
        "rules": "datasets/motorcycle_rules.json",
    }
}

MODEL_SAVE_PATH = "models/dqn_model.pth"

LOG_DIRECTORY = "logs/"

RESULT_DIRECTORY = "results/"

# =============================================================================
#                                NOTES
# =============================================================================

"""
Reward Function
---------------

Immediate Reward

Win:
    +1

Loss:
    -1 - α × (1 - MyCards / TotalCards)

State Reward

(MyCards - OpponentCards) / TotalCards

Final Reward

+1  -> Win

-1  -> Loss

Combined Reward

R =
    α₁ × RoundReward
  + α₂ × StateReward
  + α₃ × TerminalReward


Observation

Observation =
    Card Representation
    +
    Environment Representation

Card Representation

For every feature:

(value, direction)

Environment Representation

- My card count
- Opponent card count
- Normalized round number
- Current player


DQN Output

Output Size = Number of Card Features

Each output neuron estimates:

Q(Observation, Action_i)

where Action_i corresponds to selecting one card feature.
"""