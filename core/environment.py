"""
environment.py

Responsibilities
----------------
This module defines the Environment.

The Environment is the core component of the project.

It simulates the complete card game, applies the game rules,
manages game progression, computes rewards, and provides observations
to the reinforcement learning agent.

The Environment acts as the interface between the game world and
the learning algorithm.

Main Responsibilities
---------------------
- Initialize a new game.
- Distribute cards between players.
- Execute game actions.
- Compare selected card features.
- Determine the winner of each round.
- Transfer cards according to the game rules.
- Update the game state.
- Compute rewards.
- Detect episode termination.
- Build and return observations.
- Maintain game statistics.
- Select the requested dataset.
- Load cards and comparison rules through the CardLoader.
- Shuffle and distribute cards between players.

Typical Operations
------------------
reset()
    Start a new episode.

step(action)
    Execute one game step.

render()
    Display the current game state.

This module MUST NOT
--------------------
- Implement neural networks.
- Train the agent.
- Store replay experiences.
- Normalize feature values.
- Implement exploration strategies.

Dependencies
------------
- CardLoader
- Player
- Deck
- config.py

Used By
-------
- Trainer
- Evaluator
- DQNAgent
- RandomAgent
- HeuristicAgent

Notes
-----
The Environment is the only module that implements the rules of the
card game.

It remains completely independent from the reinforcement learning
algorithm.
"""

from random import shuffle

from config import (
    MAX_ROUNDS,
    ROUND_WIN_REWARD,
    ROUND_LOSS_REWARD,
    TERMINAL_REWARD_WEIGHT
)

from utils.card_loader import CardLoader
from core.deck import Deck
from core.player import Player
from utils.normalizer import Normalizer
from utils.observation_builder import ObservationBuilder
from core.action_space import ActionSpace

class CardGameEnvironment:
    """
    Main environment for the card game.

    Responsible for:
    - loading selected dataset
    - managing players and decks
    - applying game rules
    - controlling game progression

    Independent from reinforcement learning algorithms.
    """


    def __init__(
        self,
        dataset="airplane",
        opponent=None
    ):
        """
        Initialize environment.

        Parameters
        ----------
        dataset : str
            Selected card dataset.
            Options:
                "airplane"
                "motorcycle"

        opponent :
            Optional opponent agent.
        """


        # -----------------------------
        # Basic configuration
        # -----------------------------

        self.dataset_name = dataset

        self.agent = opponent

        self.max_rounds = MAX_ROUNDS



        # -----------------------------
        # Dataset selection
        # -----------------------------

        if dataset == "airplane":

            cards_path = "datasets/airplane_cards.json"
            rules_path = "datasets/airplane_rules.json"



        elif dataset == "motorcycle":

            cards_path = "datasets/motorcycle_cards.json"
            rules_path = "datasets/motorcycle_rules.json"



        else:

            raise ValueError(
                f"Unknown dataset: {dataset}"
            )
        
        # -----------------------------
        # Card loader
        # -----------------------------

        self.loader = CardLoader(
            cards_path,
            rules_path
        )


        # -----------------------------
        # Normalization
        # -----------------------------

        self.normalizer = None

        self.observation_builder = None


        # -----------------------------
        # Game objects
        # -----------------------------

        self.cards = []

        self.player1 = None

        self.player2 = None

        self.current_player = None

        self.current_action_player = None


        # -----------------------------
        # Game state
        # -----------------------------

        self.round = 0

        self.total_cards = 0

        self.feature_names = []

        self.action_space = None

        self.num_actions = 0

        self.terminated = False
        

    @property
    def action_space_size(self):
        """
        Number of possible actions.

        Each action corresponds to selecting one feature.
        """

        return len(self.feature_names)

    # =====================================================
    # RESET
    # =====================================================

    def reset(self):

        self.cards = self.loader.load()

        shuffle(self.cards)


        self.total_cards = len(self.cards)


        self.feature_names = list(
            self.cards[0].features.keys()
        )
        self.action_space = ActionSpace(
            self.feature_names
        )
        self.num_actions = len(
            self.feature_names
        )
       

    # -----------------------------
    # Observation preparation
    # -----------------------------

        self.normalizer = Normalizer()

        self.normalizer.fit(self.cards)

        self.observation_builder = ObservationBuilder(
            self.max_rounds,
            self.normalizer
    )



    # -----------------------------
    # Create decks
    # -----------------------------

        half = self.total_cards // 2


        deck1 = Deck(
            self.cards[:half]
        )

        deck2 = Deck(
            self.cards[half:]
        )


        self.player1 = Player(
            player_id=1,
            name="Agent",
            deck=deck1
        )


        self.player2 = Player(
            player_id=2,
            name="Opponent",
            deck=deck2
        )


    # -----------------------------
    # Reset state
    # -----------------------------

        self.current_player = self.player1

        self.current_action_player = self.player1

        self.current_player_id = 1 

        self.round = 0

        self.terminated = False


        observation = self.observation_builder.build(
            self.player1,
            self.player2,
            self.round
        )

        info = {
            "dataset": self.dataset_name
        }


        return observation, info


    # =====================================================
    # FEATURE COMPARISON
    # =====================================================

    def _compare_feature(
        self,
        card1,
        card2,
        feature_name
    ):
        """
        Compare one feature of two cards.

        Returns:
            1  -> card1 wins
            -1 -> card2 wins
             0 -> draw
        """


        value1 = card1.features[feature_name]

        value2 = card2.features[feature_name]


        direction = card1.directions[feature_name]


        if value1 == value2:
            return 0


        if direction == 1:

            if value1 > value2:
                return 1
            else:
                return -1


        elif direction == -1:

            if value1 < value2:
                return 1
            else:
                return -1



    # =====================================================
    # PLAY ROUND
    # =====================================================

    def _play_round(self, action):

        if self.current_action_player == self.player1:

            player = self.player1
            opponent = self.player2

        else:

            player = self.player2
            opponent = self.player1


        player_card = player.get_top_card()

        opponent_card = opponent.get_top_card()


        feature = self.feature_names[action]


        result = self._compare_feature(
            player_card,
            opponent_card,
            feature
        )




        played_cards = [
            player.draw_card(),
            opponent.draw_card()
        ]


        if result == 1:

            player.receive_cards(
                played_cards
            )

            winner = player


        elif result == -1:

            opponent.receive_cards(
                played_cards
            )

            winner = opponent



        else:
            # draw case

            player.receive_cards(
                played_cards
            )

            winner = player



        self.current_player = winner
        self.current_action_player = winner


        return result



    # =====================================================
    # REWARD
    # =====================================================

    def compute_reward(
        self,
        result
    ):


        if result == 1:

            return ROUND_WIN_REWARD


        elif result == -1:

            return ROUND_LOSS_REWARD


        else:

            return 0



    # =====================================================
    # STEP
    # =====================================================

    def step(
        self,
        action
    ):


        if self.terminated:

            raise Exception(
                "Episode finished. Call reset()."
            )

        if self.current_action_player == self.player2:

            if self.agent is not None:

                observation = self.observation_builder.build(
                    self.player2,
                    self.player1,
                    self.round
                )

                action = self.agent.select_action(
                    observation
                )


        result = self._play_round(action)


        reward = self.compute_reward(result)


        self.round += 1



        terminated = self.is_terminal()



        if terminated:

            if self.player1.has_cards():

                reward += TERMINAL_REWARD_WEIGHT

            else:

                reward -= TERMINAL_REWARD_WEIGHT



        if self.is_terminal():

            observation = self.observation_builder.build(
                self.player1,
                self.player2,
                self.round
            )

        else:

            observation = self.observation_builder.build(
                self.player1,
                self.player2,
                self.round
            )


        info = {
            "round": self.round,
            "winner": result
        }


        self.terminated = terminated



        return (
            observation,
            reward,
            terminated,
            False,
            info
        )



    # =====================================================
    # OBSERVATION 
    # =====================================================

    def get_observation(self):

        


        if self.player1 is None:

            return None


        return {

            "card_count": self.player1.card_count(),

            "opponent_card_count":
                self.player2.card_count(),

            "round":
                self.round
        }



    # =====================================================
    # TERMINATION
    # =====================================================
    def is_terminal(self):
        """
        Check whether the episode has finished.

        Episode ends when:
        - One player has no cards.
        - Maximum round limit is reached.
        """

        if not self.player1.has_cards():

            return True


        if not self.player2.has_cards():

            return True


        if self.round >= self.max_rounds:

            return True


        return False
  


    # =====================================================
    # RENDER
    # =====================================================

    def render(self):

        print(
            f"Round: {self.round}"
        )

        print(
            f"Agent cards: {self.player1.card_count()}"
        )

        print(
            f"Opponent cards: {self.player2.card_count()}"
        )