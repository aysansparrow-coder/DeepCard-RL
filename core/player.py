"""
player.py

Responsibilities
----------------
This module defines the Player entity.

A Player represents one participant in the game.
Each player owns exactly one deck of cards and provides a clean
interface for interacting with that deck.

The Player class is responsible only for managing player-related data.
It MUST NOT contain game rules or reinforcement learning logic.

Main Responsibilities
---------------------
- Own a deck of cards.
- Store player identity.
- Provide access to the player's deck.
- Query the player's current status.
- Reset the player's state for a new game.

Typical Attributes
------------------
id
    Unique player identifier.

name
    Player name (optional).

deck
    The player's deck of cards.

Typical Operations
------------------
get_top_card()
    Return the top card without removing it.

draw_card()
    Remove and return the top card.

receive_cards(cards)
    Add one or more cards to the bottom of the player's deck.

card_count()
    Return the current number of cards.

has_cards()
    Return True if the player still has cards.

reset(deck)
    Assign a new deck for a new episode.

This module MUST NOT
--------------------
- Compare cards.
- Decide the winner of a round.
- Compute rewards.
- Build observations.
- Normalize feature values.
- Implement reinforcement learning algorithms.
- Read card datasets.

Dependencies
------------
- Deck

Used By
-------
- Environment

Notes
-----
The Player class acts as an abstraction over the Deck class.

Instead of allowing the Environment to manipulate the deck directly,
the Environment should interact with the Player object whenever
possible.

This separation improves encapsulation and keeps responsibilities
well organized.

The Player class should remain completely independent of the learning
algorithm so that the same game implementation can be used with
DQN, PPO, Q-Learning, or any other reinforcement learning algorithm.
"""



from core.deck import Deck



class Player:
    """
    Represents one game participant.
    """


    def __init__(self, player_id, deck=None, name=None):
        """
        Initialize a player.

        Parameters
        ----------
        player_id : int or str
            Unique identifier.

        deck : Deck, optional
            Player's card deck.

        name : str, optional
            Player name.
        """

        self.id = player_id
        self.name = name

        if deck is None:
            deck = Deck()

        self.deck = deck



    def get_top_card(self):
        """
        Return top card without removing it.

        Returns
        -------
        Card or None
        """

        return self.deck.peek()



    def draw_card(self):
        """
        Remove and return top card.

        Returns
        -------
        Card or None
        """

        return self.deck.draw()



    def receive_cards(self, cards):
        """
        Add received cards to bottom of deck.

        Parameters
        ----------
        cards : Card or list[Card]
        """

        self.deck.add_to_bottom(cards)



    def card_count(self):
        """
        Return number of remaining cards.
        """

        return self.deck.size()



    def has_cards(self):
        """
        Check whether player still owns cards.
        """

        return not self.deck.is_empty()



    def reset(self, deck):
        """
        Assign a new deck.

        Parameters
        ----------
        deck : Deck
        """

        self.deck = deck



    def get_deck(self):
        """
        Return player's deck.

        Mainly useful for debugging/testing.
        """

        return self.deck



    def __repr__(self):
        return (
            f"Player(id={self.id}, "
            f"name='{self.name}', "
            f"cards={self.card_count()})"
        )