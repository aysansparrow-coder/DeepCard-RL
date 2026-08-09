"""
deck.py

Responsibilities
----------------
This module defines the Deck entity.

A Deck represents an ordered collection of cards owned by a player.
The order of the cards is an essential part of the game because only
the top card can be played in each round.

The Deck class is responsible only for managing the collection of cards.
It MUST NOT contain any game rules or reinforcement learning logic.

Main Responsibilities
---------------------
- Store cards in their current order.
- Return the top card without removing it.
- Draw the top card.
- Add one or more cards to the bottom of the deck.
- Keep track of the number of remaining cards.
- Check whether the deck is empty.
- Reset or initialize the deck when needed.

Typical Operations
------------------
peek()
    Return the top card without removing it.

draw()
    Remove and return the top card.

add_to_bottom(cards)
    Add one or multiple cards to the bottom of the deck.

size()
    Return the current number of cards.

is_empty()
    Return True if the deck has no remaining cards.

This module MUST NOT
--------------------
- Compare cards.
- Decide the winner of a round.
- Compute rewards.
- Build observations.
- Normalize feature values.
- Know anything about DQN or neural networks.
- Read card datasets.

Dependencies
------------
- Card

Used By
-------
- Player
- Environment

Notes
-----
The deck preserves the exact order of cards throughout the game.

When a player wins a round, the played cards are appended to the
bottom of the winner's deck while preserving the order defined
by the game rules.

The Deck class should remain completely independent of the learning
algorithm so that the same game implementation can be used with
DQN, PPO, Q-Learning, or any other reinforcement learning algorithm.
"""



class Deck:
    """
    Represents a player's deck of cards.

    The order of cards is preserved.
    The top card is always the first card in the collection.
    """

    def __init__(self, cards=None):
        """
        Initialize a deck.

        Parameters
        ----------
        cards : list[Card], optional
            Initial cards of the deck.
        """

        if cards is None:
            cards = []

        self.cards = list(cards)



    def peek(self):
        """
        Return the top card without removing it.

        Returns
        -------
        Card or None
        """

        if self.is_empty():
            return None

        return self.cards[0]



    def draw(self):
        """
        Remove and return the top card.

        Returns
        -------
        Card or None
        """

        if self.is_empty():
            return None

        return self.cards.pop(0)



    def add_to_bottom(self, cards):
        """
        Add one or multiple cards to the bottom of the deck.

        Parameters
        ----------
        cards : Card or list[Card]
        """

        if not isinstance(cards, list):
            cards = [cards]

        self.cards.extend(cards)



    def size(self):
        """
        Return number of remaining cards.
        """

        return len(self.cards)



    def is_empty(self):
        """
        Check whether deck has no cards.
        """

        return len(self.cards) == 0



    def reset(self, cards):
        """
        Replace current deck with a new card order.

        Parameters
        ----------
        cards : list[Card]
        """

        self.cards = list(cards)



    def get_cards(self):
        """
        Return current cards.

        Mainly useful for testing and debugging.
        """

        return self.cards



    def __repr__(self):
        return f"Deck(size={self.size()})"