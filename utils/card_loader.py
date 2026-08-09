"""
card_loader.py

Responsible for loading card datasets and converting
raw card data into Card objects.

This module does not contain game logic or ML logic.
"""


import json
import os

from core.card import Card



class CardLoader:
    """
    Loads card data and feature comparison rules.
    """



    def __init__(self, cards_path, rules_path):
        """
        Parameters
        ----------
        cards_path : str
            Path to card dataset JSON.

        rules_path : str
            Path to feature rules JSON.
        """

        self.cards_path = cards_path
        self.rules_path = rules_path



    def load(self):
        """
        Load dataset and create Card objects.

        Returns
        -------
        list[Card]
        """


        data = self._read_cards()

        rules = self._read_rules()


        directions = {
            feature: info["direction"]
            for feature, info in rules["features"].items()
        }


        cards = []


        for idx, card_data in enumerate(data["cards"]):

            card = Card(
                card_id=idx,
                name=card_data["name"],
                features=card_data["values"],
                directions=directions
            )

            cards.append(card)


        return cards



    def _read_cards(self):
        """
        Read card dataset file.
        """

        if not os.path.exists(self.cards_path):

            raise FileNotFoundError(
                f"Card dataset not found: {self.cards_path}"
            )


        with open(
            self.cards_path,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)



    def _read_rules(self):
        """
        Read feature direction rules.
        """

        if not os.path.exists(self.rules_path):

            raise FileNotFoundError(
                f"Rules file not found: {self.rules_path}"
            )


        with open(
            self.rules_path,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)



    def __repr__(self):

        return (
            f"CardLoader(cards='{self.cards_path}', "
            f"rules='{self.rules_path}')"
        )