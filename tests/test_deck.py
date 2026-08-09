from core.deck import Deck
from core.card import Card


card1 = Card(
    1,
    "CARD-1",
    {"speed": 100},
    {"speed": 1}
)

card2 = Card(
    2,
    "CARD-2",
    {"speed": 200},
    {"speed": 1}
)


deck = Deck([card1, card2])


print(deck)

print("Size:", deck.size())


print("Peek:")
print(deck.peek())


print("Draw:")
print(deck.draw())


print("After draw:")
print(deck)


deck.add_to_bottom(card1)

print("After adding:")
print(deck.get_cards())