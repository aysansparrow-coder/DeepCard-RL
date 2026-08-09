from core.player import Player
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


player = Player(
    player_id=1,
    name="AI Player",
    deck=deck
)


print(player)

print("Top card:")
print(player.get_top_card())


print("Draw card:")
print(player.draw_card())


print("Cards left:")
print(player.card_count())


player.receive_cards(card1)

print("After receiving:")
print(player)