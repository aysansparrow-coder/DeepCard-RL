from utils.card_loader import CardLoader


loader = CardLoader(
    "datasets/motorcycle_cards.json",
    "datasets/motorcycle_rules.json"
)


cards = loader.load()


print("Number of cards:", len(cards))

print("\nFirst card:")
print(cards[0])

print("\nFeatures:")
print(cards[0].get_features())

print("\nDirections:")
print(cards[0].get_directions())