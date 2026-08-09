import json


with open("datasets/motor_cards.json", "r", encoding="utf-8") as f:
    data = json.load(f)


print(data.keys())

print("Number of cards:", len(data["cards"]))
for card in data["cards"]:
    print(card["name"])

print("\nFirst card:")
print(data["cards"][0])