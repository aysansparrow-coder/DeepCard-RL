import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.card import Card


# Create a sample card
card = Card(
    card_id=1,
    name="TEST-AIRPLANE",
    features={
        "Speed_kmh": 800,
        "Weight_kg": 79087,
        "Power_kn": 234
    },
    directions={
        "Speed_kmh": 1,
        "Weight_kg": -1,
        "Power_kn": 1
    }
)


# Test attributes
print("ID:", card.id)
print("Name:", card.name)

# Test feature access
print("Speed:", card.get_feature("Speed_kmh"))

# Test direction access
print("Speed direction:", card.get_direction("Speed_kmh"))

# Test all features
print("All features:", card.get_features())

# Test representation
print(card)