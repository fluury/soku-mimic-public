"""
File that defines valid Card IDs
"""

CARD_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,  # System
            100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114,  # Skill
            200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,  # Spell
            255]  # None

# Creating mapping from original card IDs to (!) contiguous indices (!)
REMAPPED_CARD_IDS = {original_id: new_id for new_id, original_id in enumerate(CARD_IDS)}