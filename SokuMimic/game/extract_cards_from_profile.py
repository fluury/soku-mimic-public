"""
Utility function to extract cards from a profile by yoinking the correct bytes.
Used to set decks when starting the game.
"""

import re

from SokuMimic.config_manager import PROFILE_FOLDER_PATH
from SokuMimic.game.Character import CHARACTERS_LIST


def parse_decks(profile_file_path):
    with open(profile_file_path, 'rb') as f:
        data = f.read()

    # slice off everything before the first deck marker at 0x6A6A
    data = data[0x6A:]

    # regex: 0x14 followed by exactly 20 of (any_byte + 0x00)
    pattern = re.compile(b'\x14((?:.\x00){20})', flags=re.DOTALL) # need re.DotALL so Tengu Fan doesnt fuck up everything
    decks = []
    for m in pattern.finditer(data):
        chunk = m.group(1)
        # every even index in chunk is a card ID byte
        cards = [chunk[i] for i in range(0, len(chunk), 2)]
        decks.append(cards)

    # chunk decks into sublists of 4
    deck_chunks = [decks[i:i + 4] for i in range(0, len(decks), 4)]

    # pair up each character with its 4 decks
    char_decks = dict(zip(CHARACTERS_LIST, deck_chunks))

    return char_decks

if __name__ == '__main__':
    path = PROFILE_FOLDER_PATH / "profile1p.pf"
    decks = parse_decks(path)
