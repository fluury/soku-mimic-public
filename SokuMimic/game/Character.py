"""
File that defined character IDs and an ID <-> String mapping for convenience.
"""

from enum import Enum

class Character(Enum):
    REIMU = 0
    MARISA = 1
    SAKUYA = 2
    ALICE = 3
    PATCHOULI = 4
    YOUMU = 5
    REMILIA = 6
    YUYUKO = 7
    YUKARI = 8
    SUIKA = 9
    REISEN = 10
    AYA = 11
    KOMACHI = 12
    IKU = 13
    TENSHI = 14
    SANAE = 15
    CIRNO = 16
    MEILING = 17
    UTSUHO = 18
    SUWAKO = 19

    RANDOM = 20
    NAMAZU = 21

# Inverse mapping from value to character.
value_to_character = {character.value: character.name for character in Character}

CHARACTERS_LIST = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]
CHARACTERS_STRINGS = ["REIMU", "MARISA", "SAKUYA", "ALICE", "PATCHOULI", "YOUMU", "REMILIA", "YUYUKO", "YUKARI", "SUIKA", "REISEN", "AYA", "KOMACHI", "IKU", "TENSHI", "SANAE", "CIRNO", "MEILING", "UTSUHO", "SUWAKO", "RANDOM"]