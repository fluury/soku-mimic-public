"""
Tags class. Defines all the tags used to categorize sequences and frames.
"""

from enum import Enum

class Tags(Enum):
    # Horizontal Position Tags
    H_VERY_CLOSE_RANGE = 0
    H_CLOSE_RANGE = 1
    H_MID_RANGE = 2
    H_LONG_RANGE = 3
    H_VERY_LONG_RANGE = 4

    # Vertical Position Tags
    V_CLOSE_RANGE = 5
    V_MID_RANGE = 6
    V_LONG_RANGE = 7

    # "Meta Game State" Tags
    NEUTRAL_CLOSE = 8
    NEUTRAL_FAR = 60
    OKI_ATTACKER = 9
    OKI_DEFENDER = 10
    PRESSURE_ATTACKER_FAR = 11
    PRESSURE_ATTACKER_CLOSE = 22
    PRESSURE_DEFENDER = 12
    HIT_ATTACKER_FAR = 13
    HIT_ATTACKER_CLOSE = 21
    HIT_DEFENDER = 14

    # "Meta Position" Tags
    MIDSCREEN_PLAYER = 15
    MIDSCREEN_OPPONENT = 20
    CORNERED_PLAYER = 16
    CORNERED_OPPONENT = 17
    CLOSE_CORNER_PLAYER = 18
    CLOSE_CORNER_OPPONENT = 19

    # Leads to tags
    LEADS_TO_HIT_ATTACKER_FAR = 40
    LEADS_TO_HIT_ATTACKER_CLOSE = 41
    LEADS_TO_HIT_DEFENDER = 42
    LEADS_TO_PRESSURE_ATTACKER_CLOSE = 43
    LEADS_TO_PRESSURE_ATTACKER_FAR = 44
    LEADS_TO_PRESSURE_DEFENDER = 45

    # Padding/Fill Tag
    NONE = -1

    def __eq__(self, other):
        if isinstance(other, int):
            return self.value == other
        if isinstance(other, str):
            return self.name == other
        return super().__eq__(other)

VALUE_TO_NAME = {member.value: name for name, member in Tags.__members__.items()}

EXPERT_TAGS_LIST = [Tags.NEUTRAL_CLOSE.value, Tags.NEUTRAL_FAR.value, Tags.HIT_ATTACKER_CLOSE.value, Tags.PRESSURE_ATTACKER_CLOSE.value, Tags.OKI_ATTACKER.value, Tags.HIT_DEFENDER.value, Tags.PRESSURE_DEFENDER.value, Tags.OKI_DEFENDER.value]
DEFAULT_EXPERT = Tags.NEUTRAL_FAR.value