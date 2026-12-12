"""A door's sentence, as the parts it is made of.

A silo door says "Apartment 2 1200 A is a dwelling on Level 2 of Silo 18,
ring A, in Up Top. The names beside the door are X and Y." Stored whole,
2,088 of those were 272 KB of the image and 4,680 were 697 KB, which does
not fit in the Agon's 512 KB (issue #149). Almost all of it is the same
sentence, so the image keeps the parts - a level, a flat number and letter,
a silo, a zone and the names - and the device writes the sentence at KNOCK.

`split` takes a stored text apart and `render` puts it back; a text that
does not survive the round trip is not a template door and stays whole.
`render` is also the reference the device is held to: `buildif._emit_doors`
writes the same pieces in the same order from the same constants.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["DoorParts", "render", "split"]

#: The sentence's fixed pieces, in the order they are written. The device
#: carries these strings; `render` is the one place that says how they join.
HEAD = "Apartment "
AT_LEVEL = " is a dwelling on Level "
OF_SILO = " of Silo "
RING = ", ring "
IN_ZONE = ", in "
STOP = ". "
NOBODY = "Nobody has the key to this one."
ONE = "The name beside the door is "
MANY = "The names beside the door are "
COMMA = ", "
AND = " and "
END = "."

_TEXT = re.compile(
    r"Apartment (\d+) (\d+) ([A-Z]) is a dwelling on Level (\d+) of Silo "
    r"(\d+), ring ([A-Z]), in (.+?)\. (.*)", re.DOTALL)


@dataclass(frozen=True)
class DoorParts:
    """What a templated door's text is made of. `floor` and `silo` are a
    byte each and `number` a word, because that is what the record holds."""

    floor: int
    number: int
    letter: str
    silo: int
    zone: str
    names: tuple[str, ...]


def render(parts: DoorParts) -> str:
    """The sentence the device writes for `parts`."""
    names = parts.names
    if not names:
        beside = NOBODY
    else:
        beside = ONE if len(names) == 1 else MANY
        for index, name in enumerate(names):
            left = len(names) - 1 - index
            beside += name + (END if left == 0 else AND if left == 1 else COMMA)
    return (f"{HEAD}{parts.floor} {parts.number} {parts.letter}{AT_LEVEL}"
            f"{parts.floor}{OF_SILO}{parts.silo}{RING}{parts.letter}"
            f"{IN_ZONE}{parts.zone}{STOP}{beside}")


def split(text: str) -> DoorParts | None:
    """The parts of `text`, or None when it is not a template door: some
    other sentence, a number the record cannot hold, or names that do not
    come back as the same text."""
    found = _TEXT.fullmatch(text)
    if not found:
        return None
    floor, number, letter, level, silo, ring, zone, beside = found.groups()
    if floor != level or letter != ring:
        return None
    if (str(int(number)) != number or str(int(floor)) != floor
            or str(int(silo)) != silo or int(floor) > 255 or int(silo) > 255
            or int(number) > 65535):
        return None
    names: tuple[str, ...] = ()
    if beside.startswith(ONE) and beside.endswith(END):
        names = (beside[len(ONE):-len(END)],)
    elif beside.startswith(MANY) and beside.endswith(END):
        front, joint, last = beside[len(MANY):-len(END)].rpartition(AND)
        if not joint:
            return None
        names = (*front.split(COMMA), last)
    parts = DoorParts(int(floor), int(number), letter, int(silo), zone, names)
    return parts if render(parts) == text else None
