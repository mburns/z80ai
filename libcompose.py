"""A lead the device writes, as the template and slots it is made of (issue #169).

Most of a card is a sentence the corpus already knows. A dwelling's lead is its
title and the section its floor lies in: "Apartment 2 1200 A is a dwelling on
Level 2 of Silo 18, ring A, in Up Top." Stored whole that is 78 bytes of
English an article, 4,680 times over in a version 3 silo; composed, it is one
marker byte and the device writes the sentence when the article is read.

A **template** is a run of literal text and slots. A **slot** is a field the
device can read off what is already there - today the article's title, and the
section table this module also writes to the card. The stored lead is the
template's id (`1`..`7`, bytes no real lead starts with) and nothing else; a
template that needs a value the title does not carry adds a slot kind and a
source for it, which is where person and event leads slot in later.

Three readers share this module and are held to each other:

- `render` is the reference: Python's reading of a marker.
- `buildwikibin._emit_compose` is the device, and emits `templates(spec)` as
  data, so the device cannot compose a sentence this does not.
- `marker` is the build's side of the contract: a lead is only replaced by a
  marker when `render` gives it back byte for byte. Anything else stays stored,
  so a template that is wrong for one article costs bytes and not accuracy.

The spec travels on the card, as a trailer after WIKI.DAT's last article that
the device never reads, so every reader of a card can compose without being
told how.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import BinaryIO

import libdoors

__all__ = ["DWELLING", "FIRST_MARKER", "LAST_MARKER", "Slot", "Spec", "check_same_spec",
           "expand", "marker", "read_trailer", "render", "templates", "trailer"]

#: Template ids. A stored lead is exactly one of these bytes, which is why a
#: real lead may not start with one: see `marker`.
DWELLING = 1
FIRST_MARKER = 1
LAST_MARKER = 7


class Slot(IntEnum):
    """A field of the sentence. Below 0x20, so the device tells a slot from a
    literal character with one compare, and never zero, which ends a template."""

    #: The whole title.
    TITLE = 1
    #: The title's first word.
    FIRST = 2
    #: The title's last word.
    LAST = 3
    #: The name of the section whose floors contain the title's first word.
    SECTION = 4


Part = str | Slot


@dataclass(frozen=True)
class Spec:
    """What a corpus's templates are filled from beyond the title."""

    silo: int
    #: (name, first floor, last floor), as `generate.SECTIONS`.
    sections: tuple[tuple[str, int, int], ...]


def templates(spec: Spec) -> dict[int, tuple[Part, ...]]:
    """Every template, by id. The door sentence's own pieces, so a dwelling's
    lead and a door's text cannot be worded two ways."""
    return {
        DWELLING: (libdoors.HEAD, Slot.TITLE, libdoors.AT_LEVEL, Slot.FIRST,
                   f"{libdoors.OF_SILO}{spec.silo}{libdoors.RING}", Slot.LAST,
                   libdoors.IN_ZONE, Slot.SECTION, "."),
    }


def _slot(spec: Spec, slot: Slot, title: str) -> str:
    words = title.split(" ")
    if slot is Slot.TITLE:
        return title
    if slot is Slot.FIRST:
        return words[0]
    if slot is Slot.LAST:
        return words[-1]
    floor = int(words[0])
    for name, low, high in spec.sections:
        if low <= floor <= high:
            return name
    raise ValueError(f"floor {floor} is in no section")


def render(spec: Spec, template: int, title: str) -> str:
    """The lead the device writes for `title`. Raises `ValueError` when the
    title does not hold what the template reads from it."""
    return "".join(part if isinstance(part, str) else _slot(spec, part, title)
                   for part in templates(spec)[template])


def _composed(spec: Spec, template: int, title: str) -> str | None:
    try:
        return render(spec, template, title)
    except ValueError:
        return None


def marker(spec: Spec, title: str, lead: str) -> str | None:
    """The one-byte lead standing for `lead`, or None when no template
    composes exactly that text."""
    for template in templates(spec):
        if _composed(spec, template, title) == lead:
            return chr(template)
    return None


def expand(spec: Spec | None, title: str, lead: str) -> str:
    """What a stored lead says: composed if it is a marker, else itself."""
    if spec is not None and len(lead) == 1 and FIRST_MARKER <= ord(lead) <= LAST_MARKER:
        return render(spec, ord(lead), title)
    return lead


def check_unambiguous(leads: list[str]) -> None:
    """Refuse a corpus whose real lead starts with a marker byte, which the
    device would take for a template and the reader would too."""
    for lead in leads:
        if lead and FIRST_MARKER <= ord(lead[0]) <= LAST_MARKER:
            raise ValueError(f"lead {lead[:20]!r} starts with the byte {ord(lead[0])}, "
                             "which stands for a template")


# --- the spec on the card ------------------------------------------------------

TRAILER_MAGIC = b"CMPS"
#: Bumped when the layout below changes. A reader that does not know the
#: version refuses the card rather than reading the lead of every article wrong.
TRAILER_VERSION = 1


def trailer(spec: Spec) -> bytes:
    """The spec as it follows the last article: magic, version, silo, sections,
    and the length of all that at the very end so a reader can find it from
    the back."""
    body = TRAILER_MAGIC + struct.pack("<BHB", TRAILER_VERSION, spec.silo, len(spec.sections))
    for name, low, high in spec.sections:
        raw = name.encode("utf-8")
        body += struct.pack("<HHB", low, high, len(raw)) + raw
    return body + struct.pack("<H", len(body))


def read_trailer(handle: BinaryIO) -> Spec | None:
    """The spec at the end of a WIKI.DAT, or None for a card without one.
    Raises `ValueError` for a trailer of another version."""
    end = handle.seek(0, 2)
    if end < 2:
        return None
    handle.seek(end - 2)
    size = struct.unpack("<H", handle.read(2))[0]
    if size < len(TRAILER_MAGIC) + 4 or size + 2 > end:
        return None
    handle.seek(end - 2 - size)
    body = handle.read(size)
    if not body.startswith(TRAILER_MAGIC):
        return None
    version = body[len(TRAILER_MAGIC)]
    if version != TRAILER_VERSION:
        raise ValueError(f"WIKI.DAT's compose trailer is version {version}, and this "
                         f"reader only knows version {TRAILER_VERSION}")
    silo, count = struct.unpack_from("<HB", body, len(TRAILER_MAGIC) + 1)
    at = len(TRAILER_MAGIC) + 4
    sections = []
    for _ in range(count):
        low, high, length = struct.unpack_from("<HHB", body, at)
        at += 5
        sections.append((body[at:at + length].decode("utf-8"), low, high))
        at += length
    return Spec(silo, tuple(sections))


def check_same_spec(binary: Spec | None, trailer_spec: Spec | None) -> None:
    """Refuse a card whose binary was built to compose differently from the
    WIKI.DAT it reads: a lead would be written from the wrong silo or sections,
    and nothing would fail. Both are named so the mismatch can be read off the
    message."""
    if binary != trailer_spec:
        raise ValueError(f"the binary was built with compose spec {binary!r}, but "
                         f"WIKI.DAT's trailer holds {trailer_spec!r}")
