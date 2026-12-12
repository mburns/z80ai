"""
Presence by schedule: where anybody in the corpus is, from the clock.

    > ask 600A about notice
    Nobody answers. A note on the door says the shift ends at the bell.

Ten thousand people cannot each have a byte of overlay saying where they
are, and they do not need one. Where somebody is *now* is a function of who
they are and what time it is, and the three edges that answer it are
already on the card: `shift_is` says when they work, `works_in` where, and
`lives_at` where they go after. So presence is a query, not state - the
overlay does not grow with the population, and only authored `Person`s keep
a `PWHERE` byte.

## The day, after SimSilo

The model is SimSilo's `timeline.rs` (MIT, Michael Burns and SimSilo
contributors), cut down to what a door needs. There, a shift is eight hours,
people eat at the changeover and run errands placed by a hash of who they
are and the day, with no RNG draw and nothing stored; here the same, over the
corpus's three shifts rather than SimSilo's two:

    on shift        at work - `works_in`, on its level by `located_in`
    the hour after  in the Cafeteria, which is where a changeover eats
    08:00 to 20:00  out on an errand, one hour in eight, by `lot`
    otherwise       at home - `lives_at`

A household is out when every one of its members is. The device does this
per knock, at the same shape as `GW_COUNT`: one hop to the flat, a scan of
the reverse table's run for it, and a hop to each member's shift. This
module is the reference it is held to, written over the plain edge list the
way `libtestimony.testify` is.

`lot` is a byte hash rather than SimSilo's splitmix, because the eZ80 has
to compute it too and a 64-bit multiply is not something it does per
member: an XOR, a rotate by three and an add, five bytes in.
"""

from __future__ import annotations

from collections.abc import Mapping

import libworld

#: The shifts' titles on the card, in `C_SHIFT` order. The device resolves
#: them through the name index, so a card without them is a card where
#: nobody is ever on shift.
SHIFTS: tuple[str, ...] = ("First Shift", "Second Shift", "Third Shift")

#: Where a changeover eats.
CAFETERIA_TITLE = "Cafeteria"

#: Errands run in the waking day, and one hour in eight of it a person off
#: shift is out on one: `lot` below `ERRAND_ODDS` of 256.
ERRAND_FROM, ERRAND_TO = 8, 20
ERRAND_ODDS = 32

#: The hash's two constants. Nothing about them matters but that the device
#: and this agree.
LOT_SEED, LOT_ADD = 0x5A, 0x9D

#: Bit 7 of an hour's mask: errands are being run.
ERRANDS = 0x80

WORK, CAFETERIA, ERRAND, HOME = "work", "cafeteria", "errand", "home"

#: What a door says when everybody behind it is out. One sentence for every
#: reason, because a note on a door does not say where anybody went.
AWAY = "Nobody answers. A note on the door says the shift ends at the bell."


def going_off(hour: int) -> int | None:
    """The shift that came off at the top of `hour`, if one did."""
    for index, start in enumerate(libworld.SHIFT_STARTS):
        if (start + libworld.SHIFT_HOURS) % 24 == hour:
            return index
    return None


def away_mask(hour: int) -> int:
    """An hour as the device's table holds it: bit `n` set when shift `n` is
    away from home, and `ERRANDS` when errands are run."""
    mask = 1 << libworld.on_duty(hour)
    off = going_off(hour)
    if off is not None:
        mask |= 1 << off
    if ERRAND_FROM <= hour < ERRAND_TO:
        mask |= ERRANDS
    return mask


def lot(doc: int, day: int, hour: int) -> int:
    """A byte from who, which day and which hour - and nothing stored."""
    h = LOT_SEED
    for byte in (doc & 0xFF, doc >> 8 & 0xFF, doc >> 16 & 0xFF, day & 0xFF,
                 hour):
        h ^= byte
        h = (h << 3 | h >> 5) & 0xFF
        h = (h + LOT_ADD) & 0xFF
    return h


def scheduled(shift: int | None, hour: int) -> str | None:
    """Where the rota alone puts somebody at `hour`: `WORK`, `CAFETERIA`,
    or None when it does not say - which is home, or an errand."""
    if shift is None:
        return None
    if shift == libworld.on_duty(hour):
        return WORK
    if shift == going_off(hour):
        return CAFETERIA
    return None


def whereabouts(shift: int | None, turn: int, doc: int) -> str:
    """Where somebody on `shift` is after `turn` turns. `doc` is who they
    are on the card, which only the errand hash reads."""
    hour, day = libworld.hour_of(turn), libworld.day_of(turn)
    found = scheduled(shift, hour)
    if found is not None:
        return found
    if away_mask(hour) & ERRANDS and lot(doc, day, hour) < ERRAND_ODDS:
        return ERRAND
    return HOME


def place(kind: str, edges: Mapping[str, str],
          located_in: Mapping[str, str]) -> str | None:
    """Where `kind` puts somebody, from their own edges: at work, the level
    their `works_in` is `located_in`; eating, the Cafeteria's level; at
    home, their `lives_at`. An errand is somewhere on the stair, which is
    no title at all, and so is an edge the person does not have."""
    if kind == WORK:
        return located_in.get(edges.get("works_in", ""))
    if kind == CAFETERIA:
        return located_in.get(CAFETERIA_TITLE)
    if kind == HOME:
        return edges.get("lives_at")
    return None


def household_out(edges: list[tuple[int, int, int]], relations: list[str],
                  shift_docs: Mapping[int, int], who: int, turn: int) -> bool:
    """The reference: whether everybody behind `who`'s door is out.

    The household is everybody whose `lives_at` is `who`'s flat, or `who`
    alone without one. A card without `lives_at` and `shift_is` has nobody
    on any shift, so its doors are always answered - the device emits no
    presence check for it at all. `shift_docs` maps a shift's document to
    its `C_SHIFT` number.
    """
    if "lives_at" not in relations or "shift_is" not in relations:
        return False
    lives, shift_is = relations.index("lives_at"), relations.index("shift_is")
    flat = next((o for s, r, o in edges if s == who and r == lives), None)
    members = [who] if flat is None else \
        [s for s, r, o in edges if r == lives and o == flat]
    for member in members:
        shift_doc = next((o for s, r, o in edges
                          if s == member and r == shift_is), None)
        shift = None if shift_doc is None else shift_docs.get(shift_doc)
        if whereabouts(shift, turn, member) == HOME:
            return False
    return True
