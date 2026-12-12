"""A door's sentence is written on the device, not stored in the image.

Issue #149: a version 3 case's standalone binary was 871 KB, 697 KB of it the
door text, and the Agon has 512 KB of SRAM. The image now holds the parts of
the sentence (`libdoors`) and `DOORSAY` writes it at KNOCK. Everything here
holds that to the text the world has always stored, byte for byte.
"""

from __future__ import annotations

import copy
import os
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import buildif
import libdoors
from libhost import AgonHost
from libworld import Door, Room, World

#: The Agon has 512 KB of SRAM; the case has to leave the stack and the card
#: buffers room, which is what the issue's bound allows for.
SRAM_BUDGET = 480 * 1024
V3_DB = Path(os.environ.get("SILO_V3_DB", cases.DB_PATH.with_name("silo-v3.db")))
#: A walk and its knocks must end before the case's own deadline closes it.
TURNS_PER_GAME = 300


def said(out: str) -> str:
    return " ".join(out.split())


def apartment(floor: int, number: int, letter: str, zone: str, beside: str,
              silo: int = 18) -> str:
    return (f"Apartment {floor} {number} {letter} is a dwelling on Level {floor} "
            f"of Silo {silo}, ring {letter}, in {zone}. {beside}")


# --- the parts ---------------------------------------------------------------------


@pytest.mark.parametrize("names", [(), ("Ann B. Cole",), ("Ann B. Cole", "Dev K. Ray"),
                                   ("Ann B. Cole", "Dev K. Ray", "Eli M. Orr"),
                                   ("A", "B", "C", "D")])
def test_a_text_is_taken_apart_and_put_back_the_same(names):
    parts = libdoors.DoorParts(2, 1200, "A", 18, "Up Top", names)
    text = libdoors.render(parts)
    assert libdoors.split(text) == parts


def test_the_sentence_is_the_one_the_corpus_always_said():
    parts = libdoors.DoorParts(138, 1130, "C", 18, "Down Deep",
                               ("Jeffery A. Melton", "Jeffrey I. Johnson",
                                "Samantha F. Holden"))
    assert libdoors.render(parts) == (
        "Apartment 138 1130 C is a dwelling on Level 138 of Silo 18, ring C, in "
        "Down Deep. The names beside the door are Jeffery A. Melton, Jeffrey I. "
        "Johnson and Samantha F. Holden.")


@pytest.mark.parametrize("text", [
    "Door 600A.",
    "The name beside the door is Wong.",
    # A ring that is not the flat's letter, a level that is not its floor, a
    # number with a leading zero: none of them is what the record can hold.
    "Apartment 2 1200 A is a dwelling on Level 2 of Silo 18, ring B, in Up Top. "
    "Nobody has the key to this one.",
    "Apartment 2 1200 A is a dwelling on Level 3 of Silo 18, ring A, in Up Top. "
    "Nobody has the key to this one.",
    "Apartment 2 0600 A is a dwelling on Level 2 of Silo 18, ring A, in Up Top. "
    "Nobody has the key to this one.",
    "Apartment 2 70000 A is a dwelling on Level 2 of Silo 18, ring A, in Up Top. "
    "Nobody has the key to this one.",
    "Apartment 2 1200 A is a dwelling on Level 2 of Silo 18, ring A, in Up Top. "
    "Somebody else entirely lives here."])
def test_a_text_that_is_not_the_template_stays_whole(text):
    assert libdoors.split(text) is None


# --- the device ---------------------------------------------------------------------


def odd_corridor() -> World:
    """Every shape the sentence takes and the edges of the numbers in it."""
    beside = ("Nobody has the key to this one.",
              "The name beside the door is Ann B. Cole.",
              "The names beside the door are Ann B. Cole and Dev K. Ray.",
              "The names beside the door are Ann B. Cole, Dev K. Ray and Eli M. Orr.")
    doors = [Door(1, f"{n}{c}", apartment(f, n, c, zone, text, silo),
                  subject=None if text == beside[0] else "Ann B. Cole")
             for (f, n, c, zone, silo), text in zip(
                 [(2, 1200, "A", "Up Top", 18), (0, 5, "B", "The Mids", 7),
                  (255, 65535, "C", "Down Deep", 255), (99, 10000, "D", "Up Top", 100)],
                 beside, strict=True)]
    doors.append(Door(1, "9Z", "Not a template at all. Nobody answers."))
    doors.append(Door(1, "8Z", "Another one, whole.", subject="Wong"))
    return World(rooms=[Room("Landing", "The stair.", {"WEST": 1}),
                        Room("Ring", "Doors.", {"EAST": 0})], things=[], doors=doors)


def test_the_device_writes_every_shape_of_the_sentence_as_it_was_stored():
    world = odd_corridor()
    commands = ["west", *(f"knock {d.name.lower()}" for d in world.doors)]
    host = AgonHost(stdin=[*commands, "quit"], files={})
    out = said(host.run(buildif.build(world).build(), max_cycles=50_000_000))
    at = 0
    for door in world.doors:
        found = out.find(said(door.text), at)
        assert found >= 0, f"{door.name} did not say {door.text!r}"
        at = found + len(said(door.text))
    assert host.io_bytes == 0


# --- a whole case -------------------------------------------------------------------


def every_door_on_the_device(world: World) -> tuple[int, int]:
    """Knock on every door of `world`, a few rings to a game, and fail on the
    first that does not say what the world stored. Returns (doors, bytes of
    card read), the latter being nothing a knock may cost."""
    rings = sorted({d.room for d in world.doors})
    knocks = {ring: [d for d in world.doors if d.room == ring] for ring in rings}
    games: list[list[int]] = [[]]
    turns = 0
    for ring in rings:
        turns += len(knocks[ring]) + 3
        if games[-1] and turns > TURNS_PER_GAME:
            games.append([])
            turns = len(knocks[ring]) + 3
        games[-1].append(ring)

    checked = io = 0
    for game in games:
        # The game starts on its first ring; the others are reached by the
        # stair, whose shortest walk is found here rather than hard-coded.
        here = world.start = game[0]
        commands: list[str] = []
        for ring in game:
            commands += _walk(world, here, ring)
            here = ring
            commands += [f"knock {d.name.lower()}" for d in knocks[ring]]
        host = AgonHost(stdin=[*commands, "quit"], files={})
        out = said(host.run(buildif.build(world).build(), max_cycles=2_000_000_000))
        at = 0
        for ring in game:
            for door in knocks[ring]:
                text = said(door.text)
                found = out.find(text, at)
                assert found >= 0, f"{door.name} on ring {ring} did not say {door.text!r}"
                at = found + len(text)
                checked += 1
        io += host.io_bytes
    return checked, io


def _walk(world: World, start: int, goal: int) -> list[str]:
    seen: dict[int, list[str]] = {start: []}
    queue = [start]
    for room in queue:
        if room == goal:
            return seen[room]
        for direction, there in world.rooms[room].exits.items():
            if there < len(world.rooms) and there not in seen:
                seen[there] = [*seen[room], direction.lower()]
                queue.append(there)
    raise AssertionError(f"no way from room {start} to {goal}")


def _case(db_path: Path) -> World:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return cases.build_world(db, cases.generate(db, 7))
    finally:
        db.close()


def test_every_door_of_case_7_says_what_it_always_said_and_the_image_is_small():
    if not cases.DB_PATH.exists():
        pytest.skip(f"no database at {cases.DB_PATH}")
    world = _case(cases.DB_PATH)
    assert len(world.doors) == 2088
    assert len(buildif.build(world).build()) <= SRAM_BUDGET
    checked, io = every_door_on_the_device(copy.copy(world))
    assert (checked, io) == (2088, 0)


def test_every_door_of_a_version_3_case_says_what_it_always_said_in_480_kb():
    """Needs a `--demography 3` corpus, which is 229 MB and not in git:
    `SILO_V3_DB=path/to/it.db`, or `data/silo-v3.db`."""
    if not V3_DB.exists():
        pytest.skip(f"no version 3 database at {V3_DB}")
    world = _case(V3_DB)
    assert len(world.doors) == 4680
    size = len(buildif.build(world).build())
    assert size <= SRAM_BUDGET, f"{size:,} bytes against {SRAM_BUDGET:,}"
    checked, io = every_door_on_the_device(copy.copy(world))
    assert (checked, io) == (4680, 0)


def test_a_version_3_sized_world_fits_without_the_corpus():
    """4,680 doors of households of one to four, which is the shape version 3
    gives and a corpus is not needed to check the size of."""
    surnames = [f"Surname{i:03d}" for i in range(300)]
    doors = []
    for room in range(1, 66):
        for k in range(72):
            names = tuple(
                f"Given{(room * 7 + k * 3 + j) % 90:02d} X. "
                f"{surnames[(room * 72 + k + j * 11) % 300]}"
                for j in range(1 + (room + k) % 4))
            number, letter = 100 + 30 * (k // 3), "ABC"[k % 3]
            zone = ("Up Top", "The Mids", "Down Deep")[room % 3]
            text = libdoors.render(
                libdoors.DoorParts(room, number, letter, 18, zone, names))
            doors.append(Door(room, f"{number}{letter}", text, subject=names[0]))
    rooms = [Room("Landing", "The stair.", {}),
             *(Room(f"Ring {i}", "Doors.", {}) for i in range(1, 66))]
    world = World(rooms=rooms, things=[], doors=doors)
    size = len(buildif.build(world).build())
    assert size <= SRAM_BUDGET, f"{size:,} bytes against {SRAM_BUDGET:,}"
