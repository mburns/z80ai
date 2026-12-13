"""The name resolver against its reference, on worlds nobody wrote.

`tests/test_names_as_nouns.py` holds the device to `World.resolve` on a
dozen phrasings someone thought of. This draws the rest: random rings of
households whose titles collide on first names, surnames, initials with
and without the period, apostrophes, hyphens and a non-ASCII letter;
random `World.names` rows with doors and read-about flags; and random
ways of typing them - one word, first and last, every case, runs of
spaces, a stray `the`, a truncated surname. Each typed `knock` is
predicted from the reference and the device must say exactly that.

Seeded, so a failure is a seed and a command to replay. The quick run is
in the normal suite; the long one is `-m slow`. Review of #147.
"""

from __future__ import annotations

import random

import pytest

import buildif
import libtravel
import libworld
from libhost import AgonHost
from libworld import Door, Name, Room, Rule, Thing, World

RING_1, LANDING, RING_2 = range(3)
F_SET, F_UNSET = 2, 3
FIRST = ["Lisa", "Lis", "Ann", "Anne", "Kevin", "Mary-Jane", "Zoë", "Sean", "Dana"]
LAST = ["Morris", "Morrison", "Lee", "O'Brien", "Ortiz", "Ann", "Kevin", "Smith"]
ODD = ["zz", "q", "x.", "-", "zoe", "zoë", "o" + chr(0x2019) + "brien", "obrien"]


def title(r: random.Random) -> str:
    k = r.random()
    if k < .1:
        return f"{r.choice(FIRST)} {r.choice(LAST)}"
    if k < .15:
        return f"{r.choice(FIRST)} A. de {r.choice(LAST)}"
    return f"{r.choice(FIRST)} {r.choice('AVPKL')}{r.choice(['.', ''])} {r.choice(LAST)}"


def world(r: random.Random) -> World:
    doors = [Door(room, f"{i + 1}{'AB'[room // 2]}", f"Door {i + 1} on room {room} said.",
                  subject=title(r) if r.random() < .85 else None)
             for room, n in ((RING_1, 8), (RING_2, 4)) for i in range(n)]
    names: list[Name] = []
    seen: set[str] = set()
    for _ in range(r.randint(0, 9)):
        held = [d.subject for d in doors if d.subject]
        t = r.choice([*held, title(r)]) if r.random() < .4 else title(r)
        if t.upper() not in seen:
            seen.add(t.upper())
            names.append(Name(t, door=r.choice([None, *range(len(doors))]),
                              flags=r.choice([(), (F_SET,), (F_UNSET,), (F_UNSET, F_SET)])))
    w = World(rooms=[Room("Level 9, the ring", "Doors.", {"EAST": LANDING}),
                     Room("Level 9", "The stair.", {"WEST": RING_1, "DOWN": RING_2}),
                     Room("Level 10, the ring", "More.", {"UP": LANDING})],
              things=[Thing("token", "A token.", LANDING)], doors=doors, names=names,
              rules=[Rule(when=[(libworld.C_HAVE, 0)], then=[(libworld.A_SET, F_SET, 0)])],
              start=LANDING)
    w.check()
    return w


def typed(r: random.Random, w: World) -> str:
    pool = [d.subject for d in w.doors if d.subject] + [n.title for n in w.names]
    t = r.choice([*pool, title(r)]).split()
    shapes = [[t[0]], [t[-1]], [t[0], t[-1]], [x.rstrip(".") for x in t],
              [t[-1][:-1] or "q"], ["the", *t], [t[0], "a", t[-1]], [r.choice(ODD)], t]
    if r.random() < .3:
        shapes = [address(r, w)]
    elif r.random() < .1:
        shapes = [[*t, "'s", "door"], [" ".join(t) + "'s", "door"]]
    words = r.choice(shapes)
    words = [x.upper() if r.random() < .3 else x.lower() if r.random() < .5 else x
             for x in words]
    return "knock" + "".join(" " * r.randint(1, 3) + x for x in words) + " " * r.randint(0, 2)


def address(r: random.Random, w: World) -> list[str]:
    """A door of the world said the ways an address is said - a level that
    is sometimes wrong, or none - or the mark and level run together."""
    door = r.choice(w.doors)
    level = libworld.ring_level(w.rooms[door.room].name) or "0"
    if r.random() < .2:
        level = str(int(level) + 1)
    mark = door.name.lower()
    head, tail = mark[:-1], mark[-1]
    return r.choice([[level, mark], [level, head, tail], [mark, "on", "level", level],
                     ["level", level, mark], [head, tail], [mark, "on", "level"],
                     [level, head + tail.upper()], [level.zfill(3), mark]])


def answer(r: random.Random, w: World) -> str:
    """A line that may answer a tie: a first name, a surname, the two, a
    level, or something that fits nobody."""
    pool = [d.subject for d in w.doors if d.subject] + [n.title for n in w.names]
    t = r.choice([*pool, "zz qq"]).split()
    level = libworld.ring_level(w.rooms[r.choice(w.doors).room].name) or "0"
    return r.choice([t[0], t[-1], " ".join(t), f"{t[0]} {t[-1]}", level, f"the {t[0]}",
                     t[0][:-1] or "q"])


def expected(w: World, command: str, here: int, flags: tuple[int, ...]) -> str:
    """What the reference says the device says."""
    if all(x.upper() in libworld.NOISE_WORDS for x in command.split(" ")[1:] if x):
        return buildif.MESSAGES["MSGKNOCKWHAT"]
    typed_name = libworld.phrase_of(command, 0)
    count, found = w.resolve(typed_name, here, flags)
    if count == 0:
        if len(libworld.name_words(typed_name)) < 2:
            return buildif.MESSAGES["MSGNODOOR"]
        return f"You do not know anybody called '{typed_name}'."
    if count > 1:
        return libworld.tie_question(typed_name, [x.title for x in found], count)
    door = found[0].door
    if door is not None and w.doors[door].room == here:
        return w.doors[door].text
    return w.where_said(found[0])


def mismatches(seed: int, per_room: int) -> list[tuple[str, str, str]]:
    r = random.Random(seed)
    w = world(r)
    flags = [0] * w.flags
    commands: list[str] = []
    predicted: list[str | None] = []
    for move, here, read in ((None, LANDING, 0), ("take token", LANDING, 1),
                             ("west", RING_1, 1), ("east", LANDING, 1),
                             ("down", RING_2, 1)):
        asked: libtravel.Pending | None = None
        if move:
            commands.append(move)
            predicted.append(None)
        flags[F_SET] = read
        for _ in range(per_room):
            command = answer(r, w) if asked and r.random() < .6 else typed(r, w)
            # After a tie asked back, the next line is first tried as its
            # answer, and a line that is none is a knock or it is not typed.
            effective = command
            if asked:
                effective = libtravel.answer(w, asked, command, here,
                                             tuple(flags)) or command
                if effective == command and not command.startswith("knock"):
                    command = effective = typed(r, w)
            want = expected(w, effective, here, tuple(flags))
            asked = (libtravel.pend(effective, 0, False)
                     if want.startswith("Which ") else None)
            commands.append(command)
            predicted.append(want)
    # One byte a character, as the keyboard sends it: `zoë` is two.
    host = AgonHost(stdin=[c.encode().decode("latin-1") for c in commands] + ["quit"],
                    files={})
    out = host.run(buildif.build(w).build(), max_cycles=400_000_000)
    screens = out.split("\r\n> ")[1:]
    bad = []
    for command, want, screen in zip(commands, predicted, screens, strict=False):
        got = " ".join(screen.split("\r\n", 1)[1].split())
        if want is not None and " ".join(want.split()) not in got:
            bad.append((command, want, got))
    return bad


@pytest.mark.parametrize("seed", range(20))
def test_the_device_resolves_as_the_reference_does(seed):
    assert mismatches(seed, per_room=6) == []


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(20, 70))
def test_the_device_resolves_as_the_reference_does_at_length(seed):
    assert mismatches(seed, per_room=20) == []
