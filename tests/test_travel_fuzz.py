"""`GO TO` against its reference, on worlds nobody wrote.

`tests/test_travel.py` holds the device to `libtravel` on one stair and a
dozen journeys someone thought of. This draws the rest: stairs of random
depth, departments and rings on random landings, door marks repeated
across rings, case people with random shifts, workplaces and read-about
flags, a deadline at a random turn, and random ways of naming a place -
a level that exists or does not, `level` alone, a department whole or by
one word, a ring, a door mark, a person whole or by surname, a direction,
junk. Each command's reply is predicted from `libtravel` with the clock as
the device counts it, and the device must say exactly that: where the
journey ends or stops, whom it passed, the tie, or the refusal.

Seeded, so a failure is a seed and a command to replay. The quick run is
in the normal suite; the long one is `-m slow`.
"""

from __future__ import annotations

import random

import pytest

import buildif
import buildtravel
import libtravel
import libworld
from libhost import AgonHost
from libworld import Door, Name, Room, Rule, Thing, World

DEPARTMENTS = ["Judicial", "IT", "Cafeteria", "Sheriff's Office", "Hydroponics",
               "Supply"]
MARKS = ["1000A", "600A", "630B", "100C", "700B"]
FIRST = ["Lisa", "Dana", "Edward", "Kevin", "Ann"]
LAST = ["Morris", "Ortiz", "Butler", "Lee", "Smith"]
F_READ = 0
BELL = "The bell goes."


def world(r: random.Random) -> World:
    depth = r.randint(6, 30)
    rooms = [Room(f"Level {n}", f"Landing {n}.") for n in range(1, depth + 1)]
    for n in range(depth - 1):
        rooms[n].exits["DOWN"] = n + 1
        rooms[n + 1].exits["UP"] = n
    work: list[int] = []
    for name in r.sample(DEPARTMENTS, r.randint(1, 4)):
        landing = r.randrange(depth)
        if "EAST" in rooms[landing].exits:
            continue
        rooms[landing].exits["EAST"] = len(rooms)
        work.append(len(rooms))
        rooms.append(Room(name, f"{name}, described.", {"WEST": landing}))
    doors: list[Door] = []
    for landing in r.sample(range(depth), min(depth, r.randint(1, 3))):
        ring = len(rooms)
        rooms[landing].exits["WEST"] = ring
        rooms.append(Room(f"Level {landing + 1}, the ring", "Doors.",
                          {"EAST": landing}))
        for mark in r.sample(MARKS, r.randint(1, 3)):
            title = f"{r.choice(FIRST)} {r.choice('AVP')}. {r.choice(LAST)}"
            doors.append(Door(ring, mark, f"{title} lives at {mark}.",
                              subject=title if r.random() < .8 else None))
    names: list[Name] = []
    for _ in range(r.randint(0, 5)):
        title = r.choice([d.subject for d in doors if d.subject] +
                         [f"{r.choice(FIRST)} {r.choice(LAST)}"])
        if title.upper() in {n.title.upper() for n in names}:
            continue
        names.append(Name(title, door=r.choice([None, *range(len(doors))]),
                          flags=r.choice([(), (F_READ,)]),
                          shift=r.choice([None, 0, 1, 2, 0, 1, 2]),
                          work=r.choice([None, *work, *work])))
    w = World(rooms=rooms, things=[Thing("notice", "A notice.", 0)], doors=doors,
              names=names, messages=[BELL],
              rules=[Rule(when=[(libworld.C_HAVE, 0)],
                          then=[(libworld.A_SET, F_READ, 0)]),
                     Rule(when=[(libworld.C_TURN, r.randint(2, 90))],
                          then=[(libworld.A_PRINT, 0, 0)])])
    w.check()
    return w


def phrase(r: random.Random, w: World) -> str:
    depth = sum(1 for i in range(len(w.rooms)) if libtravel.stair_level(w, i))
    titles = [n.title for n in w.names] + [d.subject for d in w.doors if d.subject]
    rooms = [room.name.lower() for room in w.rooms]
    choices = [f"level {r.randint(1, depth)}", f"level {r.randint(1, depth)}",
               f"level {depth + 1}", "level", "ring", "the ring",
               r.choice(rooms), r.choice(rooms), r.choice(rooms),
               r.choice(DEPARTMENTS).split()[0].lower(), r.choice(MARKS).lower(),
               r.choice(["down", "up", "north", "d"]), "zz qq", "morris"]
    if titles:
        title = r.choice(titles).split()
        choices += [" ".join(title), title[-1], f"{title[0]} {title[-1]}"]
    return "go " + r.choice(["to ", "to the ", ""]) + r.choice(choices)


def predict(w: World, state: libworld._State, command: str,
            clock: int) -> tuple[str | None, libworld._State, int]:
    """(what the device says, the state after, the clock after)."""
    words = [x.upper() for x in command.split()[1:] if x.upper() not in
             libworld.NOISE_WORDS]
    if words and (words[0] in libworld.DIRECTIONS or words[0] in libworld.ALIASES):
        after = w.step(state, command)
        if after is None:
            return "You cannot go that way.", w.step(state, "look"), clock + 1
        return w.rooms[after.here].name, after, clock + 1
    typed = libworld.phrase_of(command, 0)
    place = libtravel.destination(w, typed, state.here, state.flags)
    look = w.step(state, "look")
    assert look is not None
    if place.fits == 0:
        return f"You do not know anywhere or anybody called '{typed}'.", look, clock + 1
    if place.fits > 1:
        return libworld.tie_question(
            typed, [p.title for p in place.found], place.fits,
            place=place.kind != libtravel.NAME), state, clock
    there = place.found[0].room
    if there is None:
        return f"Nobody can tell you where {place.found[0].title} lives.", look, clock + 1
    if there == state.here:
        return buildtravel.MESSAGES["GS_THERE"], look, clock + 1
    path = libtravel.route(w, state.here, there)
    if path is None:
        return buildtravel.MESSAGES["GS_NOWAY"], look, clock + 1
    trip = libtravel.journey(w, state, path, clock=clock)
    end = w.rooms[trip.state.here].name
    if trip.stopped:
        return f"{BELL} {end}", trip.state, clock + len(trip.path)
    line = f"{trip.encounter.line} " if trip.encounter else ""
    return f"{line}{end}", trip.state, clock + len(path)


def mismatches(seed: int, commands: int) -> list[tuple[str, str, str]]:
    r = random.Random(seed)
    w = world(r)
    state = w.start_state()
    clock = 1                             # the opening pass has ticked once
    typed: list[str] = []
    predicted: list[str | None] = []
    for _ in range(commands):
        roll = r.random()
        command = ("take notice" if roll < .05 else
                   "look" if roll < .25 else phrase(r, w))
        typed.append(command)
        if command in ("look", "take notice"):
            after = w.step(state, command)
            predicted.append(None)
            state, clock = (after if after is not None else w.step(state, "look")), clock + 1
            continue
        want, state, clock = predict(w, state, command, clock)
        predicted.append(want)
    host = AgonHost(stdin=[*typed, "quit"], files={})
    out = host.run(buildif.build(w).build(), max_cycles=400_000_000)
    screens = out.split("\r\n> ")[1:]
    bad = []
    for command, want, shown in zip(typed, predicted, screens, strict=False):
        got = " ".join(shown.split("\r\n", 1)[1].split())
        if want is not None and not got.startswith(" ".join(want.split())):
            bad.append((command, want, got))
    return bad


@pytest.mark.parametrize("seed", range(20))
def test_the_device_travels_as_the_reference_does(seed):
    assert mismatches(seed, commands=25) == []


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(20, 80))
def test_the_device_travels_as_the_reference_does_at_length(seed):
    assert mismatches(seed, commands=80) == []
