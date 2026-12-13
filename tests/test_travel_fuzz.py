"""`GO TO` against its reference, on worlds nobody wrote.

`tests/test_travel.py` holds the device to `libtravel` on one stair and a
dozen journeys someone thought of. This draws the rest: stairs of random
depth, departments and rings on random landings, door marks repeated
across rings, case people with random shifts, workplaces and read-about
flags, sightings on or off, and rules that make a journey stop - a
deadline, a flag set on entering a landing, a print on one landing only
during one shift, and a trap that sends the player back to the top once
that flag is set. Places are named every way: a level that exists or does
not, `level` alone, a department whole or by one word, a ring, a door mark,
a place by its work (a role, which a flag may move), a person whole or by
surname, a direction with and without `TO`, junk.

Each command's whole reply is predicted from the model - `libtravel` for a
journey, `World._settle` for every rule pass and what it printed, in order
- with the clock as the device counts it, and the device must print exactly
that. The slow half also explores small worlds round the whole day
(`explore(cycle=True)`) and checks that every journey from a sample of the
states it found lands in one it found.

Seeded, so a failure is a seed and a command to replay. The quick run is
in the normal suite; the long one is `-m slow`. Review of #148.
"""

from __future__ import annotations

import random

import pytest

import buildif
import buildtravel
import libtravel
import libworld
from libhost import AgonHost
from libworld import CARRIED, NONE, Door, Name, Role, Room, Rule, Thing, World, _State

#: Words places go by in the fuzz, one longer than the twelve a verb's word keeps.
ROLE_WORDS = ["ARCHIVE", "GATE", "DEPUTY", "QUARTERMASTER", "WARDEN"]
DEPARTMENTS = ["Judicial", "IT", "Cafeteria", "Sheriff's Office", "Hydroponics",
               "Supply"]
MARKS = ["1000A", "600A", "630B", "100C", "700B"]
FIRST = ["Lisa", "Dana", "Edward", "Kevin", "Ann"]
LAST = ["Morris", "Ortiz", "Butler", "Lee", "Smith"]
F_READ, F_ENTERED = 0, 1
BELL, SIREN = "The bell goes.", "A siren sounds."


def world(r: random.Random, depth: int | None = None) -> World:
    depth = depth or r.randint(6, 30)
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

    def landing() -> int:
        return r.randrange(1, depth)

    # Places by what they are for: some move once the notice is read, and one
    # is longer than the twelve letters a verb's word keeps.
    roles = [Role(word, r.randrange(len(rooms)),
                  *r.choice([(NONE, NONE), (F_READ, r.randrange(len(rooms)))]))
             for word in r.sample(ROLE_WORDS, r.randint(0, 3))]
    w = World(rooms=rooms, things=[Thing("notice", "A notice.", 0)], doors=doors,
              names=names, roles=roles, messages=[BELL, SIREN], sightings=r.random() < .7,
              rules=[Rule(when=[(libworld.C_HAVE, 0)],
                          then=[(libworld.A_SET, F_READ, 0)]),
                     Rule(when=[(libworld.C_TURN, r.randint(2, 90))],
                          then=[(libworld.A_PRINT, 0, 0)]),
                     Rule(when=[(libworld.C_AT, landing())],
                          then=[(libworld.A_SET, F_ENTERED, 0)]),
                     Rule(when=[(libworld.C_SHIFT, r.randrange(3)),
                                (libworld.C_AT, landing())],
                          then=[(libworld.A_PRINT, 1, 0)]),
                     Rule(when=[(libworld.C_AT, landing()),
                                (libworld.C_FLAG, F_ENTERED)],
                          then=[(libworld.A_GOTO, 0, 0)])])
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
               r.choice(["down", "up", "north", "d"]), "zz qq", "morris",
               r.choice(ROLE_WORDS).lower(), r.choice(ROLE_WORDS).lower()]
    choices += [role.word.lower() for role in w.roles] * 2
    if titles:
        title = r.choice(titles).split()
        choices += [" ".join(title), title[-1], f"{title[0]} {title[-1]}",
                    f"{' '.join(title)}'s door", f"{title[0]} {title[-1]}'S DOOR"]
    if w.doors:
        choices += addresses(r, w)
    return "go " + r.choice(["to ", "to the ", "", ""]) + r.choice(choices)


def addresses(r: random.Random, w: World) -> list[str]:
    """One door of the world said every way an address is said, a level
    that is sometimes wrong, and the mark with and without its ring."""
    door = r.choice(w.doors)
    level = int(libworld.ring_level(w.rooms[door.room].name) or 0)
    level += r.choice([0, 0, 0, 1])
    mark = door.name.lower()
    head, tail = mark[:-1], mark[-1]
    return [f"{level} {mark}", f"{level} {head} {tail}", f"{mark} on level {level}",
            f"level {level} {mark}", f"{head} {tail}", f"{mark} on level",
            f"{level}   {head}  {tail}", mark]


def answer(r: random.Random, w: World) -> str:
    """A line that may answer a tie: a level, `level N`, a word of a title or
    a room, or nothing it fits."""
    levels = [libworld.ring_level(room.name) or "0" for room in w.rooms]
    words = [x for room in w.rooms for x in room.name.replace(",", "").split()]
    words += [x for d in w.doors for x in (d.subject or "zz").split()]
    pick = r.choice(levels if r.random() < .6 else [str(r.randint(1, 30)), "zz", *words])
    return r.choice([pick, f"level {pick}", f"the {pick}", f"{pick}  "])


# --- the whole reply, from the model -----------------------------------------------


def describe(w: World, state: _State, room: int) -> list[str]:
    """`DESCRIBE`: the name, the description, what is lying there."""
    return [w.rooms[room].name, w.rooms[room].description,
            *(f"You can see {t.name}." for i, t in enumerate(w.things)
              if state.where[i] == room)]


def spoken(w: World, state: _State, said: list[tuple[int, int]]) -> list[str]:
    """What a rule pass printed, in order: a message, or a room `A_GOTO`
    moved the player to, described."""
    return [w.messages[arg] if op == libworld.A_PRINT else
            " ".join(describe(w, state, arg)) for op, arg in said]


def settle(w: World, pre: _State) -> tuple[_State, list[tuple[int, int]]]:
    """One turn's rule pass, as `World.step` runs it, and what it said."""
    said: list[tuple[int, int]] = []
    return w._settle(pre, w._heat_cap(), set(), w._clock(), said), said


def walk(w: World, state: _State, direction: str) -> tuple[list[str], _State]:
    target = w.rooms[state.here].exits.get(direction.upper())
    if target is None:
        post, said = settle(w, state)
        return ["You cannot go that way.", *spoken(w, post, said)], post
    pre = state._replace(here=target)
    post, said = settle(w, pre)
    return [*describe(w, pre, target), *spoken(w, post, said)], post


def predict(w: World, state: _State, command: str,
            clock: int) -> tuple[list[str], _State, int]:
    """(what the device prints, the state after, the clock after)."""
    if command == "look":
        post, said = settle(w, state)
        return [*describe(w, state, state.here), *spoken(w, post, said)], post, clock + 1
    if command == "take notice":
        post, said = settle(w, state._replace(
            where=libworld._set(state.where, 0, CARRIED)))
        return ["Taken.", *spoken(w, post, said)], post, clock + 1
    words = [x.upper() for x in command.split()[1:] if x.upper() not in
             libworld.NOISE_WORDS]
    direction = None
    if words and (words[0] in libworld.DIRECTIONS or words[0] in libworld.ALIASES):
        direction = libworld.ALIASES.get(words[0], words[0])
        if not libtravel.has_to(command):
            text, post = walk(w, state, direction)
            return text, post, clock + 1
    typed = libworld.phrase_of(command, 0)
    if not words:
        return [buildtravel.MESSAGES["GS_WHERE"]], state, clock
    place = libtravel.destination(w, typed, state.here, state.flags)
    if place.fits == 0 and direction is not None:
        text, post = walk(w, state, direction)
        return text, post, clock + 1
    if place.fits == 0:
        return [f"You do not know anywhere or anybody called '{typed}'."], state, clock
    if place.fits > 1:
        return [libworld.tie_question(
            typed, [p.title for p in place.found], place.fits,
            place=place.kind != libtravel.NAME)], state, clock
    there = place.found[0].room
    if there is None:
        return [f"Nobody can tell you where {place.found[0].title} lives."], state, clock
    if there == state.here:
        return [libtravel.already_there(w, place.found[0])], state, clock
    path = libtravel.route(w, state.here, there)
    if path is None:
        return [buildtravel.MESSAGES["GS_NOWAY"]], state, clock
    trip = libtravel.journey(w, state, path, clock=clock)
    text = spoken(w, trip.state, trip.said)
    if trip.stopped:
        if not any(op == libworld.A_GOTO for op, _ in trip.said):
            text += describe(w, trip.state, trip.state.here)
        return text, trip.state, clock + len(trip.path)
    line = [trip.encounter.line] if trip.encounter else []
    return [*line, *describe(w, trip.state, there), *text], trip.state, clock + len(path)


def mismatches(seed: int, commands: int) -> list[tuple[str, str, str]]:
    r = random.Random(seed)
    w = world(r)
    state = w.start_state()
    clock = 1                             # the opening pass has ticked once
    typed: list[str] = []
    predicted: list[str] = []
    asked: libtravel.Pending | None = None
    for _ in range(commands):
        roll = r.random()
        command = ("take notice" if roll < .05 and state.where[0] == state.here
                   else "look" if roll < .25 else
                   answer(r, w) if asked and roll < .7 else phrase(r, w))
        # After a tie asked back, the next line is first tried as its answer;
        # a line that is no answer and no command is not one to type.
        effective = command
        if asked:
            effective = libtravel.answer(w, asked, command, state.here,
                                         state.flags) or command
            if effective == command and command.split()[0] not in ("go", "look", "take"):
                command = effective = phrase(r, w)
        want, state, clock = predict(w, state, effective, clock)
        asked = (libtravel.pend(effective, 0, True)
                 if want[0].startswith("Which ") else None)
        typed.append(command)
        predicted.append(" ".join(" ".join(want).split()))
    host = AgonHost(stdin=[*typed, "quit"], files={})
    out = host.run(buildif.build(w).build(), max_cycles=1_000_000_000)
    screens = out.split("\r\n> ")[1:len(typed) + 1]   # not quit's
    bad = []
    for command, want, shown in zip(typed, predicted, screens, strict=True):
        got = " ".join(shown.split("\r\n", 1)[1].split())
        if got != want:
            bad.append((command, want, got))
    return bad


@pytest.mark.parametrize("seed", range(20))
def test_the_device_travels_as_the_reference_does(seed):
    assert mismatches(seed, commands=25) == []


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(20, 80))
def test_the_device_travels_as_the_reference_does_at_length(seed):
    assert mismatches(seed, commands=80) == []


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(4))
def test_every_journey_lands_in_a_state_explored_round_the_day(seed):
    """`explore(cycle=True)` on a small stair - exact, the clock round the
    whole day past the deadline - and from a sample of what it found, every
    `go to` lands in a state it found by walking."""
    r = random.Random(seed)
    w = world(r, depth=6)
    search = w.explore(cycle=True, max_states=2_000_000)
    assert search.cut_at is None
    known = set(search.states)
    journeys = 0
    for state in r.sample(search.states, min(300, len(search.states))):
        for room in w.rooms:
            after = w.step(state, f"go to {room.name}")
            if after is not None:
                journeys += 1
                assert after in known, (seed, room.name)
    assert journeys > 300
