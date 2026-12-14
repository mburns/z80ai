"""The interview against its reference, on worlds nobody wrote.

`tests/test_interview.py` holds the device to `libinterview` on the three
lie shapes a case is built in. This draws the rest: rings of households
whose titles collide, `World.names` with doors and read-about flags, and
answers in any number and order - gated on things picked up, setting
flags that gate other answers, about any of the first seven names, to any
thing shown, or to a motive word the world has - then random ways of asking
and showing: by door word, by a name whole or in part, or by the word of a
place that goes by its work, about the night, a motive, a name, a thing held
or not, a door, a word nobody wrote; showing a thing carried or not, to a door, a
name, a tie, nobody. Each reply is predicted by stepping the model and the
device must say exactly that, `HEARD` and the flags carried along.

Seeded, so a failure is a seed and a command to replay. The long run is
`-m slow`.
"""

from __future__ import annotations

import random

import pytest

import buildif
import libinterview
import libworld
from libhost import AgonHost
from libworld import NONE, Answer, Door, Name, Role, Room, Rule, Thing, World

RING_1, LANDING, RING_2 = range(3)
FIRST = ["Lisa", "Ann", "Kevin", "Dana", "Sean"]
LAST = ["Morris", "Lee", "Ortiz", "Smith", "Ann"]
THINGS = ["log", "roster", "note", "file"]
#: Motive words a case would give (`cases.MOTIVE_TOPICS`), and the places that go by
#: their work (`cases.ROLE_PLACES`) - one of them longer than a word the parser keeps.
MOTIVES = ["POST", "WATER", "FLAT", "VOTE", "SECOND"]
ROLES = ["ARCHIVE", "ARCHIVIST", "QUARTERMASTER", "DEPUTY", "GATE"]
TEXTS = ["'I was on post,' says somebody.", "'Home all night.'",
         "They read it twice. 'A gate log says who, not why.'",
         "'We were neighbours.' " + "And that is all of it. " * 6,
         "A long look, and nothing said.", "'Married, twenty years.'"]


def title(r: random.Random) -> str:
    return f"{r.choice(FIRST)} {r.choice('AVK')}. {r.choice(LAST)}"


def world(r: random.Random) -> World:
    doors = [Door(room, f"{i + 1}{'AB'[room // 2]}", f"Door {i + 1} on room {room}.",
                  subject=title(r) if r.random() < .85 else None)
             for room, n in ((RING_1, 6), (RING_2, 4)) for i in range(n)]
    names: list[Name] = []
    seen: set[str] = set()
    for _ in range(r.randint(2, 8)):
        held = [d.subject for d in doors if d.subject]
        t = r.choice(held) if r.random() < .7 else title(r)
        if t.upper() not in seen:
            seen.add(t.upper())
            door = next((i for i, d in enumerate(doors) if d.subject == t), None)
            names.append(Name(t, door=door if r.random() < .9 else r.randrange(len(doors)),
                              flags=r.choice([(), (0,), (1,), (0, 2)])))
    things = [Thing(word, f"The {word}.", LANDING,
                    subject=r.choice([None, *(n.title for n in names), title(r)]))
              for word in r.sample(THINGS, r.randint(1, 4))]
    words = r.sample(MOTIVES, r.randint(0, 3))
    answers: list[Answer] = []
    for who, name in enumerate(names):
        if name.door is None or r.random() < .2:
            continue
        for _ in range(r.randint(1, 6)):
            ask = r.choice([libworld.NIGHT, libworld.SHOWN,
                            libworld.ABOUT + r.randrange(min(len(names), libworld.ABOUT_NAMES)),
                            *(libworld.TOPIC + k for k in range(len(words)))])
            thing = r.randrange(len(things)) if ask == libworld.SHOWN else NONE
            gate = r.choice([NONE, NONE, *range(len(things)), 8, 9])
            sets = r.choice([NONE, 8, 9, 10])
            row = Answer(who, ask, f"{name.title} #{len(answers)}: {r.choice(TEXTS)}",
                         thing=thing, gate=gate, sets=sets)
            shadowed = any(a.who == who and a.ask == ask and a.thing == thing
                           and a.gate in (NONE, gate) for a in answers)
            if not shadowed:
                answers.append(row)
    if not answers:
        answers.append(Answer(0, libworld.NIGHT, "'Nowhere,' says somebody."))
        names[0] = Name(names[0].title, door=names[0].door or 0, flags=names[0].flags)
    w = World(rooms=[Room("Level 9, the ring", "Doors.", {"EAST": LANDING}),
                     Room("Level 9", "The stair.", {"WEST": RING_1, "DOWN": RING_2}),
                     Room("Level 10, the ring", "More.", {"UP": LANDING})],
              things=things, doors=doors, names=names, interview=answers, flags=16,
              interview_words=words,
              roles=[Role(word, r.randrange(3)) for word in r.sample(ROLES, r.randint(0, 3))],
              rules=[Rule(when=[(libworld.C_HAVE, i)], then=[(libworld.A_SET, i, 0)])
                     for i in range(len(things))],
              start=LANDING)
    w.check()
    return w


def person(r: random.Random, w: World, here: int) -> str:
    """Somebody, as a player might put it: a door word here or elsewhere,
    a name whole or one word of it, or nobody."""
    doors = [d.name for d in w.doors if d.room == here] or ["1A"]
    t = r.choice([n.title for n in w.names] + [title(r)]).split()
    return r.choice([r.choice(doors).lower(), r.choice(doors), " ".join(t),
                     f"{t[0]} {t[-1]}", t[-1], t[0].lower(), "zz", "the " + t[-1],
                     r.choice(ROLES).lower(), r.choice(ROLES).lower()])


def topic(r: random.Random, w: World) -> str:
    t = r.choice([n.title for n in w.names]).split()
    return r.choice(["the night", "night", "THE NIGHT", " ".join(t), f"{t[0]} {t[-1]}",
                     t[-1], r.choice(w.things).name, "qq", "two words", "1A",
                     f"the {r.choice([*w.interview_words, *MOTIVES]).lower()}",
                     r.choice([*w.interview_words, "POST"])])


def command(r: random.Random, w: World, here: int) -> str:
    k = r.random()
    if k < .45:
        return f"ask {person(r, w, here)} about {topic(r, w)}"
    if k < .55:
        return f"{r.choice(['ask', 'talk'])} {person(r, w, here)}"
    thing = r.choice([t.name for t in w.things] + ["zz"])
    if k < .95:
        return f"show {thing} to {person(r, w, here)}"
    return f"show {r.choice([thing, ''])}".rstrip()


def mismatches(seed: int, per_room: int) -> list[tuple[str, str, str]]:
    r = random.Random(seed)
    w = world(r)
    state = w.start_state()
    commands: list[str] = []
    predicted: list[str | None] = []

    def play(c: str, predict: bool) -> None:
        nonlocal state
        if predict:
            reply = libinterview.reply(w, state, c)
            assert reply is not None, c
            predicted.append(reply.text)
        else:
            predicted.append(None)
        commands.append(c)
        after = w.step(state, c)
        if after is not None:
            state = after

    for t in w.things:
        if r.random() < .6:
            play(f"take {t.name}", False)
    for move in (None, "west", "east", "down"):
        if move:
            play(move, False)
        for _ in range(per_room):
            play(command(r, w, state.here), True)
    host = AgonHost(stdin=[*commands, "quit"], files={})
    built = buildif.build(w)
    out = host.run(built.build(), max_cycles=600_000_000)
    screens = out.split("\r\n> ")[1:]
    assert len(screens) == len(commands) + 1  # the last prompt is `quit`
    bad = []
    for c, want, screen in zip(commands, predicted, screens[:-1], strict=True):
        got = " ".join(screen.split("\r\n", 1)[1].split())
        if want is not None and got != " ".join(want.split()):
            bad.append((c, want, got))
    peek = host.cpu.peek
    heard = tuple(peek(built.labels["HEARD"] + i) for i in range(w.heard_bytes))
    flags = tuple(peek(built.labels["FLAGS"] + i) for i in range(w.flags))
    if heard != state.heard:
        bad.append(("HEARD", str(state.heard), str(heard)))
    if flags != state.flags:
        bad.append(("FLAGS", str(state.flags), str(flags)))
    return bad


@pytest.mark.parametrize("seed", range(20))
def test_the_device_interviews_as_the_reference_does(seed):
    assert mismatches(seed, per_room=8) == []


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(20, 80))
def test_the_device_interviews_as_the_reference_does_at_length(seed):
    assert mismatches(seed, per_room=25) == []
