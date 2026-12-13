"""`TIME`, `WAIT` and the bell against their reference, on worlds nobody wrote.

`tests/test_time.py` holds the device to `libtime` on one small world and the
cases someone thought of. This draws the rest, on the stairs, rings, doors
and case people `tests/test_travel_fuzz.py` draws, with the bell on or off:
`time`, `wait`, `wait until` the changeover, an hour (some not a quarter,
some not an hour at all), a person at home - whole, by surname, unknown,
a tie - and every other command that spends a turn, so the bell is held to
ring on the tick whatever the command was, and a `go to` is held to say it
and walk on, stopping only on a rule's print or move.

Each reply is predicted from the model - `libtime` for the clock and the
bell, `libtravel` for a journey, `World._settle` for every rule pass - and
the device must print exactly that. Seeded, so a failure is a seed and a
command to replay.
"""

from __future__ import annotations

import random

import pytest

import buildif
import libtime
import libtravel
import libworld
import test_travel_fuzz as fuzz
from libhost import AgonHost
from libworld import World, _State

HOURS = ["0600", "0615", "1000", "1400", "1445", "2200", "0000", "2359", "2575",
         "0130", "1200", "0100"]


def wait_phrase(r: random.Random, w: World) -> str:
    titles = [n.title for n in w.names] + [d.subject for d in w.doors if d.subject]
    target = r.choice(["", "the changeover", "changeover", "the bell",
                       r.choice(HOURS), r.choice(HOURS), "zork", "the",
                       "is home", "morris is home", "zz qq is home"])
    if titles and r.random() < .6:
        title = r.choice(titles).split()
        target = r.choice([" ".join(title), title[-1], title[0]]) + " is home"
    verb = r.choice(["wait", "wait until", "wait until", "wait for"])
    return f"{verb} {target}".strip()


def say(w: World, bells: libtime.Bells, state: _State,
        said: list[tuple[int, int]]) -> list[str]:
    """What a rule pass printed, in order, with a bell among it."""
    return [bells.lines[arg] if op == libtime.BELL else
            fuzz.spoken(w, state, [(op, arg)])[0] for op, arg in said]


def predict(w: World, bells: libtime.Bells, state: _State, command: str,
            clock: int) -> tuple[list[str], _State, int]:
    """(what the device prints, the state after, the clock after)."""
    words = command.split()
    if words[0] == "time":
        return [libtime.time_line(clock)], state, clock
    if words[0] == "wait":
        done = libtime.wait(w, state, command, clock, bells)
        text = list(done.head)
        for step in done.steps:
            text += fuzz.spoken(w, step.state, step.said)
            text += [step.bell] if step.bell else []
        if done.tail:
            text.append(done.tail)
        return text, done.state, clock + done.turns
    if command in ("look", "take notice"):
        text, post, _ = fuzz.predict(w, state, command, clock)
        line = bells.ring(post.here, clock + 1)
        return [*text, *([line] if line else [])], post, clock + 1
    return predict_go(w, bells, state, command, clock)


def predict_go(w: World, bells: libtime.Bells, state: _State, command: str,
               clock: int) -> tuple[list[str], _State, int]:
    """`go`, which `test_travel_fuzz` predicts, with the bell on the way: a
    walk of one step rings on its tick, and a journey stops where it rings."""
    typed = libworld.phrase_of(command, 0)
    words = [x.upper() for x in command.split()[1:] if x.upper() not in
             libworld.NOISE_WORDS]
    direction = None
    if words and (words[0] in libworld.DIRECTIONS or words[0] in libworld.ALIASES):
        direction = libworld.ALIASES.get(words[0], words[0])
        if not libtravel.has_to(command):
            return walked(w, bells, state, direction, clock)
    if not words:
        return fuzz.predict(w, state, command, clock)
    place = libtravel.destination(w, typed, state.here, state.flags)
    there = place.found[0].room if place.fits == 1 else None
    path = (libtravel.route(w, state.here, there)
            if there is not None and there != state.here else None)
    if place.fits == 0 and direction is not None:
        return walked(w, bells, state, direction, clock)
    if not path:
        return fuzz.predict(w, state, command, clock)
    trip = libtravel.journey(w, state, path, clock=clock, bells=bells)
    text = say(w, bells, trip.state, trip.said)
    if trip.stopped:
        text = [*trip.heard, *text]
        if not any(op == libworld.A_GOTO for op, _ in trip.said):
            text += fuzz.describe(w, trip.state, trip.state.here)
        return text, trip.state, clock + len(trip.path)
    line = [trip.encounter.line] if trip.encounter else []
    return ([*trip.heard, *line, *fuzz.describe(w, trip.state, there), *text],
            trip.state, clock + len(path))


def walked(w: World, bells: libtime.Bells, state: _State, direction: str,
           clock: int) -> tuple[list[str], _State, int]:
    text, post = fuzz.walk(w, state, direction)
    line = bells.ring(post.here, clock + 1)
    return [*text, *([line] if line else [])], post, clock + 1


def mismatches(seed: int, commands: int) -> list[tuple[str, str, str]]:
    r = random.Random(seed)
    w = fuzz.world(r)
    w.bells = r.random() < .75
    state = w.start_state()
    bells = libtime.Bells(w)
    clock = 1                             # the opening pass has ticked once
    typed: list[str] = []
    predicted: list[str] = []
    for _ in range(commands):
        roll = r.random()
        command = ("take notice" if roll < .04 and state.where[0] == state.here
                   else "look" if roll < .12 else "time" if roll < .17
                   else wait_phrase(r, w) if roll < .5 else fuzz.phrase(r, w))
        want, state, clock = predict(w, bells, state, command, clock)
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
def test_the_device_tells_the_time_as_the_reference_does(seed):
    assert mismatches(seed, commands=30) == []


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(20, 80))
def test_the_device_tells_the_time_as_the_reference_does_at_length(seed):
    assert mismatches(seed, commands=100) == []
