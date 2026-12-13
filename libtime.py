"""
`TIME`, `WAIT`, and the bell: the clock, said out loud. `buildtime` is the
device; this is the reference it is held to.

    > time
    It is 0215. The next changeover is at 0600.
    > wait until the changeover
    Time passes.
    A bell rings through the stairwell: the changeover. Boots on the stair,
    and the Cafeteria will be full for the next hour.
    It is 1400. The next changeover is at 2200.

The silo has had a clock since #121 and the player could not see it: no
status line, nothing that said a shift had changed. Issue #161 gives it a
voice, and keeps two voices apart. The **narrator** says only what the
player perceives and is always reliable - fair play rests on it. The Voice
(#102) is a character and is unreliable by design; nothing here is its.

## TIME is not a turn

It reads `CLOCK` and prints the hour and the next shift's start. Nothing
is read off the card and the rules do not run.

## WAIT is a turn, and WAIT UNTIL is waiting turn by turn

`WAIT` is one turn: a rule pass and a tick, as `LOOK` is without the
description. `WAIT UNTIL` repeats it - the same `RULES_RUN` a step takes -
until the target is met, and it stops early on a rule that prints or moves
the player, as a `GO TO` journey does (`libtravel`). The bell is neither: it
changes no state, so a wait or a journey says it and carries on. The target is:

    the changeover   the clock reaches the next shift's start
    0600             the hour, a quarter-hour multiple, on the clock
    <name> is home   the door the player stands at is answered (see below)

Fair play is the argument `libtravel` makes for `GO TO`: it is never
cheaper than the same number of single waits, so every state it reaches is
one the single-`WAIT` moves reach, in the same turns. `World.explore` does
not enumerate it, `WAIT` is the same state as `LOOK`, and
`tests/test_time.py` holds the claim.

"Home" is the answer to a knock, and only at that person's door. Away from
it the reply is `AT_DOOR`, the same for everybody and no turn: a wait that
worked from anywhere would read a suspect's shift before the rota was read.
At the door it is exactly the check `ASK` makes there - the household out,
`libpresence.household_out` - so waiting equals knocking every turn. With a
card the device calls that check itself, errands included. A world with no
card has no corpus document to hash an errand from (nor can a case write
one: `cases.schedule_says`), so `rota_out` is the same check over the
household the world's own names make, by rota alone.

## The bell

On the turn a shift changes the narrator says one line about where the
player is, derived from the room and the hour and stored nowhere: the stair
for boots, the Cafeteria for the crowd, a ring for the doors, anywhere else
for the relief. The first changeover of a game says it in full, and one
overlay byte (`LESSON`) records that it has. It names only a shift - "First
Shift", never a person - which is the sightings rule of #148: the narrator
may say who is *about*, by role, and never introduces a name.

It is **opt-in**, `World.bells`, as `World.sightings` is, and every
generated case opts in (`cases.BELLED`). A changeover falls every 32 turns,
so `tests/transcripts/case7.txt` hears it at clocks 32, 64, 96 and 128.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import libpresence
import libworld
from libworld import NOISE_WORDS, Name, World, _State, phrase_of, tie_question

#: A turn a changeover falls on: every shift is eight hours, which is 32
#: turns, and the game opens on one - so the clock's multiples of it.
CHANGEOVER_TURNS = libworld.SHIFT_HOURS * libworld.TURNS_PER_HOUR

#: The pseudo-opcode a bell has in a `said` list - `(op, arg)` as
#: `World._settle` collects them - with `arg` an index into `Bells.lines`.
#: It is narration, not a rule's print: a journey or a wait says it and goes on,
#: so it is kept in `said` only to be printed in order.
BELL = 99

#: What a room is, for what the bell says there.
OTHER, LANDING, RING, CAFETERIA = range(4)

TEACHING = ("A bell rings through the stairwell: the changeover. Boots on the "
            "stair, and the Cafeteria will be full for the next hour.")

#: The bits of `LESSON`, the one overlay byte that records what the narrator
#: has taught: the first changeover, and - in a world with `ring_lesson` -
#: the first ring stood on.
BELL_TAUGHT, RING_TAUGHT = 1, 2

#: Said once, the first time the player stands on a room with doors on it:
#: a dwelling is a door to knock on, and the game has no inside.
RING_TEACHING = "People's homes are not for entering; KNOCK a door by its mark."

#: One cue a kind of room, in three pieces round the two shifts: the one
#: coming on, then the one coming off. Nothing in a cue is a person.
CUES: dict[int, tuple[str, str, str]] = {
    LANDING: ("Boots on the stair as ", " goes on and ", " comes off."),
    RING: ("Doors close along the corridor behind ", "; ",
           " is on its way to the Cafeteria."),
    CAFETERIA: ("As ", " goes on, ", " files in, and the Cafeteria fills."),
    OTHER: ("The bell rings, and ", " relieves ", "."),
}

PASSES = "Time passes."
WHEN = ("Wait until when? A time such as 0600, the changeover, or a name "
        "and 'is home'.")
#: Words that name the changeover.
CHANGEOVER_WORDS = ("CHANGEOVER", "BELL")

#: What a wait for somebody to be home says away from their door. Not a turn,
#: and nothing in it depends on who was asked.
AT_DOOR = "You would have to wait at their door."

WAITING, HOUR, HOME = "changeover", "hour", "home"


def clock_hour(clock: int) -> int:
    return libworld.hour_of(clock)


def clock_minute(clock: int) -> int:
    """Minutes past the hour: the clock goes in quarter hours."""
    quarter = min(clock, libworld.CLOCK_TOP) % libworld.TURNS_PER_HOUR
    return quarter * (60 // libworld.TURNS_PER_HOUR)


def hhmm(clock: int) -> str:
    return f"{clock_hour(clock):02d}{clock_minute(clock):02d}"


def next_start(hour: int) -> int:
    """The hour the next shift comes on, after `hour`. Never now: at 0600
    it is 1400. `NEXTHOUR` on the device."""
    on = libworld.on_duty(hour)
    return libworld.SHIFT_STARTS[(on + 1) % len(libworld.SHIFT_STARTS)]


def next_changeover(clock: int) -> int:
    return next_start(clock_hour(clock))


def time_line(clock: int) -> str:
    """What `TIME` prints, with `clock` as the device's `CLOCK` holds it."""
    return (f"It is {hhmm(clock)}. The next changeover is at "
            f"{next_changeover(clock):02d}00.")


def time_of_day(clock: int) -> int:
    """The turn within the day - `TD_TOD` on the device."""
    return (libworld.START_HOUR * libworld.TURNS_PER_HOUR
            + min(clock, libworld.CLOCK_TOP)) % libworld.DAY


# --- the bell ----------------------------------------------------------------------


def due(world: World, clock: int) -> bool:
    """Whether the tick that made the clock `clock` was a changeover. The
    device's clock stops at `CLOCK_TOP`, which is not a multiple of a shift,
    so past it nothing rings."""
    clock = min(clock, libworld.CLOCK_TOP)
    return world.bells and clock > 0 and clock % CHANGEOVER_TURNS == 0


def room_kind(world: World, room: int) -> int:
    """What the bell says of a room: the Cafeteria, a corridor with doors on
    it, a landing on the stair, or anywhere else. `BELLKIND` on the device."""
    import libtravel  # libtravel imports this module
    if world.rooms[room].name == libpresence.CAFETERIA_TITLE:
        return CAFETERIA
    if any(door.room == room for door in world.doors):
        return RING
    return LANDING if libtravel.stair_level(world, room) else OTHER


def cue(world: World, room: int, clock: int) -> str:
    """The short line for the changeover that has just made the clock
    `clock`, said in `room`."""
    on = libworld.on_duty(clock_hour(clock))
    off = (on - 1) % len(libpresence.SHIFTS)
    before, between, after = CUES[room_kind(world, room)]
    return (before + libpresence.SHIFTS[on] + between
            + libpresence.SHIFTS[off] + after)


@dataclass
class Bells:
    """Whether the lesson has been given, and what has been said: the
    reference's counterpart of `LESSON` and the device's output."""

    world: World
    lesson: bool = False
    lines: list[str] = field(default_factory=list)

    def ring(self, room: int, clock: int) -> str | None:
        """The line for the tick that made the clock `clock`, or None - the
        teaching line the first time, the cue after."""
        if not due(self.world, clock):
            return None
        line = cue(self.world, room, clock) if self.lesson else TEACHING
        self.lesson = True
        self.lines.append(line)
        return line


# --- what was typed ----------------------------------------------------------------


class Until(NamedTuple):
    """A `WAIT UNTIL` target: `WAITING`, an `HOUR` as a turn of the day, or
    a person `HOME` - an index into `World.names`."""

    kind: str
    tod: int = 0
    name: int = 0


#: Whether the household behind a name's door is out at a clock: the knock.
Knock = Callable[[int, int], bool]


def household(world: World, name: int) -> list[Name]:
    """Everybody behind the door a name lives at, or the name alone."""
    door = world.names[name].door
    if door is None:
        return [world.names[name]]
    return [who for who in world.names if who.door == door]


def rota_out(world: World, name: int, clock: int) -> bool:
    """`libpresence.household_out` for a world with no card: every member
    is on shift or eating the hour after, by the rota alone. A member with
    no shift is at home. Errands need a corpus document and are left out."""
    hour = clock_hour(clock)
    return all(libpresence.scheduled(who.shift, hour) is not None
               for who in household(world, name))


def household_mask(world: World, name: int) -> int:
    """`rota_out` as the device holds it: a bit a member's shift, and bit 7
    for a member with none, who is never away. The household is out when
    every bit is in the hour's away mask."""
    mask = 0
    for who in household(world, name):
        mask |= 0x80 if who.shift is None else 1 << who.shift
    return mask


def at_door(world: World, name: int, here: int) -> bool:
    """Whether `here` is the ring the name's door is on."""
    door = world.names[name].door
    return door is not None and world.doors[door].room == here


def met(world: World, until: Until, clock: int,
        out: Knock | None = None) -> bool:
    """Whether `until` holds at `clock`. A person is home when the knock
    at their door is answered; `out` is that check, by default `rota_out`."""
    clock = min(clock, libworld.CLOCK_TOP)
    if until.kind == WAITING:
        return clock % CHANGEOVER_TURNS == 0
    if until.kind == HOUR:
        return time_of_day(clock) == until.tod
    if out is None:
        return not rota_out(world, until.name, clock)
    return not out(until.name, clock)


def parse(world: World, command: str, here: int,
          flags: tuple[int, ...]) -> Until | str | None:
    """`wait`, with or without a target. None is a single wait, a string is
    what the game says instead - no turn - and an `Until` is a wait for it.

    Noise words (`THE`, `UNTIL`) are dropped, as the splitter does, so
    `wait until the changeover` and `wait changeover` are one. A target
    that is four digits is an hour; anything else is a name, and has to
    end in `is home`.
    """
    words = [w for w in command.split(" ") if w]
    rest = [w.upper() for w in words[1:] if w.upper() not in NOISE_WORDS]
    if not rest:
        return None
    first = rest[0]
    if first in CHANGEOVER_WORDS:
        return Until(WAITING)
    if len(first) == 4 and all("0" <= c <= "9" for c in first):
        hour, minute = int(first[:2]), int(first[2:])
        if hour > 23 or minute % 15:
            return WHEN
        return Until(HOUR, tod=hour * libworld.TURNS_PER_HOUR + minute // 15)
    if len(words) < 3 or [w.upper() for w in words[-2:]] != ["IS", "HOME"]:
        return WHEN
    typed = phrase_of(" ".join(words[:-2]), 0)
    if not typed:
        return WHEN
    count, found = world.resolve(typed, here, flags, addresses=False)
    if count == 0:
        return f"You do not know anybody called '{typed}'."
    if count > 1:
        return tie_question(typed, [who.title for who in found], count)
    for index, name in enumerate(world.names):
        if name.title == found[0].title:
            return Until(HOME, name=index)
    return f"You cannot tell when {found[0].title} is home."


# --- the wait ------------------------------------------------------------------------


class Step(NamedTuple):
    """One turn of a wait: the state after its rule pass, what the pass
    said, and what the bell said, if it rang."""

    state: _State
    said: list[tuple[int, int]]
    bell: str | None


class Waited(NamedTuple):
    """A `WAIT`: what was said before it (`Time passes.`, or the reason it
    is not a turn), its turns, and the time line a `WAIT UNTIL` ends on."""

    head: list[str]
    steps: list[Step]
    tail: str | None
    state: _State

    @property
    def turns(self) -> int:
        return len(self.steps)


def wait(world: World, state: _State, command: str, clock: int,
         bells: Bells | None = None, out: Knock | None = None) -> Waited:
    """`command`, a `wait` of some kind, taken in `state` with the device's
    clock at `clock` - the number of ticks it has made, which is the model's
    `state.turn` plus one. `bells` carries the lesson across commands; with
    none the wait says nothing of a bell, and does not stop on it. `out` is
    the knock a wait for somebody to be home makes (`met`)."""
    here = state.here
    until = parse(world, command, here, state.flags)
    if isinstance(until, str):
        return Waited([until], [], None, state)
    if until is not None and until.kind == HOME \
            and not at_door(world, until.name, here):
        return Waited([AT_DOOR], [], None, state)
    if until is not None and until.kind != WAITING \
            and met(world, until, clock, out):
        text = (f"It is already {hhmm(clock)}." if until.kind == HOUR else
                f"{world.names[until.name].title} is already home.")
        return Waited([text], [], None, state)
    heard = bells or Bells(world)
    cap, clocked = world._heat_cap(), world._clock()
    steps: list[Step] = []
    for _ in range(1 if until is None else libworld.DAY):
        said: list[tuple[int, int]] = []
        state = world._settle(state, cap, set(), clocked, said)
        clock += 1
        line = heard.ring(state.here, clock)
        steps.append(Step(state, said, line))
        if until is None or said or met(world, until, clock, out):
            break
    return Waited([PASSES], steps, None if until is None else time_line(clock),
                  state)


def wait_state(world: World, state: _State, command: str) -> _State | None:
    """`World.step` for a `wait`: the state after, or None where it is not a
    turn. Every state is one the single `look` reaches - `WAIT` is `LOOK`
    without the description - which is why `explore` does not enumerate it."""
    if state.at_terminal:
        return None
    done = wait(world, state, command, state.turn + 1)
    return done.state if done.steps else None
