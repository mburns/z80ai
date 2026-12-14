"""
Travel by destination, and whom you pass on the stair.

    > go to it
    On the stair you passed porters, going up under loads.
    IT

`tests/transcripts/case7.txt` wins in 132 commands and 106 of them are
`down`. `GO TO` names where to stand instead - a level, a department, a door
or a person - and one command walks there. Issue #143.

## What a journey costs, which is what walking it costs

SimSilo's stair (`data/silo.toml` `[layout]`, MIT, Michael Burns and
SimSilo contributors) is 0.04 minutes a metre, a level is 12 m floor to
floor (`data/catalog/levels.toml`), and a long climb tires: `d` metres take
`1 + d / 480` times as long a metre as a short one. So:

    one level         0.04 x 12 x (1 + 12/480)        0.49 minutes
    Level 1 to 144    0.04 x 1716 x (1 + 1716/480)    314 minutes, 21 turns

The clock's turn is a quarter of an hour, and a step down the stair has
always been one turn. Rounded up to the clock, SimSilo's one level is one
turn - `TURNS_PER_LEVEL`, and `climb_turns(1)` is what it is checked
against - so a step already charges the stair at the clock's resolution,
about thirty times SimSilo's rate.

Fair play decides the rest. A journey must never be cheaper in game time
than walking it, and the step cannot get cheaper without moving every
deadline and `case7.txt` with it. So a journey *is* the walk: the same
moves along the shortest route, a rule pass and a tick each, exactly as if
typed - 141 turns from Level 1 to Level 142, not SimSilo's 21. Unrounded,
`climb_turns` is below the step count for every climb shorter than 1,210
levels, so it never binds on a silo of 144; `tests/test_travel.py` holds
that, so a cheaper step one day would find it.

What that buys is that travel cannot do anything walking cannot. Every
state a journey reaches is one the step moves reach, in the same turns, so
`World.explore` does not enumerate `GO TO` - a name is another way of
saying a walk it already follows, the reasoning that keeps `accuse <name>`
out of it - and its state counts do not move. `libplan` can plan with it
(`travel=True`) and by default does not, so the pinned walkthrough is the
one it always was.

**A journey stops when something happens.** A rule that prints or moves the
player mid-way stops it there, the way a deadline would have found a walker
on that landing: the message, then where they stopped. So a deadline that
falls mid-journey fires at the turn it would have on foot. The changeover bell is not a rule:
it changes no state, so a journey says it on the landing it rang on and walks
on (`libtime`).

## The stair as a place

On arrival a journey reports at most one line about whom the player
passed. Nothing is stored for it and nothing is read: it is `libpresence`
over the hour and the levels crossed, step by step. The line is the first
sighting in time: the first step on which anybody is passed, and on that
step the first of these that holds:

    a person the case names   their shift changes their place - home to work
                              as it comes on, work to the Cafeteria as it
                              goes off - and the climb between the two takes
                              SimSilo's time; the player is on a level
                              between them while it does. Named only once
                              known (`World.knows`), so the stair never
                              introduces somebody the player has not read
                              about - and only in a world that opts in
                              (`World.sightings`), because the sighting
                              comes from the person's real shift and a
                              case's documents may say otherwise. A case
                              opts in only for a lie shape whose claims
                              `cases._check_schedule` held to that shift;
                              none does yet.
    a shift                   the half hour a shift comes on or goes off
                              (`simsilo.STAIR.shift_window_h`)
    porters                   the waking day errands are run in
                              (`libpresence.ERRAND_FROM` to `ERRAND_TO`),
                              going the other way under loads

A person's shift and workplace are written into the image at build time
(`Name.shift`, `Name.work`), so a journey reads no card at all: asking the
card each journey would be the shift, workplace and home hops a knock
already pays about 390 bytes for, per person the case names. The corpus's
other ten thousand are passed as the shift they are, never by name.

`on_stair` is the same table asked the other way - who is on the stair at a
turn and a level - which is the fact a case can make a clue of: a suspect
seen going down at the hour of death. No case uses it yet.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import NamedTuple

import libpresence
import libtime
import libworld
from libtime import Bells
from libworld import (
    DIRECTIONS,
    FULL,
    MAX_INPUT_LEN,
    NOISE_WORDS,
    World,
    _State,
    match_name,
    name_words,
    phrase_of,
    phrase_span,
    ranked,
)

#: SimSilo's stair, `data/silo.toml` `[layout]` at `simsilo.COMMIT`:
#: minutes a metre one way, and the length past which a climb tires.
WALK_MIN_PER_M = 0.04
WALK_TIRE_M = 480.0
#: A level floor to floor, `data/catalog/levels.toml` `height_m`.
LEVEL_M = 12.0
#: Minutes in one turn of the clock.
TURN_MINUTES = 60 // libworld.TURNS_PER_HOUR

#: A step's cost: SimSilo's one level, 0.49 minutes, rounded up to the
#: clock's quarter hour. `climb_turns(1)`, and the module docstring says why
#: a journey of `d` levels costs `d` of these rather than `climb_turns(d)`.
TURNS_PER_LEVEL = 1

#: How long a shift change crowds the stair: SimSilo's `stair_window_h`,
#: half an hour, in turns.
SHIFT_WINDOW_TURNS = 2

#: The longest climb the device can name a level for: a level is a byte.
MAX_LEVEL = 255

#: Which table answered a `GO TO`.
ROOM, DOOR, ROLE, NAME = "room", "door", "role", "name"

#: How a passing is said, by `Row.tail`. `PORTERS` is a direction relative
#: to the player - porters are passed going the other way - and the device
#: picks the second of its two words when the player is climbing.
GOING_DOWN, GOING_UP, COMING_ON, GOING_OFF, PORTERS = range(5)
TAILS: tuple[str, ...] = (", going down.", ", going up.", ", coming on.",
                          ", going off.", ", going up under loads.",
                          ", coming down empty.")
PASSED = "On the stair you passed "
PORTER_TITLE = "porters"


def climb_minutes(levels: int) -> float:
    """SimSilo's time for a fit adult to climb `levels` in one go."""
    metres = LEVEL_M * levels
    return WALK_MIN_PER_M * metres * (1 + metres / WALK_TIRE_M)


def climb_turns(levels: int) -> int:
    """That, in turns of the clock, rounded up: a climb takes at least one."""
    if levels <= 0:
        return 0
    return max(1, math.ceil(climb_minutes(levels) / TURN_MINUTES))


# --- levels ---------------------------------------------------------------------

_LANDING = re.compile(r"Level (\d+)")
_ON_LEVEL = re.compile(r"Level (\d+)\b")


def stair_level(world: World, room: int) -> int:
    """The level of a landing on the stair - a room named `Level N` - or 0
    for a room off it. Only landings count as the stair."""
    found = _LANDING.fullmatch(world.rooms[room].name)
    return int(found.group(1)) if found else 0


def room_level(world: World, room: int) -> int:
    """The level a room is on: its own name's, or the first neighbour's
    that has one (a department off a landing), or 0."""
    for candidate in [room, *(world.rooms[room].exits.get(d)
                              for d in DIRECTIONS)]:
        if candidate is None:
            continue
        found = _ON_LEVEL.match(world.rooms[candidate].name)
        if found:
            return int(found.group(1))
    return 0


def check_levels(world: World) -> None:
    """Refuse a level the device cannot hold in a byte."""
    for room in range(len(world.rooms)):
        if room_level(world, room) > MAX_LEVEL:
            raise ValueError(f"{world.rooms[room].name!r} is below level "
                             f"{MAX_LEVEL}, and a level is a byte")


# --- where to ----------------------------------------------------------------------


class Place(NamedTuple):
    """A destination: what it is called, its room - None for somebody
    with no door - and the door the phrase came to, if it came to one."""

    title: str
    room: int | None
    door: int | None = None


class Destination(NamedTuple):
    """What a `GO TO` phrase resolved to: which table answered, how many it
    fits, and the first `MAX_TIE` of them."""

    kind: str | None
    fits: int
    found: list[Place]


def destination(world: World, typed: str, here: int,
                flags: tuple[int, ...]) -> Destination:
    """`typed` (normalised, as `phrase_of` gives it) as a place to go.

    Rooms first, by name, as `World.resolve` fits a title: `Level 34`,
    `Judicial`, `Level 107, the ring`, or one word that is the first or last
    of a name - `go to level` is a tie of every level. Then, for one word, a
    door's mark on any ring: `go to 1000a`; then a role (`go to archivist`,
    `World.roles`). Then a person, through the door they live behind.
    `GT_PLACE` on the device.
    """
    if not name_words(typed):
        return Destination(None, 0, [])
    # The room the player is in first, so that a tie names it if it fits.
    order = [here, *(i for i in range(len(world.rooms)) if i != here)]
    rooms = [(kind, world.rooms[index].name, Place(world.rooms[index].name, index))
             for index in order if (kind := match_name(world.rooms[index].name, typed))]
    count, found = ranked(rooms)
    if count:
        return Destination(ROOM, count, found)
    if len(name_words(typed)) == 1:
        # A door on this ring is no tie: it is here. Otherwise room by room,
        # as `DOORTAB` is laid out, and in order within one.
        doors = [(FULL, world.rooms[door.room].name,
                  Place(world.rooms[door.room].name, door.room, index))
                 for index, door in sorted(enumerate(world.doors),
                                           key=lambda x: (x[1].room != here, x[1].room))
                 if door.name.upper() == typed]
        count, found = ranked(doors[:1] if doors and doors[0][2].room == here else doors)
        if count:
            return Destination(DOOR, count, found)
        # Then a place by what it is for: `go to archivist`. One room, so never
        # a tie, and a flag the world names may move it (`Role.at`).
        role = world.role(typed.upper())
        if role is not None:
            room = role.at(flags)
            return Destination(ROLE, 1, [Place(world.rooms[room].name, room)])
    count, people = world.resolve(typed, here, flags)
    return Destination(NAME if count else None, count, [
        Place(who.title, None if who.door is None
              else world.doors[who.door].room, who.door) for who in people])


class Pending(NamedTuple):
    """A tie asked back, waiting for its answer: the line that asked, the
    name it held (normalised), where in the line that name was, and whether
    it is resolved as `GO TO` resolves a place or as a verb resolves a
    person. `TIE_ARM` on the device."""

    line: str
    phrase: str
    span: tuple[int, int]
    place: bool


def pend(line: str, part: int, place: bool) -> Pending:
    """The tie `line` asked, about the name in `part` of it."""
    return Pending(line, phrase_of(line, part), phrase_span(line, part)[1], place)


def answer(world: World, tie: Pending, line: str, here: int,
           flags: tuple[int, ...]) -> str | None:
    """The line to run instead, if `line` answers the question `tie` asked.

    An answer is whatever, put before the name asked about or on its own,
    makes it fit exactly one: `47` for `430A` is `47 430A`, `lisa` for
    `Morris` is `lisa Morris`, `level 3` for `level` is `Level 3`. It is
    written over the name in the line that asked, so `ask morris about x`
    is asked again whole. Anything that fits one thing or none is not an
    answer and is read as a command, as it always was. `TIE_ANSWER`.
    """
    said = phrase_of(line, 0, verbed=False)
    if not said:
        return None
    for typed in (f"{said} {tie.phrase}" if tie.phrase else said, said):
        if len(typed) > MAX_INPUT_LEN:
            continue
        if tie.place:
            fits = destination(world, typed, here, flags).fits
        else:
            fits = world.resolve(typed, here, flags)[0]
        if fits == 1:
            start, end = tie.span
            new = tie.line[:start] + typed + tie.line[end:]
            return new if len(new) <= MAX_INPUT_LEN else None
    return None


THERE = "You are already there."


def already_there(world: World, place: Place) -> str:
    """What `GO TO` says of a place the player is standing in: where the door
    is, if it was a door, and what to do about it. `GT_THERE`."""
    if place.door is None:
        return THERE
    door = world.doors[place.door]
    mark = door.name.upper()
    owner = f"{door.subject}'s door, {mark}," if door.subject else f"The door {mark}"
    return f"{owner} is here on the ring. KNOCK {mark} to call."


def route(world: World, here: int, there: int) -> list[int] | None:
    """The rooms entered on the shortest way from `here` to `there`, by the
    exits in table order - `TR_ROUTE` on the device - or None if none."""
    parent = {here: here}
    queue = [here]
    while queue:
        room = queue.pop(0)
        if room == there:
            path = []
            while room != here:
                path.append(room)
                room = parent[room]
            return path[::-1]
        for direction in DIRECTIONS:
            target = world.rooms[room].exits.get(direction)
            if target is not None and target not in parent:
                parent[target] = room
                queue.append(target)
    return None


# --- whom you pass ---------------------------------------------------------------


class Row(NamedTuple):
    """One way somebody is on the stair: from turn `tod` of the day, for
    `turns`, between levels `lo` and `hi`. `ENCTAB` on the device."""

    title: str
    #: Index into `World.names`, for a person the player must know to be
    #: told of; None for a shift or the porters.
    name: int | None
    tod: int
    turns: int
    lo: int
    hi: int
    tail: int


@dataclass(frozen=True)
class Encounter:
    """Somebody passed on the stair - a fact a case could make a clue of."""

    title: str
    #: Index into `World.names`, or None for a shift or the porters.
    name: int | None
    level: int
    #: The turn on the clock as the device counts it (`CLOCK`).
    turn: int
    tail: int
    #: Whether the player was going down, which is what porters' direction
    #: is said against.
    down: bool

    @property
    def line(self) -> str:
        """What the device prints."""
        tail = self.tail if self.tail != PORTERS else PORTERS + (not self.down)
        return f"{PASSED}{self.title}{TAILS[tail]}"


def rows(world: World) -> list[Row]:
    """Every way anybody is on the stair, people the case names first if
    the world opts in to sightings, in the order the device scans them: on
    the first step that passes anybody, the earliest live row is the line."""
    top = max((stair_level(world, r) for r in range(len(world.rooms))),
              default=0)
    if not top:
        return []
    tph = libworld.TURNS_PER_HOUR
    cafeteria = next((room_level(world, i) for i, room in enumerate(world.rooms)
                      if room.name == libpresence.CAFETERIA_TITLE), 0)
    out: list[Row] = []
    for index, name in enumerate(world.names):
        if not world.sightings:
            break
        if name.shift is None or name.door is None or name.work is None:
            continue
        home = room_level(world, world.doors[name.door].room)
        work = room_level(world, name.work)
        start = libworld.SHIFT_STARTS[name.shift]
        end = (start + libworld.SHIFT_HOURS) % 24
        for hour, frm, to in ((start, home, work), (end, work, cafeteria)):
            if frm and to and frm != to:
                out.append(Row(name.title, index, hour * tph,
                               climb_turns(abs(to - frm)), min(frm, to),
                               max(frm, to), GOING_DOWN if to > frm else GOING_UP))
    for tail, offset in ((COMING_ON, 0), (GOING_OFF, libworld.SHIFT_HOURS)):
        for shift, start in enumerate(libworld.SHIFT_STARTS):
            out.append(Row(libpresence.SHIFTS[shift], None,
                           (start + offset) % 24 * tph, SHIFT_WINDOW_TURNS,
                           1, top, tail))
    out.append(Row(PORTER_TITLE, None, libpresence.ERRAND_FROM * tph,
                   (libpresence.ERRAND_TO - libpresence.ERRAND_FROM) * tph,
                   1, top, PORTERS))
    return out


def turn_of_day(turn: int) -> int:
    """The turn within the day, from midnight - `TD_TOD` on the device."""
    return (libworld.START_HOUR * libworld.TURNS_PER_HOUR
            + min(turn, libworld.CLOCK_TOP)) % libworld.DAY


def _live(row: Row, turn: int, level: int) -> bool:
    return ((turn_of_day(turn) - row.tod) % libworld.DAY < row.turns
            and row.lo <= level <= row.hi)


def sighting(world: World, table: list[Row], before: int, after: int,
             turn: int, flags: tuple[int, ...]) -> tuple[int, Encounter] | None:
    """Whom a step from `before` to `after` passes, with the clock at
    `turn`, and which row of `table` said so: the first live one. Only a
    step from one landing to another is on the stair."""
    frm, level = stair_level(world, before), stair_level(world, after)
    if not frm or not level:
        return None
    for index, row in enumerate(table):
        if not _live(row, turn, level):
            continue
        if row.name is not None and not world.knows(world.names[row.name],
                                                    after, flags):
            continue
        return index, Encounter(row.title, row.name, level, turn, row.tail,
                                level > frm)
    return None


def on_stair(world: World, turn: int, level: int) -> list[Encounter]:
    """Everybody on the stair at `level` with the clock at `turn`, known or
    not - the question a case asks to make a sighting a clue."""
    return [Encounter(row.title, row.name, level, turn, row.tail, True)
            for row in rows(world) if _live(row, turn, level)]


# --- the journey -------------------------------------------------------------------


class Journey(NamedTuple):
    """Where a `GO TO` left the player, and what they were told."""

    state: _State
    #: The rooms entered, which is the turns it cost.
    path: list[int]
    encounter: Encounter | None
    #: Whether something happened on the way and the journey stopped there.
    stopped: bool
    #: What the last rule pass printed or did to `HERE`, as `(op, arg)` in
    #: order: the stopping step's, or the arrival's.
    said: list[tuple[int, int]]
    #: The bells that rang on landings the journey passed through: narration,
    #: said as they rang, before the arrival. Not a stop (`journey`).
    heard: tuple[str, ...] = ()


def journey(world: World, state: _State, path: list[int],
            clock: int | None = None, bells: Bells | None = None) -> Journey:
    """Walk `path` from `state`: the step moves, a rule pass each - the
    same `_settle` every turn has - stopping where a rule prints or moves
    the player. `clock` is the turn the first step's pass reads, as the
    device counts it; by default the model's, which is exact until the
    clock passes the latest deadline and is clamped there.

    The line is the first sighting in time: once a step passes anybody,
    later steps are not looked at.

    With `bells` - which needs a real `clock` - a changeover on a step is
    said and the journey carries on: the bell changes no state, so walking
    on reaches the states walking would (`libtime`). A bell on the last
    step, or the one a rule stopped on, is in `said`; the earlier ones are
    in `heard`.
    """
    cap, clocked = world._heat_cap(), world._clock()
    table = rows(world)
    turn = state.turn + 1 if clock is None else clock
    seen: Encounter | None = None
    said: list[tuple[int, int]] = []
    heard: list[str] = []
    for step, room in enumerate(path):
        before = state.here
        state = state._replace(here=room)
        if seen is None:
            found = sighting(world, table, before, room, turn, state.flags)
            seen = None if found is None else found[1]
        said = []
        state = world._settle(state, cap, set(), clocked, said)
        turn += 1
        rang = None
        if bells is not None and bells.ring(state.here, turn) is not None:
            rang = len(bells.lines) - 1
        last = step == len(path) - 1
        if rang is not None and (last or said):
            said.append((libtime.BELL, rang))
        elif rang is not None and bells is not None:
            heard.append(bells.lines[rang])
        if not last and said:
            return Journey(state, path[:step + 1], None, True, said, tuple(heard))
    return Journey(state, path, seen, False, said, tuple(heard))


def has_to(command: str) -> bool:
    """Whether the word after the verb is `TO` - `GT_HASTO` on the device.
    With it, a place is tried before a direction: `go to down deep stair`."""
    words = [w for w in command.split(" ") if w]
    return len(words) > 1 and words[1].upper() == "TO"


def go(world: World, state: _State, command: str,
       moves: dict[str, _State]) -> _State | None:
    """`go <direction>` and `go to <place>` as `World.step` takes them: the
    state after, or None where the device would not travel - a tie, a
    place nobody can name, no route, or already there, none of which is
    a turn. `go down` is `down`; `go to down deep stair` is the place if
    there is one, and `down` only if nothing is called that."""
    if state.at_terminal:
        return None
    words = [w.upper() for w in command.split(" ") if w][1:]
    rest = [w for w in words if w not in NOISE_WORDS]
    direction = None
    if rest and (rest[0] in DIRECTIONS or rest[0] in libworld.ALIASES):
        direction = libworld.ALIASES.get(rest[0], rest[0]).lower()
        if not has_to(command):
            return moves.get(direction)
    place = destination(world, phrase_of(command, 0), state.here, state.flags)
    if place.fits == 0 and direction is not None:
        return moves.get(direction)
    if place.fits != 1 or place.found[0].room is None:
        return None
    path = route(world, state.here, place.found[0].room)
    if not path:
        return None
    return journey(world, state, path).state
