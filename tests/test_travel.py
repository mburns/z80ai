"""`GO TO`: travel by destination, charged what walking charges.

One command walks to a level, a department, a door or a person; the clock
is charged a turn a room, exactly as the step moves would have been, so a
journey can never be cheaper than the walk; a rule that speaks on the way
stops it there; and on arrival one line says whom the player passed on the
stair, from `libpresence` and the image, with no card read. `libtravel` is
the reference and `tests/test_travel_fuzz.py` holds the device to it on
worlds nobody wrote. Issue #143.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

import buildif
import buildtravel
import libplan
import libtravel
import libworld
import worlds_mystery
from libhost import AgonHost
from libworld import Door, Name, Room, Rule, Thing, World

LEVELS = 40
CAFETERIA, JUDICIAL, HYDRO, RING_38, RING_5 = range(LEVELS, LEVELS + 5)
F_READ = 0


def level(n: int) -> int:
    """The room of the landing on level `n`."""
    return n - 1


def stair_world(deadline: int | None = None) -> World:
    """Forty landings, three departments, two rings with a `1000A` each,
    and three people the case names: Ortiz known from the start, Morris
    once the notice is read, Becker with no flat."""
    rooms = [Room(f"Level {n}", f"Landing {n}.") for n in range(1, LEVELS + 1)]
    for n in range(1, LEVELS):
        rooms[level(n)].exits["DOWN"] = level(n + 1)
        rooms[level(n + 1)].exits["UP"] = level(n)
    for name, n, direction, back in (("Cafeteria", 1, "EAST", "WEST"),
                                     ("Judicial", 2, "EAST", "WEST"),
                                     ("Hydroponics", 30, "EAST", "WEST"),
                                     ("Level 38, the ring", 38, "WEST", "EAST"),
                                     ("Level 5, the ring", 5, "WEST", "EAST")):
        rooms[level(n)].exits[direction] = len(rooms)
        rooms.append(Room(name, f"{name}, described.", {back: level(n)}))
    rules = [Rule(when=[(libworld.C_HAVE, 0)], then=[(libworld.A_SET, F_READ, 0)])]
    messages = ["The bell goes for the change of shift."]
    if deadline is not None:
        rules.append(Rule(when=[(libworld.C_TURN, deadline)],
                          then=[(libworld.A_PRINT, 0, 0)]))
    return World(
        rooms=rooms,
        things=[Thing("notice", "A notice naming Lisa V. Morris.", level(1))],
        doors=[Door(RING_38, "1000A", "Lisa V. Morris lives here.",
                    subject="Lisa V. Morris"),
               Door(RING_38, "600A", "Dana P. Ortiz lives here.",
                    subject="Dana P. Ortiz"),
               Door(RING_5, "1000A", "Edward Y. Butler lives here.",
                    subject="Edward Y. Butler")],
        names=[Name("Dana P. Ortiz", door=1, shift=1, work=JUDICIAL),
               Name("Lisa V. Morris", door=0, flags=(F_READ,), shift=1,
                    work=HYDRO),
               Name("Holston Becker")],
        rules=rules, messages=messages, start=level(1), sightings=True)


def play(world: World, *commands: str) -> tuple[str, AgonHost]:
    host = AgonHost(stdin=[*commands, "quit"], files={})
    out = host.run(buildif.build(world).build(), max_cycles=200_000_000)
    return out.replace("\r\n", "\n"), host


def said(out: str, phrase: str) -> bool:
    return " ".join(phrase.split()) in " ".join(out.split())


def screen(out: str, command: str) -> str:
    """What the game printed for `command`, the last time it was typed."""
    return out.rsplit(f"> {command}\n", 1)[1].split("\n> ", 1)[0]


def walk(world: World, state: libworld._State, there: int) -> libworld._State:
    """The same journey on foot, a step move a room."""
    path = libtravel.route(world, state.here, there)
    assert path is not None
    for room in path:
        direction = next(d for d, r in world.rooms[state.here].exits.items()
                         if r == room)
        after = world.step(state, direction.lower())
        assert after is not None
        state = after
    return state


# --- what it costs ------------------------------------------------------------------


def test_a_step_is_simsilos_level_rounded_up_to_the_clock():
    assert libtravel.TURN_MINUTES == 15
    assert libtravel.climb_minutes(1) == pytest.approx(0.492)
    assert libtravel.climb_turns(1) == libtravel.TURNS_PER_LEVEL == 1


def test_simsilos_whole_stair_is_five_and_a_quarter_hours():
    """`data/silo.toml` says the whole stair is 5 1/2 h; 143 levels of 12 m
    by its own formula is 314 minutes."""
    assert libtravel.climb_minutes(143) == pytest.approx(314.0, abs=0.5)
    assert libtravel.climb_turns(143) == 21


def test_a_journey_is_never_cheaper_than_simsilo_says_the_climb_is():
    """A turn a level is the walk's price, and it is at least SimSilo's for
    every climb the silo has - so `climb_turns` never binds here."""
    assert all(libtravel.climb_turns(d) <= d * libtravel.TURNS_PER_LEVEL
               for d in range(1, 145))


def test_the_shift_window_is_simsilos_half_hour():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))
    import simsilo
    window = math.ceil(simsilo.STAIR.shift_window_h * libworld.TURNS_PER_HOUR)
    assert window == libtravel.SHIFT_WINDOW_TURNS


def test_a_journey_reaches_the_state_the_walk_does_turn_for_turn():
    world = stair_world(deadline=100)
    start = world.start_state()
    for there in (level(40), JUDICIAL, RING_38, HYDRO, CAFETERIA):
        travelled = world.step(start, f"go to {world.rooms[there].name}")
        assert travelled == walk(world, start, there)


@pytest.mark.parametrize("shift", [False, True])
def test_every_journey_lands_in_a_state_explore_already_has(shift):
    """`explore` does not enumerate `GO TO`, and needs not: from every
    state it reaches, every journey lands in one it reached by walking.
    With a `C_SHIFT` rule too, explored round the whole day."""
    rules = [Rule(when=[(libworld.C_HAVE, 0)], then=[(libworld.A_SET, 0, 0)]),
             Rule(when=[(libworld.C_TURN, 6)], then=[(libworld.A_PRINT, 0, 0)])]
    if shift:
        rules.append(Rule(when=[(libworld.C_SHIFT, 1), (libworld.C_AT, 1)],
                          then=[(libworld.A_PRINT, 1, 0)], once=False))
    world = World(rooms=[Room("Level 1", "a", {"DOWN": 1, "EAST": 3}),
                         Room("Level 2", "b", {"UP": 0, "DOWN": 2}),
                         Room("Level 3", "c", {"UP": 1}),
                         Room("Judicial", "d", {"WEST": 0})],
                  things=[Thing("file", "A file.", 2)],
                  messages=["Late.", "Second Shift is on the stair."],
                  rules=rules,
                  goal=[(libworld.C_FLAG, 0), (libworld.C_AT, 3)])
    search = world.explore(cycle=shift)
    assert search.cut_at is None
    known = set(search.states)
    journeys = 0
    for state in search.states:
        for room in world.rooms:
            after = world.step(state, f"go to {room.name}")
            if after is not None:
                journeys += 1
                assert after in known
    assert journeys > len(search.states)


def test_explore_counts_the_mystery_as_it_did():
    assert len(worlds_mystery.mystery().explore().states) == 92_064


def test_the_clock_is_charged_the_rooms_walked():
    """Level 1 to Level 40 is 39 turns, as 39 `down`s are."""
    world = stair_world(deadline=39)
    out, _ = play(world, "go to level 40")
    assert said(out, "The bell goes for the change of shift.")
    assert said(screen(out, "go to level 40"), "Level 40 Landing 40.")
    early, _ = play(stair_world(deadline=40), "go to level 40")
    assert "The bell" not in early


def test_a_deadline_mid_journey_stops_it_where_it_fell():
    world = stair_world(deadline=10)
    out, _ = play(world, "go to level 40", "look")
    stop = screen(out, "go to level 40")
    assert said(stop, "The bell goes for the change of shift. Level 11 Landing 11.")
    assert said(screen(out, "look"), "Level 11")
    state = world.step(world.start_state(), "go to level 40")
    assert state is not None and state.here == level(11) and state.turn == 10


def test_a_journey_reads_and_writes_no_card():
    _, host = play(stair_world(), "go to level 40")
    assert host.io_bytes == 0


# --- where to -----------------------------------------------------------------------


def test_go_to_a_department_and_a_ring_by_name():
    out, _ = play(stair_world(), "go to judicial", "go to level 38, the ring")
    assert said(screen(out, "go to judicial"), "Judicial Judicial, described.")
    assert said(screen(out, "go to level 38, the ring"), "Level 38, the ring")


def test_go_north_is_north():
    out, _ = play(stair_world(), "go down")
    assert said(screen(out, "go down"), "Level 2 Landing 2.")


def test_one_word_that_fits_many_rooms_is_asked_back_and_not_a_turn():
    world = stair_world(deadline=2)
    out, _ = play(world, "go to level", "look")
    assert said(screen(out, "go to level"),
                "Which Level: Level 1, Level 2, Level 3, Level 4 or somewhere else?")
    assert "The bell" not in out           # two turns would have rung it


def test_a_door_mark_on_one_ring_goes_there_and_on_two_is_asked():
    world = stair_world()
    out, _ = play(world, "go to 1000a")
    assert said(out, "Which 1000a: Level 38, the ring or Level 5, the ring?")
    out, _ = play(world, "go to 600a")
    assert said(screen(out, "go to 600a"), "Level 38, the ring")


def test_a_door_mark_on_this_ring_is_no_tie_but_is_said_to_be_here():
    out, _ = play(stair_world(), "go to 600a", "go to 1000a", "go to dana ortiz",
                  "go to dana p. ortiz's door", "go to level 38, the ring")
    assert said(screen(out, "go to 1000a"),
                "Lisa V. Morris's door, 1000A, is here on the ring. KNOCK 1000A to call.")
    assert said(screen(out, "go to dana ortiz"),
                "Dana P. Ortiz's door, 600A, is here on the ring. KNOCK 600A to call.")
    assert said(screen(out, "go to dana p. ortiz's door"),
                "Dana P. Ortiz's door, 600A, is here on the ring. KNOCK 600A to call.")
    assert said(screen(out, "go to level 38, the ring"), "You are already there.")


def test_a_person_is_gone_to_at_their_door():
    out, _ = play(stair_world(), "go to dana ortiz")
    assert said(screen(out, "go to dana ortiz"), "Level 38, the ring")


def test_somebody_with_no_door_is_nowhere_to_go():
    out, _ = play(stair_world(), "go to holston becker")
    assert said(out, "Nobody can tell you where Holston Becker lives.")


def test_a_name_nobody_has_is_named_back():
    out, host = play(stair_world(), "go to zz qq")
    assert said(out, "You do not know anywhere or anybody called 'ZZ QQ'.")
    assert host.files["SILO.ASK"].strip() == b"go to zz qq"


def test_go_alone_and_already_there():
    out, _ = play(stair_world(), "go", "go to level 1")
    assert said(screen(out, "go"), buildtravel.MESSAGES["GS_WHERE"])
    assert said(screen(out, "go to level 1"), "You are already there.")


@pytest.mark.parametrize("refusal", ["go", "go to the", "go to level 1",
                                     "go to zz qq", "go to holston becker",
                                     "go to level 41"])
def test_going_nowhere_is_not_a_turn(refusal):
    """A deadline at turn 2: one look rings it, a refusal and a look do not."""
    out, _ = play(stair_world(deadline=2), refusal, "look")
    assert "The bell" not in out
    rung, _ = play(stair_world(deadline=2), "look", "look")
    assert "The bell" in rung
    world = stair_world(deadline=2)
    assert world.step(world.start_state(), refusal) is None


def test_no_way_there_is_not_a_turn():
    world = stair_world(deadline=2)
    world.rooms.append(Room("Level 41", "Sealed off."))
    out, _ = play(world, "go to level 41", "look")
    assert said(screen(out, "go to level 41"), "There is no way there from here.")
    assert "The bell" not in out


def test_a_place_named_with_a_direction_word_is_the_place_after_to():
    """`go to down deep stair` is the room; `go down deep stair` is `down`;
    `go to down` with nothing called that is `down` too."""
    world = stair_world()
    world.rooms[level(3)].exits["EAST"] = len(world.rooms)
    world.rooms.append(Room("Down Deep Stair", "The old stair.",
                            {"WEST": level(3)}))
    out, _ = play(world, "go to down deep stair", "go down deep stair")
    assert said(screen(out, "go to down deep stair"), "Down Deep Stair The old stair.")
    assert said(screen(out, "go down deep stair"), "You cannot go that way.")
    plain, _ = play(stair_world(), "go to down")
    assert said(screen(plain, "go to down"), "Level 2 Landing 2.")
    start = world.start_state()
    assert world.step(start, "go to down deep stair").here == len(world.rooms) - 1
    assert world.step(start, "go down deep stair").here == level(2)


# --- whom you pass ------------------------------------------------------------------


def test_a_shift_coming_on_is_passed_at_the_change():
    """The first command is the clock's turn 1: 06:15, inside First Shift's
    half hour."""
    out, _ = play(stair_world(), "go to level 3")
    assert said(screen(out, "go to level 3"),
                "On the stair you passed First Shift, coming on. Level 3")


def test_porters_are_on_the_stair_all_day_going_the_other_way():
    world = stair_world()
    looks = ["look"] * 8                   # past the shift's half hour
    down, _ = play(world, *looks, "go to level 10")
    assert said(down, "On the stair you passed porters, going up under loads.")
    up, _ = play(world, *looks, "go to level 10", "go to level 2")
    assert said(screen(up, "go to level 2"),
                "On the stair you passed porters, coming down empty.")


def test_a_named_suspect_on_their_way_to_work_is_passed_in_a_world_that_opts_in():
    """Ortiz works Second Shift in Judicial (level 2) and lives on 38: at
    14:00 - the clock's turn 32 - she climbs 36 levels, which SimSilo makes
    three turns. Within one step she outranks the shift and the porters."""
    out, _ = play(stair_world(), *["look"] * 31, "go to level 40")
    assert said(screen(out, "go to level 40"),
                "On the stair you passed Dana P. Ortiz, going up.")


def test_the_line_is_the_first_sighting_in_time():
    """Setting off at 13:45 the first landing passes porters, and Ortiz a
    landing later is not what the player is told."""
    out, _ = play(stair_world(), *["look"] * 30, "go to level 40")
    assert said(screen(out, "go to level 40"),
                "On the stair you passed porters, going up under loads.")


def test_a_world_that_does_not_opt_in_names_nobody_on_the_stair():
    world = stair_world()
    world.sightings = False
    out, _ = play(world, *["look"] * 31, "go to level 40")
    assert said(screen(out, "go to level 40"),
                "On the stair you passed Second Shift, coming on.")
    assert all(row.name is None for row in libtravel.rows(world))


def test_a_suspect_not_yet_read_about_is_not_named():
    """Morris climbs from 38 to Hydroponics on 30 at 14:00, one turn by
    SimSilo; a player stepping onto Level 30 then passes her - and is told
    so only once the notice naming her has been read."""
    world = stair_world()
    world.names = [world.names[1]]
    walk_there = ["go to level 29", "look", "look", "go to level 40"]
    unread, _ = play(world, "look", *walk_there)
    assert said(screen(unread, "go to level 40"),
                "On the stair you passed Second Shift, coming on.")
    read, _ = play(world, "take notice", *walk_there)
    assert said(screen(read, "go to level 40"),
                "On the stair you passed Lisa V. Morris, going up.")


def test_the_reference_says_who_was_passed_the_way_the_device_does():
    world = stair_world()
    state = world.start_state()
    path = libtravel.route(world, state.here, level(40))
    assert path is not None
    trip = libtravel.journey(world, state, path, clock=32)
    assert trip.encounter is not None
    assert trip.encounter.line == "On the stair you passed Dana P. Ortiz, going up."
    assert trip.encounter.name == 0 and trip.encounter.turn == 32
    early = libtravel.journey(world, state, path, clock=31)
    assert early.encounter is not None and early.encounter.title == "porters"


def test_on_stair_is_the_clue_a_case_could_use():
    """Who is on the stair at a level and an hour, known or not."""
    world = stair_world()
    seen = {e.title for e in libtravel.on_stair(world, 32, 20)}
    assert {"Dana P. Ortiz", "Lisa V. Morris"} - seen == {"Lisa V. Morris"}
    assert "Second Shift" in seen and "porters" in seen


# --- the planner -------------------------------------------------------------------


def test_the_planner_steps_unless_told_to_travel():
    world = stair_world()
    world.goal = [(libworld.C_FLAG, F_READ), (libworld.C_AT, HYDRO)]
    walking = libplan.plan(world)
    travelling = libplan.plan(world, travel=True)
    assert walking is not None and travelling is not None
    assert not any(c.startswith("go ") for c in walking)
    assert travelling[-1] == "go to hydroponics"
    assert len(travelling) < len(walking) // 5
    out, _ = play(world, *travelling)
    assert said(screen(out, "go to hydroponics"), "Hydroponics, described.")


def test_case_seven_wins_by_travel_in_the_same_turns():
    """Needs `data/silo.db`, as `case7.txt` does."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))
    import cases
    try:
        world = cases.world_for_seed(7)
    except FileNotFoundError:
        pytest.skip("no data/silo.db")
    walking = libplan.plan(world)
    travelling = libplan.plan(world, travel=True)
    assert walking is not None and travelling is not None
    assert len(travelling) < len(walking) // 5
    state = world.start_state()
    for command in travelling:
        state = world.step(state, command)
    assert state.turn == len(walking)
    out, host = play(world, *travelling)
    assert said(out, world.win_text)
    assert host.io_bytes == 0
    # The roster puts Morris on post all night; the stair must not put her
    # on it at 14:00 (review of #148). Shifts and porters only.
    passed = [line for line in out.splitlines() if libtravel.PASSED in line]
    assert passed
    assert not any(name.title in line for line in passed for name in world.names)


@pytest.mark.slow
def test_no_case_in_seeds_0_to_50_names_anybody_on_the_stair():
    """No lie shape opts in to sightings yet (`cases.SIGHTED`), so no
    case's stair table has a person in it, and the device emits none."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))
    import cases
    if not cases.DB_PATH.exists():
        pytest.skip("no data/silo.db")
    built = 0
    for seed in range(51):
        try:
            world = cases.world_for_seed(seed)
        except cases.Unfair:
            continue
        built += 1
        assert not world.sightings, seed
        assert all(row.name is None for row in libtravel.rows(world)), seed
    assert built > 40
