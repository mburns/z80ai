"""`TIME`, `WAIT`, and the bell: the clock, said out loud.

`TIME` is not a turn. `WAIT UNTIL` is waiting turn by turn - never cheaper,
stopping on anything that prints - so it reaches only states the single
`WAIT` reaches, and `explore` does not enumerate it. The bell is the narrator
telling the player a changeover happened: in full the first time, one line
after, from the room and the hour, and naming no person. `libtime` is the
reference and `tests/test_time_fuzz.py` holds the device to it on worlds
nobody wrote. Issue #161.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import buildif
import detective
import libplan
import libpresence
import libtime
import libworld
from libhost import AgonHost
from libworld import Door, Name, Room, Rule, Thing, World

#: Landing 1, a Cafeteria off it, landing 2, and a ring of doors off that.
L1, CAFETERIA, L2, RING, HYDRO = range(5)
F_READ = 0


def bell_world(bells: bool = True, deadline: int | None = None) -> World:
    rooms = [Room("Level 1", "Landing one.", {"EAST": CAFETERIA, "DOWN": L2}),
             Room("Cafeteria", "Tables.", {"WEST": L1}),
             Room("Level 2", "Landing two.", {"UP": L1, "WEST": RING,
                                              "EAST": HYDRO}),
             Room("Level 2, the ring", "Doors.", {"EAST": L2}),
             Room("Hydroponics", "Beds.", {"WEST": L2})]
    rules = [Rule(when=[(libworld.C_HAVE, 0)], then=[(libworld.A_SET, F_READ, 0)])]
    if deadline is not None:
        rules.append(Rule(when=[(libworld.C_TURN, deadline)],
                          then=[(libworld.A_PRINT, 0, 0)]))
    return World(
        rooms=rooms, things=[Thing("notice", "A notice.", L1)],
        doors=[Door(RING, "600A", "Dana P. Ortiz lives here.",
                    subject="Dana P. Ortiz")],
        names=[Name("Dana P. Ortiz", door=0, shift=1, work=HYDRO),
               Name("Lisa V. Morris", flags=(F_READ,), shift=0, work=HYDRO),
               Name("Holston Becker")],
        rules=rules, messages=["The siren sounds."], bells=bells)


def timed_world() -> World:
    """A world whose clock the model counts a long way - past a deadline it
    never reaches - and that reads the shift, so it also keeps the day."""
    world = bell_world(False, deadline=300)
    world.rules.append(Rule(when=[(libworld.C_SHIFT, 2)],
                            then=[(libworld.A_SET, 5, 0)]))
    return world


def play(world: World, *commands: str,
         files: dict[str, bytes] | None = None) -> tuple[str, AgonHost]:
    host = AgonHost(stdin=[*commands, "quit"], files=files or {})
    out = host.run(buildif.build(world).build(), max_cycles=200_000_000)
    return out.replace("\r\n", "\n"), host


def screen(out: str, command: str) -> str:
    """What the game printed for `command`, the last time it was typed."""
    return " ".join(out.rsplit(f"> {command}\n", 1)[1].split("\n> ", 1)[0].split())


# --- TIME ---------------------------------------------------------------------


def test_time_says_the_hour_and_the_next_changeover():
    out, _ = play(bell_world(False), "time")
    assert screen(out, "time") == "It is 0615. The next changeover is at 1400."


def test_time_is_not_a_turn_and_reads_no_card():
    out, host = play(bell_world(False, deadline=2), "time", "time", "time")
    assert "The siren sounds." not in out
    assert host.io_bytes == 0


def test_waiting_to_a_quarter_past_two_in_the_morning():
    out, _ = play(bell_world(False), "wait until 0215")
    assert screen(out, "wait until 0215") == (
        "Time passes. It is 0215. The next changeover is at 0600.")


def test_time_after_a_changeover_names_the_following_shift():
    out, _ = play(bell_world(False), "wait until the changeover", "time")
    assert screen(out, "time") == "It is 1400. The next changeover is at 2200."


def test_time_at_a_shift_start_looks_forward_not_to_now():
    assert libtime.time_line(libworld.DAY // 3) == (
        "It is 1400. The next changeover is at 2200.")
    assert libtime.time_line(2 * libworld.DAY // 3 + 1) == (
        "It is 2215. The next changeover is at 0600.")


# --- WAIT ---------------------------------------------------------------------


def test_wait_is_one_turn():
    out, _ = play(bell_world(False, deadline=3), "wait", "wait")
    assert "The siren sounds." not in out
    out, _ = play(bell_world(False, deadline=3), "wait", "wait", "wait")
    assert "The siren sounds." in out


def test_wait_until_is_charged_a_turn_a_quarter_hour():
    # The deadline falls on the fifth pass, and the wait stops on it.
    out, _ = play(bell_world(False, deadline=5), "wait until 0800")
    assert screen(out, "wait until 0800") == (
        "Time passes. The siren sounds. It is 0730. The next changeover is "
        "at 1400.")


def test_wait_until_stops_early_on_a_print():
    out, _ = play(bell_world(False, deadline=4), "wait until the changeover")
    assert "The siren sounds." in out
    assert "A bell rings" not in out
    assert "It is 0715." in out


def test_waiting_for_what_is_already_so_is_not_a_turn():
    out, host = play(bell_world(False, deadline=2), "wait until 0615",
                     "wait until 0615")
    assert screen(out, "wait until 0615") == "It is already 0615."
    assert "The siren sounds." not in out
    assert host.io_bytes == 0


@pytest.mark.parametrize("typed", ["wait until 2575", "wait until zork",
                                   "wait until is home", "wait until 2400"])
def test_a_target_that_makes_no_sense_asks_when_and_is_not_a_turn(typed):
    out, _ = play(bell_world(False, deadline=2), typed, typed)
    assert screen(out, typed) == libtime.WHEN.replace("\n", " ")
    assert "The siren sounds." not in out


def test_wait_until_a_person_is_home_waits_for_the_rota():
    # Ortiz works Second Shift, 1400 to 2200, and eats the hour after.
    out, _ = play(bell_world(False), "wait until 1500",
                  "wait until ortiz is home")
    assert screen(out, "wait until ortiz is home") == (
        "Time passes. It is 2300. The next changeover is at 0600.")


def test_a_person_already_home_is_said_not_waited_for():
    out, _ = play(bell_world(False), "wait until dana ortiz is home")
    assert screen(out, "wait until dana ortiz is home") == (
        "Dana P. Ortiz is already home.")


def test_a_person_not_yet_read_about_is_not_known_by_a_surname():
    out, _ = play(bell_world(False), "wait until morris is home")
    assert screen(out, "wait until morris is home") == (
        "You do not know anybody called 'MORRIS'.")


def test_a_whole_name_is_enough_for_anybody_the_world_holds():
    # Morris works First Shift, and eats the hour after it: home at 1500.
    out, _ = play(bell_world(False), "wait until lisa morris is home")
    assert screen(out, "wait until lisa morris is home") == (
        "Time passes. It is 1500. The next changeover is at 2200.")


def test_somebody_without_a_shift_is_always_home():
    out, _ = play(bell_world(False), "wait until holston becker is home")
    assert screen(out, "wait until holston becker is home") == (
        "Holston Becker is already home.")


def test_home_is_the_rotas_and_waiting_ends_the_moment_it_says_so():
    """Every hour of the day, the reference and the table the device holds
    agree about who is away: on shift, or eating the hour after."""
    for shift in range(3):
        for hour in range(24):
            away = libpresence.away_mask(hour) >> shift & 1
            assert (libpresence.scheduled(shift, hour) is None) == (not away)


# --- the same turns as waiting turn by turn -----------------------------------------


def test_wait_until_reaches_only_states_single_waits_reach():
    world = timed_world()
    start = world.start_state()
    for target in ("wait until the changeover", "wait until 1000",
                   "wait until 0000"):
        after = world.step(start, target)
        state = start
        for _ in range(after.turn - start.turn):
            state = world.step(state, "wait")
        assert state == after
    assert world.step(start, "look") == world.step(start, "wait")


def test_waiting_is_never_cheaper_than_waiting_turn_by_turn():
    world = timed_world()
    start = world.start_state()
    after = world.step(start, "wait until the changeover")
    assert after.turn - start.turn == 31
    after = world.step(start, "wait until 1000")
    assert after.turn - start.turn == 15


def test_explore_round_the_day_finds_every_wait_until():
    world = bell_world(False, deadline=2)
    world.rules.append(Rule(when=[(libworld.C_SHIFT, 2)],
                            then=[(libworld.A_SET, 5, 0)]))
    search = world.explore(cycle=True, max_states=2_000_000)
    assert search.cut_at is None
    known = set(search.states)
    for state in search.states[:300]:
        for command in ("wait", "wait until the changeover", "wait until 1000"):
            after = world.step(state, command)
            if after is not None:
                assert after in known, command


def test_the_planner_waits_for_a_shift_in_a_few_commands():
    world = bell_world(False)
    world.goal = [(libworld.C_SHIFT, 2)]
    turns = libplan.plan(world)
    waits = libplan.plan(world, wait=True)
    assert turns is not None and waits is not None
    assert len(turns) == 64
    assert waits == ["wait until the changeover", "look"] * 2
    out, _ = play(world, *waits)
    assert out.count("Time passes.") == 2


# --- the bell -----------------------------------------------------------------------


def test_the_first_changeover_teaches_in_full():
    out, _ = play(bell_world(), "wait until the changeover")
    assert screen(out, "wait until the changeover") == (
        "Time passes. A bell rings through the stairwell: the changeover. "
        "Boots on the stair, and the Cafeteria will be full for the next "
        "hour. It is 1400. The next changeover is at 2200.")


def test_a_later_changeover_gets_one_short_cue():
    out, _ = play(bell_world(), "wait until the changeover",
                  "wait until the changeover")
    assert screen(out, "wait until the changeover") == (
        "Time passes. Boots on the stair as Third Shift goes on and Second "
        "Shift comes off. It is 2200. The next changeover is at 0600.")


def test_the_cue_is_about_where_the_player_is():
    stair, _ = play(bell_world(), "wait until the changeover",
                    "wait until the changeover")
    cafe, _ = play(bell_world(), "wait until the changeover", "east",
                   "wait until the changeover")
    assert "Boots on the stair as Third Shift goes on" in stair
    assert "As Third Shift goes on, Second Shift files in, and the Cafeteria " \
        "fills." in " ".join(cafe.split())


def test_the_cue_for_each_kind_of_room():
    world = bell_world()
    said = {libtime.room_kind(world, room): libtime.cue(world, room, 64)
            for room in range(5)}
    assert said[libtime.CAFETERIA] == (
        "As Third Shift goes on, Second Shift files in, and the Cafeteria "
        "fills.")
    assert said[libtime.LANDING] == (
        "Boots on the stair as Third Shift goes on and Second Shift comes off.")
    assert said[libtime.RING] == (
        "Doors close along the corridor behind Third Shift; Second Shift is "
        "on its way to the Cafeteria.")
    assert said[libtime.OTHER] == (
        "The bell rings, and Third Shift relieves Second Shift.")


def test_the_narrator_names_no_person():
    world = bell_world()
    titles = {part for name in world.names for part in name.title.split()}
    for clock in (32, 64, 96):
        for room in range(len(world.rooms)):
            words = set(libtime.cue(world, room, clock).replace(".", " ").split())
            assert not words & titles
    assert not set(libtime.TEACHING.split()) & titles


def test_a_changeover_without_bells_says_nothing():
    out, _ = play(bell_world(False), "wait until the changeover")
    assert "bell" not in out.lower()


def test_one_changeover_one_line_in_any_command():
    # 30 looks, then the 31st command is the one that ticks to 1400.
    out, _ = play(bell_world(), *["look"] * 31)
    assert out.count("A bell rings") == 1
    assert out.count("Boots on the stair") == 1


def test_the_lesson_is_one_overlay_byte():
    assert bell_world().overlay_bytes == bell_world(False).overlay_bytes + 1
    _, host = play(bell_world(), "save")
    assert len(host.files["SILO1.SAV"]) == 4 + bell_world().overlay_bytes


def test_a_restore_does_not_teach_the_lesson_twice():
    _, first = play(bell_world(), "wait until the changeover", "save")
    out, _ = play(bell_world(), "restore", "wait until the changeover",
                  files=first.files)
    assert "A bell rings" not in out
    assert "comes off" in out or "files in" in out


def test_a_journey_stops_at_the_bell_and_describes_where_it_stopped():
    world = bell_world()
    above = L2
    for n in range(3, 40):
        world.rooms[above].exits["DOWN"] = len(world.rooms)
        world.rooms.append(Room(f"Level {n}", f"Landing {n}.", {"UP": above}))
        above = len(world.rooms) - 1
    world.check()
    out, _ = play(world, "go to level 39")
    # Level 1 to the 31st landing is 30 steps, and the 31st command ticks
    # the clock from 31 to 32: the bell, and the journey stops where it is.
    assert screen(out, "go to level 39") == (
        "A bell rings through the stairwell: the changeover. Boots on the "
        "stair, and the Cafeteria will be full for the next hour. Level 32 "
        "Landing 32.")


def test_a_plain_move_reads_no_card():
    world = bell_world()
    _, host = play(world, "east", "west", "down", "up", "wait", "time")
    assert host.io_bytes == 0


# --- the shipped game ---------------------------------------------------------------


def test_help_and_the_detective_know_the_new_verbs():
    manual = buildif.MESSAGES["MSGHELP"]
    assert "TIME" in manual and "WAIT" in manual
    assert "TIME" in detective.VERBS and "WAIT" in detective.VERBS
    assert "TIME" in detective.HELP and "WAIT" in detective.HELP


def test_no_case_opts_in_to_the_bell_yet():
    """Case 7's walkthrough is 132 turns, so four changeovers fall inside
    it; a bell on would add four lines to a transcript pinned byte for
    byte (`tests/transcripts/case7.txt`)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))
    import cases
    assert frozenset() == cases.BELLED
    if not cases.DB_PATH.exists():
        pytest.skip("no data/silo.db")
    assert not cases.world_for_seed(7).bells
