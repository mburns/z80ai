"""`TIME`, `WAIT`, and the bell: the clock, said out loud.

`TIME` is not a turn. `WAIT UNTIL` is waiting turn by turn - never cheaper,
stopping on a rule that prints or moves, not on the bell - so it reaches only states the single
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
import test_presence as presence
from libhost import AgonHost
from libworld import Door, Name, Room, Rule, Thing, World

#: Landing 1, a Cafeteria off it, landing 2, and a ring of doors off that.
L1, CAFETERIA, L2, RING, HYDRO = range(5)
F_READ, F_NIGHT = range(2)
#: Down to the second landing and west along the ring: the doors' room.
TO_RING = ("down", "west")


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
                    subject="Dana P. Ortiz"),
               Door(RING, "630A", "Holston Becker lives here.",
                    subject="Holston Becker")],
        names=[Name("Dana P. Ortiz", door=0, shift=1, work=HYDRO),
               Name("Lisa V. Morris", flags=(F_READ,), shift=0, work=HYDRO),
               Name("Holston Becker", door=1)],
        rules=rules, messages=["The siren sounds."], bells=bells)


def timed_world() -> World:
    """A world whose clock the model counts a long way - past a deadline it
    never reaches - and that reads the shift, so it also keeps the day."""
    world = bell_world(False, deadline=300)
    world.rules.append(Rule(when=[(libworld.C_SHIFT, 2)],
                            then=[(libworld.A_SET, F_NIGHT, 0)]))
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


def test_wait_until_a_person_is_home_waits_for_their_door_to_answer():
    # Ortiz works Second Shift, 1400 to 2200, and eats the hour after.
    out, _ = play(bell_world(False), "wait until 1500", *TO_RING,
                  "wait until ortiz is home")
    assert screen(out, "wait until ortiz is home") == (
        "Time passes. It is 2300. The next changeover is at 0600.")


def test_a_person_already_home_is_said_not_waited_for():
    out, _ = play(bell_world(False), *TO_RING, "wait until dana ortiz is home")
    assert screen(out, "wait until dana ortiz is home") == (
        "Dana P. Ortiz is already home.")


def test_a_person_not_yet_read_about_is_not_known_by_a_surname():
    out, _ = play(bell_world(False), "wait until morris is home")
    assert screen(out, "wait until morris is home") == (
        "You do not know anybody called 'MORRIS'.")


def test_waiting_for_somebody_is_only_at_their_door_and_costs_no_turn():
    # Whole names are known from anywhere; none of them is answered from a
    # landing, whoever has a door, and none of it is a turn.
    world = bell_world(False, deadline=2)
    typed = ("wait until dana ortiz is home", "wait until lisa morris is home",
             "wait until holston becker is home")
    out, host = play(world, *typed, *typed)
    for command in typed:
        assert screen(out, command) == libtime.AT_DOOR
    assert "The siren sounds." not in out
    assert host.io_bytes == 0


def test_the_reply_away_from_the_door_is_the_same_for_everybody():
    # Morris works the shift the player starts on, Ortiz the next, Becker
    # none, and a stranger has no door: the same words from the landing.
    replies = {screen(play(bell_world(False), command)[0], command)
               for command in ("wait until dana ortiz is home",
                               "wait until lisa morris is home",
                               "wait until holston becker is home")}
    assert replies == {"You would have to wait at their door."}


def test_a_door_that_is_not_theirs_does_not_answer_either():
    # Morris has no door at all, even standing on the ring; Becker's door is
    # on it but Dana's is the one beside him.
    out, _ = play(bell_world(False), *TO_RING, "wait until lisa morris is home")
    assert screen(out, "wait until lisa morris is home") == libtime.AT_DOOR


def test_somebody_without_a_shift_is_always_home_at_their_door():
    out, _ = play(bell_world(False), *TO_RING, "wait until holston becker is home")
    assert screen(out, "wait until holston becker is home") == (
        "Holston Becker is already home.")


def shared_world() -> World:
    """Dana, on Second Shift, shares her door with Kay on First."""
    world = bell_world(False)
    world.names.append(Name("Kay Ortiz", door=0, shift=0))
    return world


def test_a_household_is_home_when_any_of_it_is():
    # At 1400 Dana is on shift and Kay has come off to eat; at 1500 Kay is
    # home, and the door is answered although Dana is at work until 2200.
    out, _ = play(shared_world(), "wait until 1400", *TO_RING,
                  "wait until dana ortiz is home")
    assert screen(out, "wait until dana ortiz is home") == (
        "Time passes. It is 1500. The next changeover is at 2200.")


def test_a_household_is_out_only_when_everybody_in_it_is():
    world = shared_world()
    dana, kay = 0, 3
    assert [libtime.rota_out(world, dana, 4 * (h - 6)) for h in (14, 15, 22)] \
        == [True, False, False]
    assert libtime.household_mask(world, dana) == libtime.household_mask(world, kay)


def test_home_is_the_rotas_and_waiting_ends_the_moment_it_says_so():
    """Every hour of the day, the reference and the table the device holds
    agree about who is away: on shift, or eating the hour after."""
    for shift in range(3):
        for hour in range(24):
            away = libpresence.away_mask(hour) >> shift & 1
            assert (libpresence.scheduled(shift, hour) is None) == (not away)


# --- the same turns as waiting turn by turn -----------------------------------------


def overlay_after(world: World, *commands: str) -> bytes:
    """The overlay the device holds after `commands`: the clock, the flags,
    everything a restore would bring back."""
    _, host = play(world, *commands, "save")
    return host.files["SILO1.SAV"]


@pytest.mark.parametrize("target, turns", [("the changeover", 31), ("1000", 15),
                                           ("0000", 71), ("1400", 31),
                                           ("2215", 64)])
def test_wait_until_leaves_the_device_where_single_waits_leave_it(target, turns):
    """The fair-play claim, on the device: the state after `WAIT UNTIL` is the
    state after that many `WAIT`s - same clock, same flags, same everything.
    The count is the turns it must cost, held here as a number."""
    world = timed_world()
    once = overlay_after(world, f"wait until {target}")
    many = overlay_after(world, *["wait"] * turns)
    assert once == many
    assert overlay_after(world, *["wait"] * (turns - 1)) != once


def test_the_reference_agrees_a_wait_until_costs_what_the_single_waits_cost():
    world = timed_world()
    start = world.start_state()
    assert world.step(start, "look") == world.step(start, "wait")
    for target, turns in (("the changeover", 31), ("1000", 15), ("0000", 71)):
        after = world.step(start, f"wait until {target}")
        assert after.turn - start.turn == turns


def test_explore_round_the_day_finds_every_wait_until():
    world = bell_world(False, deadline=2)
    world.rules.append(Rule(when=[(libworld.C_SHIFT, 2)],
                            then=[(libworld.A_SET, F_NIGHT, 0)]))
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
    out, _ = play(world, *waits, "time")
    assert out.count("Time passes.") == 2
    # The goal holds on the device: Third Shift is on, at 2215, and the
    # sixty-four single looks the planner took by default end at the same.
    assert screen(out, "time") == "It is 2215. The next changeover is at 0600."
    stepped, _ = play(world, *turns, "time")
    assert screen(stepped, "time") == screen(out, "time")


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


def deep_world(bells: bool = True) -> World:
    """`bell_world` with a stair down to Level 39."""
    world = bell_world(bells)
    above = L2
    for n in range(3, 40):
        world.rooms[above].exits["DOWN"] = len(world.rooms)
        world.rooms.append(Room(f"Level {n}", f"Landing {n}.", {"UP": above}))
        above = len(world.rooms) - 1
    world.check()
    return world


def test_a_journey_says_the_bell_and_walks_on_to_where_it_was_going():
    out, _ = play(deep_world(), "go to level 39")
    # Level 1 to the 31st landing is 30 steps, and the 31st command ticks the
    # clock from 31 to 32: the bell, said on that landing, and the journey
    # goes on to Level 39.
    assert screen(out, "go to level 39") == (
        "A bell rings through the stairwell: the changeover. Boots on the "
        "stair, and the Cafeteria will be full for the next hour. On the "
        "stair you passed First Shift, coming on. Level 39 Landing 39.")


def test_a_journey_across_a_bell_lands_where_walking_lands(tmp_path):
    steps = ["down"] * 38
    _, walked = play(deep_world(), *steps, "save")
    _, travelled = play(deep_world(), "go to level 39", "save")
    assert travelled.files["SILO1.SAV"] == walked.files["SILO1.SAV"]


def test_the_reference_reaches_the_same_state_with_or_without_the_bell():
    import libtravel
    world = deep_world()
    state = world.start_state()
    path = libtravel.route(world, state.here, len(world.rooms) - 1)
    clock = state.turn + 1
    plain = libtravel.journey(world, state, path)
    belled = libtravel.journey(world, state, path, clock=clock,
                               bells=libtime.Bells(world))
    assert not belled.stopped and belled.path == path
    assert belled.state == plain.state
    assert len(belled.heard) == 1 and belled.heard[0].startswith("A bell rings")


def test_a_journey_still_stops_where_a_rule_prints():
    world = deep_world()
    world.rules.append(Rule(when=[(libworld.C_TURN, 10)],
                            then=[(libworld.A_PRINT, 0, 0)]))
    out, _ = play(world, "go to level 39")
    assert screen(out, "go to level 39") == "The siren sounds. Level 11 Landing 11."


def test_wait_until_says_the_bell_and_waits_on():
    out, _ = play(bell_world(), "wait until 1500")
    assert screen(out, "wait until 1500") == (
        "Time passes. A bell rings through the stairwell: the changeover. Boots "
        "on the stair, and the Cafeteria will be full for the next hour. "
        "It is 1500. The next changeover is at 2200.")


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


def test_every_case_opts_in_to_the_bell():
    """Case 7's walkthrough is 132 turns, so four changeovers fall inside
    it, and `tests/transcripts/case7.txt` holds them."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))
    import cases
    assert frozenset(cases.SHAPES) == cases.BELLED
    if not cases.DB_PATH.exists():
        pytest.skip("no data/silo.db")
    assert cases.world_for_seed(7).bells


# --- at a door with a card: the knock every turn ------------------------------------


@pytest.fixture(scope="module")
def named_card(tmp_path_factory):
    """`test_presence`'s card, with its people in the world's names."""
    return presence.presence_card(tmp_path_factory.mktemp("named"), named=True)


def asks_until_answered(named_card, start: int, door: str) -> int:
    """Knocking at `door` once a turn from `start` looks in: how many turns
    went by before one was answered."""
    other = "600A" if door == "630A" else "630A"
    out, _ = presence.play(named_card, *["look"] * start, *[f"ask {door} about {other}"] * 120)
    answers = presence.replies(out)
    return next(n for n, said in enumerate(answers) if presence.AWAY not in said)


@pytest.mark.parametrize("start", [0, 5, 26, 31, 55, 78, 90])
@pytest.mark.parametrize("door, person", [("600A", "ann first"), ("630A", "ben second"),
                                          ("660A", "cat third"), ("690A", "eve third"),
                                          ("690A", "dan first")])
def test_waiting_for_a_person_is_knocking_every_turn(named_card, start, door, person):
    """The household check the door makes, errands included: the wait ends on
    the clock the first answered knock was made at, and says it is already home
    when the first knock is."""
    wait = f"wait until {person} is home"
    out, _ = presence.play(named_card, *["look"] * start, wait, "time")
    shown = " ".join(out.split("> " + wait, 1)[1].split("> time", 1)[0].split())
    turns = asks_until_answered(named_card, start, door)
    clock = start + 1 + turns
    if turns == 0:
        assert shown.endswith("is already home."), shown
    else:
        assert f"It is {libtime.hhmm(clock)}." in shown, (shown, clock)


# --- the clock's top ----------------------------------------------------------------


def test_the_reference_stops_at_the_clocks_top_as_the_device_does():
    """`CLOCK` saturates at 65,535, which is not a multiple of a shift: past
    it no bell rings and no wait for the changeover is ever met, where an
    unclamped 65,536 would have been both."""
    top = libworld.CLOCK_TOP
    world = bell_world()
    assert (top + 1) % libtime.CHANGEOVER_TURNS == 0
    assert not libtime.due(world, top + 1)
    assert not libtime.due(world, top + 1000)
    assert not libtime.met(world, libtime.Until(libtime.WAITING), top + 1)
    assert libtime.due(world, top - 31)


def test_the_device_rings_no_bell_at_the_clocks_top():
    """Saturate the clock by saving a game at the top, and the next turns say
    nothing of a bell. The overlay is `SV`, the stamp, then `CLOCK` after the
    flags; here it is found by diffing a save at clock 1 and at clock 2."""
    world = bell_world()
    first = overlay_after(world, "look")
    second = overlay_after(world, "look", "look")
    at = next(i for i in range(len(first)) if first[i] != second[i])
    top = bytearray(first)
    top[at:at + 2] = libworld.CLOCK_TOP.to_bytes(2, "little")
    out, _ = play(world, "restore", "look", "look", "look", files={
        "SILO1.SAV": bytes(top)})
    assert "A bell rings" not in out and "comes off" not in out
