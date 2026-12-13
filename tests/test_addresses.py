"""A door by its address: `47 430 A`, ties that can be answered, and "knock, don't enter".

The game prints a dwelling as `47 430 A` and for a while no verb took what it
printed (issue #172: a play-tester stopped on all three seeds at that wall).
`libworld.World.address` is the reference for what an address is,
`tests/test_names_fuzz.py` and `tests/test_travel_fuzz.py` draw the rest of
the cases at random, and this holds the behaviour that is worth a sentence:
what each verb does with one, that away from its ring it says where the door
is and spends nothing, that it names nobody it should not, that the next line
after a tie is its answer, and the lesson.
"""

from __future__ import annotations

import pytest

import buildif
import libnames
import libtime
import libworld
from libhost import AgonHost
from libworld import Door, Room, Rule, World
from test_names_as_nouns import RING_1, RING_2, names_world, play, said


def ring_world() -> World:
    """`names_world` with a `1000A` on the second ring too, so a mark alone
    does not say which."""
    world = names_world()
    world.doors.append(Door(RING_2, "1000A", "Edward Y. Butler lives here.",
                            subject="Edward Y. Butler"))
    world.check()
    return world


def screen(out: str, command: str) -> str:
    """What the game printed for `command`, up to the next prompt."""
    return out.split(f"> {command}\r\n", 1)[1].split("\r\n> ", 1)[0]


def play_from(world: World, files: dict[str, bytes], *commands: str) -> str:
    """`play` with a card, for a game restored."""
    host = AgonHost(stdin=[*commands, "quit"], files=dict(files))
    return host.run(buildif.build(world).build(), max_cycles=50_000_000)


# --- an address, wherever a door is taken -----------------------------------------


@pytest.mark.parametrize("address", [
    "9 1000 a", "9 1000a", "1000a on level 9", "1000 a", "1000A", "level 9 1000a",
    "9   1000  A", "1000a  ON   LEVEL 9",
])
def test_every_way_of_saying_an_address_knocks_on_the_door_on_this_ring(address):
    out, _ = play(ring_world(), "west", f"knock {address}")
    assert said(out, "Lisa V. Morris lives here.")


def test_an_address_names_the_ring_it_is_on_and_not_the_one_the_mark_is_on_here():
    out, _ = play(ring_world(), "west", "knock 1000a on level 10", "knock 10 1000 a")
    assert said(screen(out, "knock 1000a on level 10"), "1000A is on Level 10, the ring.")
    assert said(screen(out, "knock 10 1000 a"), "1000A is on Level 10, the ring.")


def test_a_level_that_has_no_such_door_is_no_address():
    out, _ = play(ring_world(), "west", "knock 10 600 a", "knock 11 1000 a")
    assert said(screen(out, "knock 10 600 a"), "You do not know anybody called '10 600 A'.")
    assert said(screen(out, "knock 11 1000 a"), "You do not know anybody called '11 1000 A'.")


def test_a_level_is_compared_as_written_so_009_is_not_9():
    out, _ = play(ring_world(), "west", "knock 009 1000 a")
    assert said(out, "You do not know anybody called '009 1000 A'.")


def test_away_from_its_ring_an_address_says_where_the_door_is_and_nothing_of_who_lives_there():
    out, _ = play(ring_world(), "knock 10 1000 a", "west", "knock 10 1000 a")
    assert said(screen(out, "knock 10 1000 a"), "1000A is on Level 10, the ring.")
    assert "Butler" not in out and "Edward" not in out


@pytest.mark.parametrize("line", ["ask {} about {}", "show notice to {}", "accuse {}"])
def test_an_address_on_this_ring_is_the_door_word_for_ask_show_and_accuse(line):
    world = ring_world()
    by_mark = line.format("600a", "1030a")
    by_address = line.format("9 600 a", "1030a on level 9")
    marked, _ = play(world, "take notice", "west", by_mark)
    addressed, _ = play(world, "take notice", "west", by_address)
    assert screen(marked, by_mark) == screen(addressed, by_address)


def test_an_address_away_says_where_it_is_for_every_verb_and_spends_nothing():
    world = ring_world()
    world.rules.append(Rule(when=[(libworld.C_TURN, 5)], then=[(libworld.A_PRINT, 2, 0)]))
    commands = ("knock 10 100 b", "ask 10 100 b about 9 600 a",
                "show notice to 10 100 b", "accuse 10 100 b")
    out, _ = play(world, "take notice", "west", *commands)
    for command in commands:
        assert said(screen(out, command), "100B is on Level 10, the ring."), command
    assert "A clock ticks." not in out       # the notice and the walk were the turns
    assert "Ortiz does not deny it." not in out


def test_the_one_accusation_is_still_there_after_one_said_on_the_wrong_ring():
    out, _ = play(ring_world(), "west", "accuse 10 100 b", "east", "down", "accuse 100b")
    assert said(screen(out, "accuse 10 100 b"), "100B is on Level 10, the ring.")
    assert said(screen(out, "accuse 100b"), "Ortiz does not deny it.")


def test_an_empty_flat_by_address_is_nobody_answering():
    out, _ = play(ring_world(), "west", "knock 9 700 a", "ask 9 700 a about 9 600 a")
    assert said(screen(out, "knock 9 700 a"), "Nobody has the key.")
    assert said(screen(out, "ask 9 700 a about 9 600 a"), "Nobody answers.")


def test_wait_until_does_not_take_an_address_for_a_person():
    out, _ = play(ring_world(), "west", "wait until 9 1000 a is home")
    assert said(out, "You do not know anybody called '9 1000 A'.")


# --- GO TO an address, and what is already there -----------------------------------


def test_go_to_an_address_walks_to_its_ring():
    out, _ = play(ring_world(), "go to 10 100 b", "go to 9 1000a")
    assert said(screen(out, "go to 10 100 b"), "Level 10, the ring More doors.")
    assert said(screen(out, "go to 9 1000a"), "Level 9, the ring Doors.")


def test_go_to_an_address_with_the_level_after_it_is_the_same_walk():
    out, _ = play(ring_world(), "go to 100b on level 10")
    assert said(out, "Level 10, the ring More doors.")


def test_a_door_on_this_ring_is_no_tie_and_is_said_to_be_here():
    out, _ = play(ring_world(), "west", "go to 1000a", "go to 700a", "go to lisa morris",
                  "go to lisa v. morris's door", "go to 9 1000 a", "go to level 9, the ring")
    here = "Lisa V. Morris's door, 1000A, is here on the ring. KNOCK 1000A to call."
    for command in ("go to 1000a", "go to lisa morris", "go to lisa v. morris's door",
                    "go to 9 1000 a"):
        assert said(screen(out, command), here), command
    assert said(screen(out, "go to 700a"),
                "The door 700A is here on the ring. KNOCK 700A to call.")
    assert said(screen(out, "go to level 9, the ring"), "You are already there.")


def test_a_door_mark_on_two_rings_is_asked_back_and_a_level_answers_it():
    out, _ = play(ring_world(), "go to 1000a", "10", "up", "go to 1000a", "level 9")
    ask = "Which 1000a: Level 9, the ring or Level 10, the ring?"
    assert out.count(ask) == 2
    assert said(out.split("> 10\r\n", 1)[1], "Level 10, the ring More doors.")
    assert said(out.split("> level 9\r\n", 1)[1], "Level 9, the ring Doors.")


def six_rings() -> World:
    """Six rings with a `1000A` each, a tie lists four of them."""
    world = ring_world()
    for exit_, level in zip(("NORTH", "SOUTH", "EAST", "UP"), range(11, 15), strict=True):
        world.rooms.append(Room(f"Level {level}, the ring", f"Ring {level}.", {"DOWN": 1}))
        world.rooms[1].exits[exit_] = len(world.rooms) - 1
        world.doors.append(Door(len(world.rooms) - 1, "1000A", f"Door on {level}."))
    world.check()
    return world


def test_a_ring_a_tie_did_not_list_is_answered_by_its_level_all_the_same():
    out, _ = play(six_rings(), "go to 1000a", "13")
    assert said(out, "Which 1000a: Level 9, the ring, Level 10, the ring, Level 11, "
                     "the ring, Level 12, the ring or somewhere else?")
    assert said(out.split("> 13\r\n", 1)[1], "Level 13, the ring Ring 13.")


def test_the_room_you_stand_in_is_listed_first_when_a_name_fits_many_rooms():
    out, _ = play(ring_world(), "down", "go to ring")
    assert said(out, "Which Ring: Level 10, the ring or Level 9, the ring?")


# --- a tie is a question, and its answer is the next line -----------------------------


def test_the_line_after_a_tie_is_tried_as_its_answer():
    out, _ = play(ring_world(), "west", "knock morris", "kevin")
    assert said(out, "Which Morris: Lisa V. Morris or Kevin P. Morris?")
    assert said(out.split("> kevin\r\n", 1)[1], "Kevin P. Morris lives here.")


def test_a_command_after_a_tie_is_a_command_and_the_tie_is_forgotten():
    out, _ = play(ring_world(), "west", "knock morris", "look", "kevin")
    assert said(out.split("> kevin\r\n", 1)[1], "I do not know the word 'KEVIN'.")


def test_a_tie_is_answered_once():
    out, _ = play(ring_world(), "west", "knock morris", "zz", "kevin")
    assert said(out.split("> kevin\r\n", 1)[1], "I do not know the word 'KEVIN'.")


def test_an_answer_that_still_fits_two_is_not_an_answer():
    out, _ = play(ring_world(), "west", "knock morris", "morris")
    assert said(out.split("> morris\r\n", 1)[1], "I do not know the word 'MORRIS'.")


def test_an_answer_is_written_over_the_name_in_the_line_that_asked():
    world = ring_world()
    out, _ = play(world, "west", "ask morris about 600a", "kevin",
                  "ask 600a about morris", "lisa")
    again, _ = play(world, "west", "ask kevin morris about 600a",
                    "ask 600a about lisa morris")
    assert screen(out, "kevin") == screen(again, "ask kevin morris about 600a")
    assert screen(out, "lisa") == screen(again, "ask 600a about lisa morris")


# --- the lesson --------------------------------------------------------------------


def lesson_world(ring_lesson: bool = True) -> World:
    world = ring_world()
    world.bells = True
    world.ring_lesson = ring_lesson
    world.check()
    return world


def test_the_first_ring_is_taught_once_and_the_stair_not_at_all():
    line = libtime.RING_TEACHING
    out, _ = play(lesson_world(), "look", "west", "look", "east", "west", "go to 10 1000a",
                  "go to 9 1000a")
    assert out.count(line) == 1
    assert line not in screen(out, "look")
    assert line in out.split("> west\r\n", 1)[1].split("\r\n> ", 1)[0]


def test_the_lesson_is_said_after_the_room_and_what_is_in_it():
    out, _ = play(lesson_world(), "west")
    assert said(out, f"Level 9, the ring Doors. {libtime.RING_TEACHING}")


def test_a_world_that_does_not_teach_does_not():
    out, _ = play(lesson_world(False), "west")
    assert libtime.RING_TEACHING not in out


def test_the_lesson_is_a_bit_of_the_bells_byte_and_a_restore_does_not_repeat_it():
    assert lesson_world().overlay_bytes == lesson_world(False).overlay_bytes
    assert lesson_world().overlay_bytes == ring_world().overlay_bytes + 1
    _, first = play(lesson_world(), "west", "save")
    out = play_from(lesson_world(), first.files, "restore", "look")
    assert libtime.RING_TEACHING not in out


def test_a_restored_game_still_teaches_a_ring_it_had_not_stood_on():
    _, first = play(lesson_world(), "save")
    out = play_from(lesson_world(), first.files, "restore", "west")
    assert libtime.RING_TEACHING in out


def test_a_world_cannot_teach_the_ring_without_a_bell_or_a_door():
    world = names_world()
    world.ring_lesson = True
    with pytest.raises(ValueError, match="bells and doors"):
        world.check()


def test_help_says_it_too():
    out, _ = play(ring_world(), "help")
    assert said(out, libtime.RING_TEACHING)


# --- the reference ------------------------------------------------------------------


@pytest.mark.parametrize("typed, door", [
    ("9 1000 A", 0), ("9 1000A", 0), ("LEVEL 9 1000A", 0), ("1000A ON LEVEL 9", 0),
    ("1000A ON LEVEL 10", 5), ("10 1000 A", 5), ("10 100 B", 4), ("1000 A", 0),
    ("9 100 B", None), ("1000A", None), ("A", None), ("9", None), ("", None),
    ("1000A ON LEVEL", None), ("9 1000A ON LEVEL 10", None),
])
def test_the_reference_reads_an_address_as_the_forms_say(typed, door):
    assert ring_world().address(libnames.normalize(typed), RING_1) == door


def test_the_reference_does_not_read_an_address_for_a_name():
    count, found = ring_world().resolve("MORRIS", RING_1, (0,) * 3)
    assert count == 2 and not any(who.addr for who in found)


def test_a_possessive_door_is_the_name_before_it():
    assert libworld.phrase_of("go to Lisa V. Morris's door", 0) == "LISA V MORRIS"
    # Seven characters are a name's own `'S DOOR` only when something precedes.
    assert libworld.phrase_of("go to 's door", 0) == "S DOOR"
