"""Places by what they are for, motives as topics, and the victim's household.

Issue #175, parts 2, 3 and the second half of 5:

    > go to archivist           Judicial
    > go to gate                IT, where the gate log is kept - and, once the
                                log is held, the level it names
    > ask 830a about the post   'The post? It is in the Judicial file against my
                                name. We worked the same shift.' says ...
    > ask <the victim> about the night
                                <the victim> is dead; ask their household.

What matters most is what none of it may do: tell the player anything the file
they hold does not. A motive answer is fixed by whether the Judicial file ties
the person to that motive - read here off the file's own text, not off the code
that wrote it - so across every seed the killer's masked answer is an innocent's,
and nobody is named by the places.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import buildif
import libinterview
import libtravel
import libworld
from libhost import AgonHost
from libworld import World
from test_casebook import flags_for
from test_cases import _database, _grudges


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    conn = _database(tmp_path_factory.mktemp("places"))
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def ledger(tmp_path_factory):
    """A version 3 corpus, where only those with a grudge or a debt are named."""
    conn = _database(tmp_path_factory.mktemp("places-ledger"))
    _grudges(conn)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def built(db) -> list[tuple[cases.Case, World]]:
    return [(case, cases.build_world(db, case))
            for case in (cases.generate(db, seed) for seed in range(24))]


def at_door(world: World, who: int, held: set[str]) -> libworld._State:
    state = world.start_state()
    door = world.doors[world.names[who].door]
    where = tuple(libworld.CARRIED if t.name in held else t.at for t in world.things)
    return state._replace(here=door.room, where=where, flags=flags_for(world, held))


def said(world: World, who: int, held: set[str], command: str) -> str:
    reply = libinterview.reply(world, at_door(world, who, held), command)
    assert reply is not None, command
    return reply.text


def door_of(world: World, who: int) -> str:
    return world.doors[world.names[who].door].name.lower()


def file_ties(case: cases.Case, name: str, short: str) -> bool:
    """Whether the Judicial file, as the player reads it, puts `short` against
    `name`: read off the file's own words, one `name motive` clause a person."""
    text = next(c.text for c in case.clues if c.kind == cases.FILE)
    body = text.split("persons of interest: ", 1)[1]
    clause = next((c for c in re.split(r"; | - ", body) if c.startswith(name)), "")
    return short in clause


def mask(text: str, world: World) -> str:
    for name in world.names:
        text = text.replace(name.title, "NAME")
    for relation in cases.RELATION.values():
        text = text.replace(relation, "RELATION")
    return text


# --- motives as topics ----------------------------------------------------------------


def test_a_motive_is_answered_by_what_the_file_ties_to_the_person(built):
    case, world = next((c, w) for c, w in built if w.interview_words)
    short_of = dict(cases.topic_words(case))

    for who in (w for w in world.interviewed() if w):
        for word, short in short_of.items():
            text = said(world, who, {"file"}, f"ask {door_of(world, who)} about the {word}")
            theirs = file_ties(case, world.names[who].title, short)
            assert ("It is in the Judicial file against my name" in text) == theirs, text
            assert (f"{short[:1].upper()}{short[1:]}?" in text), text


def test_before_the_file_is_read_a_motive_is_a_shrug_for_everybody(built):
    case, world = next((c, w) for c, w in built if w.interview_words)
    word = case_words(case)[0]

    shrugs = {said(world, who, set(), f"ask {door_of(world, who)} about {word}")
              for who in world.interviewed() if who}

    assert {s.removesuffix(" ") for s in shrugs} == {libworld.SHRUG}


def case_words(case: cases.Case) -> list[str]:
    return [word for word, _ in cases.topic_words(case)]


def test_the_killers_masked_motive_answers_are_an_innocents(db, ledger):
    """Over many seeds and both corpora: for each (motive, tied by the file or
    not), the killer's masked answer is the answer every innocent gives, and
    which of them the file ties to a motive says nothing of who the killer is."""
    answers: dict[tuple[str, bool], dict[bool, set[str]]] = {}
    tied_killers = 0
    cases_seen = 0
    for conn, seeds in ((db, range(40)), (ledger, range(8))):
        for seed in seeds:
            try:
                case = cases.generate(conn, seed)
                world = cases.build_world(conn, case)
            except cases.Unfair:
                continue
            cases_seen += 1
            for who in (w for w in world.interviewed() if w):
                name = world.names[who].title
                for word, short in cases.topic_words(case):
                    text = said(world, who, {"file"},
                                f"ask {door_of(world, who)} about the {word}")
                    tied = file_ties(case, name, short)
                    tied_killers += tied and name == case.killer
                    answers.setdefault((short, tied), {}).setdefault(
                        name == case.killer, set()).add(mask(text, world))
    assert cases_seen >= 30
    assert tied_killers > 0
    for key, by_role in answers.items():
        # One form of words each, killer or not.
        assert len(set().union(*by_role.values())) == 1, (key, by_role)


def test_a_person_the_file_does_not_name_gets_the_neutral_line(ledger):
    case = next(case for seed in range(8) if len(
        (case := cases.generate(ledger, seed)).circle) > len(
        [s for s in case.circle if cases.motive_of(case, s)]))
    world = cases.build_world(ledger, case)
    unnamed = next(i for i, s in enumerate(case.circle, 1)
                   if cases.motive_of(case, s) is None and world.names[i].door is not None)
    word, short = cases.topic_words(case)[0]

    text = said(world, unnamed, {"file"}, f"ask {door_of(world, unnamed)} about {word}")

    assert text.startswith(f"'{short[:1].upper()}{short[1:]}? That is not in the Judicial "
                           f"file against my name.'")


def test_a_motive_asked_twice_is_answered_the_same_each_time(built):
    case, world = next((c, w) for c, w in built if w.interview_words)
    who = next(w for w in world.interviewed() if w)
    ask = f"ask {door_of(world, who)} about {case_words(case)[0]}"
    state = at_door(world, who, {"file"})

    first = libinterview.reply(world, state, ask)
    second = libinterview.reply(world, first.after, ask)

    assert first.text == second.text


def test_a_topic_word_is_never_a_thing_the_night_or_another_topic(built):
    for _, world in built:
        words = world.interview_words
        assert len(set(words)) == len(words)
        assert libworld.NIGHT_WORD not in words
        assert not {t.name.upper() for t in world.things} & set(words)


def test_a_motive_costs_the_overlay_nothing(built):
    _, world = built[0]
    bare = World(**{**world.__dict__, "interview_words": [], "roles": [],
                    "interview": [a for a in world.interview
                                  if a.who and a.ask < libworld.TOPIC]})

    assert world.overlay_bytes == bare.overlay_bytes


# --- the victim's household -----------------------------------------------------------


def test_the_victim_asked_about_the_night_says_they_are_dead(built):
    case, world = built[0]
    state = world.start_state()
    door = world.doors[world.names[0].door]
    state = state._replace(here=door.room)

    reply = libinterview.reply(world, state, f"ask {case.victim} about the night")

    assert reply is not None
    assert reply.text == f"{case.victim} is dead; ask their household."


def test_the_victim_has_nothing_to_say_but_that(built):
    for case, world in built:
        assert [a for a in world.interview if a.who == 0] == [
            libworld.Answer(0, libworld.NIGHT, f"{case.victim} is dead; ask their household.")]


# --- places by role -------------------------------------------------------------------


def room_named(world: World, name: str) -> int:
    return next(i for i, r in enumerate(world.rooms) if r.name == name)


@pytest.mark.parametrize(("word", "room"), [
    ("archive", "Judicial"), ("archivist", "Judicial"), ("quartermaster", "Supply"),
    ("deputy", "Sheriff's Office")])
def test_a_role_goes_to_the_department_that_stands_for_it(built, word, room):
    _, world = built[0]

    place = libtravel.destination(world, word, world.start, world.start_state().flags)

    assert (place.kind, place.fits) == (libtravel.ROLE, 1)
    assert place.found[0].room == room_named(world, room)


def test_the_gate_is_where_the_log_is_kept_and_then_the_level_it_names(built):
    case, world = built[0]
    held = {"log"}

    before = libtravel.destination(world, "gate", world.start, flags_for(world, set()))
    after = libtravel.destination(world, "gate", world.start, flags_for(world, held))

    assert world.rooms[before.found[0].room].name == cases.PLACES[cases.LOG]
    assert world.rooms[after.found[0].room].name == f"Level {case.victim_floor}"


def test_the_places_are_the_same_whoever_the_killer_is(built):
    """A role is a department or the log's place: nothing about the killer's
    shift, department or door moves any of them."""
    shapes = {(world.rooms[r.room].name, r.word, r.flag != libworld.NONE)
              for _, world in built for r in world.roles}
    words = {r.word for _, world in built for r in world.roles}

    assert words == {"ARCHIVE", "ARCHIVIST", "QUARTERMASTER", "DEPUTY", "GATE"}
    assert {name for name, _, _ in shapes} <= {"Judicial", "Supply", "Sheriff's Office", "IT"}


def test_asking_for_a_role_says_where_to_go_and_costs_a_turn(built):
    _, world = built[0]
    state = world.start_state()

    reply = libinterview.reply(world, state, "ask archivist about the post")

    assert reply is not None
    assert reply.text == ("No one here answers to 'ARCHIVIST'. It is a place: "
                          "GO TO ARCHIVIST.")
    assert reply.after is not None


def test_a_role_longer_than_a_word_is_asked_by_the_twelve_letters_the_parser_keeps(built):
    _, world = built[0]

    reply = libinterview.reply(world, world.start_state(), "ask quartermaster")

    assert reply is not None
    assert reply.text == ("No one here answers to 'QUARTERMASTER'. It is a place: "
                          "GO TO QUARTERMASTER.")


# --- the device -----------------------------------------------------------------------


def screens(world: World, commands: list[str]) -> list[str]:
    host = AgonHost(stdin=[*commands, "quit"], files={})
    out = host.run(buildif.build(world).build(), max_cycles=2_000_000_000)
    return [" ".join(s.split("\r\n", 1)[1].split()) for s in out.split("\r\n> ")[1:-1]]


def arrived(world: World, screen: str, room: str) -> bool:
    """Whether the screen describes `room`: its name and its description, after
    anybody passed on the way."""
    there = world.rooms[room_named(world, room)]
    return f"{there.name} {there.description}" in screen


def test_the_device_goes_to_a_role_and_asks_as_the_reference_does(built):
    case, world = next((c, w) for c, w in built if w.interview_words)
    who = next(i for i in world.interviewed() if i and world.names[i].door is not None)
    door = world.doors[world.names[who].door]
    level = libworld.ring_level(world.rooms[door.room].name)
    word = case_words(case)[0]
    commands = ["go to deputy", "go to archivist", "take file", "ask archivist",
                "ask quartermaster about the post", f"go to {level} {door.name.lower()}",
                f"ask {door.name.lower()} about the {word}",
                f"ask {door.name.lower()} about the night",
                f"ask {case.victim} about the night", "go to gate"]

    shown = screens(world, commands)

    assert arrived(world, shown[0], "Sheriff's Office")
    assert arrived(world, shown[1], "Judicial")
    assert shown[3] == libinterview.role_ask(world.role("ARCHIVIST"))
    assert shown[4] == libinterview.role_ask(world.role("QUARTERMASTER"))
    state = world.start_state()._replace(
        here=door.room, flags=flags_for(world, {"file"}),
        where=tuple(libworld.CARRIED if t.name == "file" else t.at for t in world.things))
    want = libinterview.reply(world, state, f"ask {door.name.lower()} about the {word}")
    assert want is not None
    assert shown[6].endswith(" ".join(want.text.split()))
    assert shown[8] == f"{case.victim} is dead; ask their household."
    assert arrived(world, shown[9], cases.PLACES[cases.LOG])   # the log is not held: IT


def test_the_device_goes_to_the_level_the_log_names_once_it_is_held(built):
    case, world = built[0]

    shown = screens(world, ["go to gate", "take log", "go to gate"])

    assert arrived(world, shown[0], cases.PLACES[cases.LOG])
    assert arrived(world, shown[2], f"Level {case.victim_floor}")


def test_the_device_completes_a_role_and_a_motive_as_the_reference_does(built):
    from libcomplete import Editor, Scene

    case, world = next((c, w) for c, w in built if w.interview_words)
    verbs = {word for word, _ in buildif._words(world)[0]}
    here = world.start
    scene = Scene(here, flags_for(world, set()), tuple(t.at for t in world.things))
    scene_read = Scene(here, flags_for(world, {"file"}), tuple(t.at for t in world.things))

    assert Editor(world, scene, verbs).key("\t") == ""      # nothing typed
    editor = Editor(world, scene, verbs)
    for key in "go to arch":
        editor.key(key)
    assert editor.tab() == "iv"                       # ARCHIVE and ARCHIVIST share ARCHIV
    asked = Editor(world, scene_read, verbs)
    for key in f"ask 1a about {case_words(case)[0][:2]}":
        asked.key(key)
    assert asked.tab() == case_words(case)[0][2:].lower() + " "
    unread = Editor(world, scene, verbs)
    for key in f"ask 1a about {case_words(case)[0][:2]}":
        unread.key(key)
    assert unread.tab() == ""
