"""A person's name as a noun: `accuse dana ortiz`, `knock morris`, `help`.

The parser is a word table and a name is not one of its words, so the verbs
that take a person fall through to the names the world holds - the
households on this room's doors, and `World.names` - when their own tables
miss. A whole name reaches anybody the world holds; one word only somebody
met or read about; a word that fits two is asked back; a name nobody has is
named back. Nothing is read off the card and nothing is added to the
overlay. `libworld.World.resolve` is the reference. Issue #144.
"""

from __future__ import annotations

import pytest

import buildif
import libworld
import test_testimony
from libhost import AgonHost
from libworld import Door, Name, Room, Rule, Thing, World

RING_1, LANDING, RING_2 = range(3)
F_WON, F_LOST, F_READ = 0, 1, 2


def names_world() -> World:
    """Two rings off a landing. Two Morrises on the first ring, the killer
    on the second, a notice on the landing that names her, and somebody
    with no flat at all."""
    return World(
        rooms=[Room("Level 9, the ring", "Doors.", {"EAST": LANDING}),
               Room("Level 9", "The stair.", {"WEST": RING_1, "DOWN": RING_2}),
               Room("Level 10, the ring", "More doors.", {"UP": LANDING})],
        things=[Thing("notice", "A notice naming Dana P. Ortiz.", LANDING)],
        doors=[Door(RING_1, "1000A", "Lisa V. Morris lives here.",
                    subject="Lisa V. Morris"),
               Door(RING_1, "1030A", "Kevin P. Morris lives here.",
                    subject="Kevin P. Morris"),
               Door(RING_1, "600A", "Edward Y. Butler lives here.",
                    subject="Edward Y. Butler"),
               Door(RING_1, "700A", "Nobody has the key."),
               Door(RING_2, "100B", "Dana P. Ortiz lives here.",
                    subject="Dana P. Ortiz")],
        names=[Name("Dana P. Ortiz", door=4, flags=(F_READ,)),
               Name("Lisa V. Morris", door=0, flags=(F_READ,)),
               Name("Holston Becker")],
        messages=["The deputy nods.", "The deputy sighs.", "A clock ticks."],
        rules=[Rule(when=[(libworld.C_HAVE, 0)],
                    then=[(libworld.A_SET, F_READ, 0)]),
               Rule(when=[(libworld.C_FLAG, F_WON)],
                    then=[(libworld.A_PRINT, 0, 0)]),
               Rule(when=[(libworld.C_FLAG, F_LOST)],
                    then=[(libworld.A_PRINT, 1, 0)])],
        start=LANDING, culprit="Dana P. Ortiz", won=F_WON, lost=F_LOST,
        win_text="Ortiz does not deny it.", lose_text="Wrong.",
        goal=[(libworld.C_FLAG, F_WON)])


def play(world: World, *commands: str) -> tuple[str, AgonHost]:
    host = AgonHost(stdin=[*commands, "quit"], files={})
    return host.run(buildif.build(world).build(), max_cycles=50_000_000), host


def said(out: str, phrase: str) -> bool:
    return " ".join(phrase.split()) in " ".join(out.split())


# --- a name to a door ---------------------------------------------------------------


def test_a_whole_name_knocks_on_its_door():
    out, _ = play(names_world(), "west", "knock lisa v. morris")
    assert said(out, "Lisa V. Morris lives here.")


def test_first_and_last_is_the_whole_name():
    out, _ = play(names_world(), "west", "knock Lisa Morris")
    assert said(out, "Lisa V. Morris lives here.")


def test_one_word_fits_somebody_met_on_this_ring():
    out, _ = play(names_world(), "west", "knock butler", "knock edward")
    assert out.count("Edward Y. Butler lives here.") == 2


def test_a_name_whose_door_is_elsewhere_says_where_they_live():
    out, _ = play(names_world(), "knock dana ortiz")
    assert said(out, "Dana P. Ortiz lives at 100B, Level 10, the ring.")


def test_somebody_with_no_flat_cannot_be_found_and_it_says_so():
    out, _ = play(names_world(), "knock holston becker")
    assert said(out, "Nobody can tell you where Holston Becker lives.")


def test_one_word_is_not_enough_until_a_document_names_them():
    out, _ = play(names_world(), "knock ortiz", "take notice", "knock ortiz")
    assert said(out, "There is no door marked 'ORTIZ' here.")
    assert said(out, "Dana P. Ortiz lives at 100B, Level 10, the ring.")


def test_one_word_that_fits_two_is_asked_back_and_is_not_a_turn():
    world = names_world()
    world.rules.append(Rule(when=[(libworld.C_TURN, 2)],
                            then=[(libworld.A_PRINT, 2, 0)]))
    out, _ = play(world, "west", "knock morris")
    assert said(out, "Which Morris: Lisa V. Morris or Kevin P. Morris?")
    assert "A clock ticks." not in out


def test_a_tie_past_four_people_says_there_are_more():
    world = names_world()
    world.doors += [Door(RING_1, f"{n}00B", f"Morris {n}.", subject=f"Morris {n}")
                    for n in range(1, 5)]
    out, _ = play(world, "west", "knock morris")
    assert said(out, "Which Morris: Lisa V. Morris, Kevin P. Morris, Morris 1, "
                     "Morris 2 or somebody else?")


def test_a_name_that_fits_nobody_is_named_back():
    out, _ = play(names_world(), "knock zara q. quill")
    assert said(out, "You do not know anybody called 'ZARA Q QUILL'.")


def test_a_one_word_miss_still_says_what_it_always_said():
    out, _ = play(names_world(), "west", "knock 999z", "accuse zorkmid")
    assert said(out, "There is no door marked '999Z' here.")
    assert said(out, "I do not know the word 'ZORKMID'.")


def test_the_device_ties_in_the_order_the_reference_does():
    world = names_world()
    count, found = world.resolve("morris", RING_1, (0,) * world.flags)
    expected = libworld.tie_question("morris", [w.title for w in found], count)
    out, _ = play(world, "west", "knock morris")
    assert expected == "Which Morris: Lisa V. Morris or Kevin P. Morris?"
    assert said(out, expected)


# --- the accusation ---------------------------------------------------------------


def test_accusing_a_name_at_their_door_wins_as_the_door_does():
    by_name, _ = play(names_world(), "down", "accuse dana ortiz")
    by_door, _ = play(names_world(), "down", "accuse 100b")
    assert said(by_name, "Ortiz does not deny it.")
    assert said(by_name, "The deputy nods.")
    assert by_name.replace("dana ortiz", "100b") == by_door


def test_naming_them_away_from_their_door_spends_nothing():
    out, _ = play(names_world(), "accuse dana ortiz", "down", "accuse 100b")
    assert said(out, "Dana P. Ortiz lives at 100B, Level 10, the ring.")
    assert said(out, "Ortiz does not deny it.")


def test_accusing_somebody_else_by_name_loses():
    out, _ = play(names_world(), "west", "accuse lisa morris")
    assert said(out, "Wrong.")


def test_a_name_on_an_empty_door_refuses_as_the_door_does_and_spends_nothing():
    world = names_world()
    world.names.append(Name("Jesse C. Reed", door=3))          # 700A, no key
    out, _ = play(world, "west", "accuse jesse reed", "east", "down",
                  "accuse 100b")
    assert said(out, "Nobody answers.")
    assert said(out, "Ortiz does not deny it.")


def test_a_name_on_somebody_elses_door_accuses_that_household():
    """A victim filed at the widower's flat: naming her at the door is the
    door's accusation, which is the widower's household's."""
    world = names_world()
    world.names.append(Name("Brittney T. Crawford", door=4))   # Ortiz's door
    by_name, _ = play(world, "down", "accuse brittney crawford")
    by_door, _ = play(world, "down", "accuse 100b")
    assert said(by_name, "Ortiz does not deny it.")
    assert by_name.replace("brittney crawford", "100b") == by_door


def test_a_name_after_the_accusation_is_spent_is_refused():
    out, _ = play(names_world(), "west", "accuse 1000a", "accuse lisa morris")
    assert said(out, "Wrong.")
    assert said(out, "You have made your accusation.")


def test_a_tie_or_a_miss_under_accuse_spends_nothing():
    out, _ = play(names_world(), "west", "accuse morris", "accuse zara quill",
                  "east", "down", "accuse dana ortiz")
    assert said(out, "Which Morris: Lisa V. Morris or Kevin P. Morris?")
    assert said(out, "You do not know anybody called 'ZARA QUILL'.")
    assert said(out, "Ortiz does not deny it.")


def test_the_model_takes_a_name_where_the_device_does():
    world = names_world()
    start = world.start_state()
    below = world.step(start, "down")
    assert below is not None
    assert world.step(below, "accuse dana ortiz") == world.step(below, "accuse 100b")
    assert world.step(below, "accuse ortiz") == world.step(below, "accuse 100b")
    assert world.step(start, "accuse dana ortiz") is None     # not at her door


def test_explore_does_not_grow_for_names():
    world = names_world()
    bare = names_world()
    bare.names = []
    assert len(world.explore().states) == len(bare.explore().states)


# --- asking, and helping ------------------------------------------------------------


def test_asking_a_name_is_asking_their_door():
    by_name, _ = play(names_world(), "west", "ask lisa morris about butler")
    by_door, _ = play(names_world(), "west", "ask 1000a about butler")
    assert said(by_name, buildif.MESSAGES["MSGNOANSWER"])   # no card, no answer
    assert by_name.replace("lisa morris", "1000a") == by_door


def test_a_name_after_about_that_fits_two_is_asked_back_and_is_not_a_turn():
    world = names_world()
    world.rules.append(Rule(when=[(libworld.C_TURN, 2)],
                            then=[(libworld.A_PRINT, 2, 0)]))
    out, _ = play(world, "west", "ask 600a about morris")
    assert said(out, "Which Morris: Lisa V. Morris or Kevin P. Morris?")
    assert "A clock ticks." not in out


def test_ask_without_about_is_told_the_form_and_is_not_a_turn():
    world = names_world()
    world.rules.append(Rule(when=[(libworld.C_TURN, 2)],
                            then=[(libworld.A_PRINT, 2, 0)]))
    out, _ = play(world, "west", "ask morris rice")
    assert said(out, buildif.MESSAGES["MSGASKFORM"])
    assert "A clock ticks." not in out


def test_a_non_breaking_space_is_part_of_a_word_on_both_sides():
    """The device splits on 0x20 alone, so `lisa<NBSP>morris` is one word
    that normalises to LISAMORRIS - and so does the reference."""
    typed = "knock lisa" + chr(0xA0) + "morris"
    assert libworld.phrase_of(typed, 0) == "LISAMORRIS"
    out, _ = play(names_world(), "west", typed)
    assert "Lisa V. Morris lives here." not in out
    assert "There is no door marked" in out


def test_help_lists_only_verbs_the_parser_knows_and_is_not_a_turn():
    world = names_world()
    world.rules.append(Rule(when=[(libworld.C_TURN, 1)],
                            then=[(libworld.A_PRINT, 2, 0)]))
    # Every capitalised word but the example names, ABOUT (noise), LEAVE
    # (the archive's word, not the world's) and QUIT, which `play` sends.
    manual = [line for line in buildif.MESSAGES["MSGHELP"].splitlines()
              if not line.startswith("Names:")]
    words = {w.strip(".,;:()") for line in manual for w in line.split()}
    verbs = sorted(w for w in words if w.isupper() and w.isalpha()
                   and w not in {"ABOUT", "LEAVE", "QUIT"})
    out, _ = play(world, "help", *(v.lower() for v in verbs))
    assert said(out, "KNOCK on a door, or on somebody by name.")
    assert out.index("A clock ticks.") > out.index("> " + verbs[0].lower())
    assert "I do not know the word" not in out


def walk_to(world: World, room: int) -> list[str]:
    """The moves from the start to `room`, breadth first."""
    came: dict[int, tuple[int, str] | None] = {world.start: None}
    queue = [world.start]
    while queue:
        here = queue.pop(0)
        for direction, there in world.rooms[here].exits.items():
            if there not in came:
                came[there] = (here, direction.lower())
                queue.append(there)
    path: list[str] = []
    step = came[room]
    while step is not None:
        path.insert(0, step[1])
        step = came[step[0]]
    return path


@pytest.mark.parametrize("seed, said_at_door", [
    (4, "Nobody answers."),       # the victim's flat is empty now
    (7, "One accusation is what the Pact allows"),   # at her widower's door
])
def test_the_victim_named_at_her_door_is_that_doors_accusation(seed, said_at_door):
    """From the shipped database, skipped without it. Review of #147: the
    victim's name spent the accusation where her door refused it."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))
    import cases

    try:
        world = cases.world_for_seed(seed)
    except FileNotFoundError as why:
        pytest.skip(str(why))
    victim = world.names[0]
    assert victim.door is not None
    door = world.doors[victim.door]
    path = walk_to(world, door.room)
    words = victim.title.split()
    first_last = f"{words[0]} {words[-1]}".lower()
    game = buildif.build(world).build()
    outs = []
    for accusation in (f"accuse {door.name.lower()}", f"accuse {first_last}"):
        host = AgonHost(stdin=[*path, accusation, "quit"], files={})
        outs.append(host.run(game, max_cycles=2_000_000_000).split("> accuse")[-1])
    assert said(outs[0], said_at_door)
    assert outs[0].split("\n", 1)[1] == outs[1].split("\n", 1)[1]
    state = world.start_state()
    for move in path:
        state = world.step(state, move)
    assert world.step(state, f"accuse {first_last}") \
        == world.step(state, f"accuse {door.name.lower()}")


# --- over the card: testimony and the archive's LOOKUP ---------------------------------


def witness_with_names() -> World:
    """`test_testimony`'s ring, with two Wongs a rule says have been read
    about once the badge is picked up."""
    world = test_testimony.witness_world()
    badge = next(i for i, t in enumerate(world.things) if t.name == "badge")
    world.names = [Name("Michelle U. Patterson", flags=(F_READ,)),
                   Name("Corey W. Wong", flags=(F_READ,)),
                   Name("Sarah T. Wong", flags=(F_READ,))]
    world.rules.append(Rule(when=[(libworld.C_HAVE, badge)],
                            then=[(libworld.A_SET, F_READ, 0)]))
    return world


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    return test_testimony.make_card(tmp_path_factory.mktemp("names"),
                                    witness_with_names())


def visit(card, *lines: str) -> tuple[str, AgonHost]:
    game, files, *_ = card
    host = AgonHost(stdin=[*lines, "!"], files=files)
    return host.run(game, max_cycles=2_000_000_000), host


def test_a_name_asked_about_a_name_testifies_as_the_paper_does(card):
    by_paper, _ = visit(card, "take paper3", "ask 600A about paper3")
    by_name, _ = visit(card, "ask alexander wong about corey w. wong")
    assert "'Corey W. Wong? One of mine.'" in " ".join(by_paper.split())
    assert "'Corey W. Wong? One of mine.'" in " ".join(by_name.split())


def test_a_whole_name_the_world_does_not_hold_is_the_cards_to_resolve(card):
    out, _ = visit(card, "ask 600a about dylan smith")
    assert "'Dylan R. Smith? My father.'" in " ".join(out.split())


def test_a_lookup_by_surname_is_made_whole_once_read_about(card):
    before, _ = visit(card, "east", "use", "lookup patterson")
    after, _ = visit(card, "east", "take badge", "use", "lookup patterson")
    whole, _ = visit(card, "east", "take badge", "use",
                     "lookup michelle u patterson")
    assert "No record under that name." in before
    assert "works in: Judicial" in after
    assert after.split("lookup patterson")[1] \
        == whole.split("lookup michelle u patterson")[1]


def test_a_lookup_by_one_word_that_fits_two_is_asked_back(card):
    out, _ = visit(card, "east", "take badge", "use", "lookup wong")
    assert said(out, "Which Wong: Corey W. Wong or Sarah T. Wong?")
    assert "works in" not in out


def test_the_merged_program_defines_no_label_twice(tmp_path):
    """`label` overwrites silently, and the names brought messages and
    buffers into a binary that already had a `MSGWHICH` and an `OUTBUF`."""
    import collections

    import libez80

    seen: collections.Counter[str] = collections.Counter()
    original = libez80.EZ80Builder.label

    def spy(self, name: str) -> None:
        seen[name] += 1
        original(self, name)

    libez80.EZ80Builder.label = spy
    try:
        test_testimony.make_card(tmp_path, witness_with_names())
    finally:
        libez80.EZ80Builder.label = original
    assert [name for name, n in seen.items() if n > 1] == []


# --- what it costs -------------------------------------------------------------------


def test_a_name_reads_no_card_and_a_move_still_reads_none():
    _, host = play(names_world(), "west", "knock lisa morris", "east",
                   "knock dana ortiz", "down", "accuse dana p. ortiz")
    assert host.io_bytes == 0


def test_names_cost_the_overlay_nothing():
    bare = names_world()
    bare.names = []
    assert names_world().overlay_bytes == bare.overlay_bytes
    assert names_world().stamp == bare.stamp


def test_a_name_on_a_ring_of_seventy_two_doors_costs_about_a_lookup():
    """The whole ring is tried, by first letters, and the one or two that
    fit are normalised and compared. `LOOKUP` on the card is 12,904."""
    world = names_world()
    world.doors += [Door(RING_1, f"{h}{m:02d}{r}", f"Door {h}.",
                         subject=f"Somebody {h} {m} {r}")
                    for h in range(1, 13) for m in (0, 30) for r in "BCD"][:68]
    _, door = play(world, "west", "knock 1000a")
    _, name = play(world, "west", "knock lisa morris")
    assert len([d for d in world.doors if d.room == RING_1]) == 72
    assert name.cpu.instructions - door.cpu.instructions < 20_000


# --- what an author may write -----------------------------------------------------


@pytest.mark.parametrize("change, message", [
    (lambda w: w.names.append(Name("Lisa V. Morris")), "named twice"),
    (lambda w: w.names.append(Name("Kevin Morris", door=99)), "does not exist"),
    (lambda w: w.names.append(Name("Kevin Morris", flags=(999,))), "reserves"),
    (lambda w: w.names.append(Name("..."))
     , "no letters"),
    (lambda w: w.names.extend(Name(f"Person {i}") for i in range(40)), "at most"),
])
def test_a_name_list_the_resolver_could_not_use_is_refused(change, message):
    world = names_world()
    change(world)
    with pytest.raises(ValueError, match=message):
        world.check()


def test_the_reference_matches_whole_names_first_last_and_one_word():
    assert libworld.match_name("Lisa V. Morris", "lisa v morris") == libworld.FULL
    assert libworld.match_name("Lisa V. Morris", "LISA MORRIS") == libworld.FULL
    assert libworld.match_name("Lisa V. Morris", "morris") == libworld.PART
    assert libworld.match_name("Lisa V. Morris", "lisa") == libworld.PART
    assert libworld.match_name("Lisa V. Morris", "v") == 0
    assert libworld.match_name("Lisa V. Morris", "lisa v") == 0


def test_the_name_a_command_holds_stops_at_about_and_skips_leading_noise():
    assert libworld.phrase_of("ask the lisa morris about a kevin p. morris", 0) \
        == "LISA MORRIS"
    assert libworld.phrase_of("ask lisa morris about a kevin p. morris", 1) \
        == "KEVIN P MORRIS"
    assert libworld.phrase_of("go to morris", 0) == "MORRIS"
    assert libworld.phrase_of("knock lisa a. morris", 0) == "LISA A MORRIS"
