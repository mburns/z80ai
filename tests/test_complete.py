"""Tab, `?`, "Did you mean" and `HELP <verb>`: the line editor that helps (#164).

Four properties, each held from outside:

- **fair play** - nothing offered is a name the player does not know. A
  candidate is a door mark or household on this ring, a name met or read
  about (`World.knows`), a place `GO TO` resolves, or something carried or
  lying here. Checked for every set of documents a player could hold in all
  three lie shapes, and the offering never reads who the culprit is;
- **the device is the reference** - `libcomplete.Editor` takes the same keys
  as `READ_INPUT` and must print the same characters and leave the same
  line, on random worlds nobody wrote, in random states, under random keys;
- **everything offered is accepted** - a completed door, name or place is
  one the game then resolves, not one it declines;
- **none of it is a turn**, and none of it is in the overlay.

The device is driven the way a keyboard drives it: a Tab is the byte 9, up
the byte 11, and `AGON_PEEK` notes the line the editor holds without
sending anything. `case7.txt` is still the transcript the shipped test
pins, because scripted input never presses Tab.
"""

from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import buildif
import libagonio
import libcomplete
import libworld
from libcomplete import Editor, Scene
from libez80 import EZ80Builder
from libhost import AGON_HALT, AGON_PEEK, AGON_TAB_KEY, AGON_UP_KEY, AgonHost
from libworld import CARRIED, NONE, Door, Name, Person, Role, Room, Rule, Thing, World
from test_casebook import SHAPES, db, flags_for, held_flags, shapes  # noqa: F401

TAB, UP = AGON_TAB_KEY, AGON_UP_KEY

RING, LANDING, OFFICE = range(3)
F_NOTICE, F_FILE = 2, 3


# --- a small world to type at -------------------------------------------------------


def small_world() -> World:
    """A ring of four doors, a landing, and an office with two papers; and
    three names, two of them read about by taking a paper."""
    world = World(
        rooms=[Room("Level 9, the ring", "Doors.", {"EAST": LANDING}),
               Room("Level 9", "The stair.", {"WEST": RING, "DOWN": OFFICE}),
               Room("Records Office", "Shelves.", {"UP": LANDING})],
        things=[Thing("notice", "A death notice.", OFFICE), Thing("file", "A file.", OFFICE),
                Thing("token", "A token.", LANDING)],
        doors=[Door(RING, "600A", "Door 600A.", subject="Lisa V. Morris"),
               Door(RING, "600B", "Door 600B.", subject="Lisa X. Green"),
               Door(RING, "601A", "Door 601A.", subject="Kevin P. Morris"),
               Door(RING, "700A", "Door 700A.")],
        names=[Name("Brittney T. Crawford", flags=(F_NOTICE,)),
               Name("Lisa V. Morris", door=0, flags=(F_FILE,)),
               Name("Richard T. Green", flags=(F_FILE,))],
        rules=[Rule(when=[(libworld.C_HAVE, 0)], then=[(libworld.A_SET, F_NOTICE, 0)]),
               Rule(when=[(libworld.C_HAVE, 1)], then=[(libworld.A_SET, F_FILE, 0)])],
        start=LANDING)
    world.check()
    return world


def typed(world: World, setup: list[str], keys: str) -> tuple[str, str]:
    """Play `setup` lines, then type `keys` and stop with the line half
    typed: what the screen was sent since, and what the editor holds."""
    built = buildif.build(world)
    host = AgonHost(stdin=[*setup, AGON_PEEK + keys + AGON_PEEK + AGON_HALT], files={})
    host.peek = (built.labels["INPBUF"], built.labels["INPLEN"])
    host.run(built.build(), max_cycles=400_000_000)
    (_, start), (line, end) = host.peeks
    return "".join(host.output[start:end]), line


def said(world: World, *lines: str) -> str:
    """What the game printed for `lines`, which end in `quit`."""
    host = AgonHost(stdin=[*lines, "quit"], files={})
    return host.run(buildif.build(world).build(), max_cycles=400_000_000)


# --- Tab, by what the player has been told ------------------------------------------


def test_tab_finishes_the_only_verb_that_begins_so_and_leaves_a_space():
    _, line = typed(small_world(), [], "inv" + TAB)

    assert line == "inventory "


def test_tab_finishes_the_clock_verbs_the_game_has():
    _, time = typed(small_world(), [], "tim" + TAB)
    _, wait = typed(small_world(), [], "wa" + TAB)

    assert (time, wait) == ("time ", "wait ")


def test_tab_fills_in_the_case_the_line_was_begun_in():
    _, lower = typed(small_world(), [], "inv" + TAB)
    _, upper = typed(small_world(), [], "INV" + TAB)

    assert (lower, upper) == ("inventory ", "INVENTORY ")


def test_several_matches_fill_what_they_share_and_a_second_tab_lists_them():
    world = small_world()

    screen, line = typed(world, ["west"], "knock 60" + TAB)
    assert (screen, line) == ("knock 60", "knock 60")

    screen, line = typed(world, ["west"], "knock 60" + TAB + TAB)
    assert screen == "knock 60\r\n600A  600B  601A\r\n> knock 60"
    assert line == "knock 60"

    screen, line = typed(world, ["west"], "knock 600" + TAB)
    assert (screen, line) == ("knock 600", "knock 600")


def test_a_list_wraps_before_the_margin_and_stops_at_twenty():
    doors = [Door(RING, f"{n}A", "Door.") for n in range(100, 140)]
    world = World(rooms=[Room("Ring", "Doors.")], things=[], doors=doors)
    world.check()

    screen, _ = typed(world, [], "knock " + TAB + TAB)

    assert screen.split("\r\n")[1:-1] == [
        "100A  101A  102A  103A  104A  105A  106A  107A  108A  109A  110A  111A  112A",
        "113A  114A  115A  116A  117A  118A  119A  ..."]


def test_before_a_document_names_them_a_tab_after_accuse_does_not_offer_the_name():
    world = small_world()

    _, before = typed(world, ["west"], "accuse brit" + TAB)
    _, after = typed(world, ["down", "take notice", "up", "west"], "accuse brit" + TAB)

    assert before == "accuse brit"
    assert after == "accuse brittney t. crawford "


def test_a_household_on_the_door_is_known_without_a_document():
    _, line = typed(small_world(), ["west"], "knock kev" + TAB)

    assert line == "knock kevin p. morris "


def test_a_name_whose_door_is_here_is_offered_once_not_as_door_and_as_name():
    world = small_world()

    # Counted twice, her title would be two matches and take no trailing space.
    _, line = typed(world, ["down", "take file", "up", "west"], "knock lisa v" + TAB)

    assert line == "knock lisa v. morris "


def test_after_a_separator_the_phrase_begins_again():
    world = small_world()

    _, line = typed(world, ["west"], "ask 600a about kev" + TAB)

    assert line == "ask 600a about kevin p. morris "


def test_go_to_completes_a_place_and_show_completes_only_what_is_carried():
    world = small_world()

    _, place = typed(world, [], "go to rec" + TAB)
    _, none = typed(world, [], "drop fi" + TAB)
    _, held = typed(world, ["down", "take file"], "drop fi" + TAB)

    assert (place, none, held) == ("go to records office ", "drop fi", "drop file ")


def test_go_to_offers_the_marks_on_this_ring_and_none_from_the_stair():
    world = small_world()

    _, on_the_ring = typed(world, ["west"], "go to 70" + TAB)
    _, on_the_stair = typed(world, [], "go to 70" + TAB)
    listed, _ = typed(world, ["west"], "go to 60" + TAB + TAB)

    assert on_the_ring == "go to 700a "
    assert on_the_stair == "go to 70"
    assert "600a" in listed.lower() and "601a" in listed.lower()


def test_take_completes_what_is_lying_here_and_not_what_is_elsewhere():
    world = small_world()

    _, landing = typed(world, [], "take " + TAB)
    _, office = typed(world, ["down"], "take no" + TAB)

    assert landing == "take token "
    assert office == "take notice "


def test_a_verb_that_takes_nothing_does_nothing_on_tab():
    screen, line = typed(small_world(), [], "notes " + TAB + TAB)

    assert (screen, line) == ("notes ", "notes ")


def test_up_arrow_wipes_what_was_typed_and_brings_back_the_last_line_sent():
    screen, line = typed(small_world(), ["take token"], "dro" + UP)

    assert line == "take token"
    assert screen == "dro" + "\b \b" * 3 + "take token"


def test_up_arrow_with_nothing_sent_does_nothing():
    screen, line = typed(small_world(), [], "dro" + UP)

    assert (screen, line) == ("dro", "dro")


def test_the_line_stops_at_sixty_characters_whatever_tab_would_add():
    world = small_world()

    _, shared = typed(world, ["west"], "knock" + " " * 53 + "6" + TAB)
    _, only = typed(world, ["west"], "knock" + " " * 54 + "7" + TAB)

    assert len(shared) == 60 and shared.endswith("60")      # one of the two it shares
    assert only == "knock" + " " * 54 + "7"                  # a sixtieth, and no more


# --- the question mark, the near miss, and the manual --------------------------------


def test_what_lists_what_is_here_carried_and_beside_the_doors():
    out = said(small_world(), "down", "take file", "what")

    assert "You can see: notice" in out
    assert "You carry: file" in out
    assert "Doors here:" not in out


def test_what_on_the_ring_lists_the_doors_and_the_households_beside_them():
    out = said(small_world(), "west", "what", "?")

    assert out.count("Doors here: 600A  600B  601A  700A") == 2
    assert out.count("People here: Lisa V. Morris  Lisa X. Green  Kevin P. Morris") == 2


def test_what_and_a_question_mark_are_not_a_turn_and_save_the_same_game():
    world = small_world()
    plain = AgonHost(stdin=["west", "save 1", "quit"], files={})
    plain.run(buildif.build(world).build(), max_cycles=50_000_000)
    asked = AgonHost(stdin=["west", "what", "?", "save 1", "quit"], files={})
    asked.run(buildif.build(world).build(), max_cycles=50_000_000)

    assert asked.files["SILO1.SAV"] == plain.files["SILO1.SAV"]


@pytest.mark.parametrize("typo, verb", [("dwon", "DOWN"), ("kncok", "KNOCK"),
                                        ("inventroy", "INVENTORY"), ("ak", "ASK"),
                                        ("acuse", "ACCUSE")])
def test_a_verb_a_letter_or_two_off_is_named_back(typo, verb):
    out = said(small_world(), typo)

    assert f"I do not know the word '{typo.upper()}'.\r\nDid you mean {verb}?" in out


def test_a_word_far_from_every_verb_is_named_back_and_nothing_more():
    out = said(small_world(), "zorkmid")

    assert "I do not know the word 'ZORKMID'." in out
    assert "Did you mean" not in out


def test_did_you_mean_is_not_a_turn_and_a_word_nobody_is_near_is():
    world = small_world()
    base = AgonHost(stdin=["save 1", "quit"], files={})
    base.run(buildif.build(world).build(), max_cycles=50_000_000)
    near = AgonHost(stdin=["dwon", "save 1", "quit"], files={})
    near.run(buildif.build(world).build(), max_cycles=50_000_000)
    far = AgonHost(stdin=["zorkmid", "save 1", "quit"], files={})
    far.run(buildif.build(world).build(), max_cycles=50_000_000)

    assert near.files["SILO1.SAV"] == base.files["SILO1.SAV"]
    assert far.files["SILO1.SAV"] != base.files["SILO1.SAV"]


def test_help_and_a_verb_says_its_forms_with_an_example_from_this_world():
    out = said(small_world(), "help knock")

    assert ("KNOCK on a door here, or on somebody by name; a door elsewhere is "
            "named by its address, as 47 430A. Example: KNOCK 9000A") in " ".join(out.split())


def test_help_with_no_verb_or_a_word_that_is_none_is_the_manual():
    out = said(small_world(), "help", "help frobnicate")

    assert out.count("Moving: NORTH SOUTH EAST WEST UP DOWN") == 2


def test_every_verb_the_game_offers_has_a_help_text_of_its_own():
    world = small_world()
    verbs = libcomplete.verbs({w for w, _ in buildif._words(world)[0]})
    out = said(world, *(f"help {v.lower()}" for v in verbs))

    assert out.count("Moving: NORTH SOUTH EAST WEST UP DOWN") == 0
    assert out.count("Example: ") == len(verbs)


@pytest.mark.parametrize("shape", SHAPES)
def test_help_for_every_verb_names_no_door_or_document_of_a_real_case(shapes, shape):  # noqa: F811
    _, world = shapes[shape]
    verbs = libcomplete.verbs({w for w, _ in buildif._words(world)[0]})
    out = said(world, *(f"help {v.lower()}" for v in verbs))
    labels = [d.name for d in world.doors] + [t.name for t in world.things]
    named = [name for name in labels if name in out]

    assert out.count("Example: ") == len(verbs)
    assert "Example: KNOCK 9000A" in out
    assert named == []


# --- everything offered is accepted -------------------------------------------------


REFUSED = ("I do not know", "There is no door marked", "You do not know anybody")


def test_every_door_household_and_name_offered_after_knock_is_one_the_game_answers():
    world = small_world()
    state = ["down", "take notice", "take file", "up", "west"]
    scene = Scene(RING, tuple(1 if f in (F_NOTICE, F_FILE) else 0 for f in range(world.flags)),
                  (OFFICE, OFFICE, LANDING))
    verbs = {w for w, _ in buildif._words(world)[0]}
    offered = libcomplete.matches(world, scene, libcomplete.NAME_SOURCES, "", verbs)

    out = said(world, *state, *(f"knock {c.lower()}" for c in offered))

    assert len(offered) >= 8
    assert not any(bad in out for bad in REFUSED), out


def test_every_place_offered_after_go_to_is_one_the_game_goes_to():
    world = small_world()
    verbs = {w for w, _ in buildif._words(world)[0]}
    scene = Scene(LANDING, (0,) * world.flags, (OFFICE, OFFICE, LANDING))
    places = libcomplete.matches(world, scene, (libcomplete.PLACE,), "", verbs)

    out = said(world, *(f"go to {p.lower()}" for p in places))

    assert not any(bad in out for bad in REFUSED), out


# --- fair play: nothing offered is unknown ------------------------------------------


def written(world: World, held: set[str]) -> set[str]:
    """Every name the documents held say, read off their own words rather than
    off the flags that are meant to track them."""
    pages = " ".join(t.description for t in world.things if t.name in held)
    return {n.title for n in world.names if n.title in pages}


def beside(world: World, here: int) -> set[str]:
    """Whom the player has met standing in `here` (#144): the households whose
    names are written beside its doors, and anybody the world holds with a door
    in it - which is what "met" means on a ring."""
    return ({d.subject for d in world.doors if d.room == here and d.subject}
            | {n.title for n in world.names
               if n.door is not None and world.doors[n.door].room == here})


def rooms_with_doors(world: World) -> list[int]:
    return sorted({d.room for d in world.doors})


def held_sets(world: World):
    papers = sorted(held_flags(world))
    for count in range(len(papers) + 1):
        yield from map(set, itertools.combinations(papers, count))


@pytest.mark.parametrize("shape", SHAPES)
def test_for_every_set_of_documents_held_every_name_offered_is_written_there_or_by_a_door(
        shapes, shape):  # noqa: F811
    _, world = shapes[shape]
    verbs = {w for w, _ in buildif._words(world)[0]}
    ring = rooms_with_doors(world)[0]
    sources = (libcomplete.NAMES, libcomplete.HOUSE, libcomplete.PEOPLE)
    where = (0,) * len(world.things)

    for held in held_sets(world):
        for here in (world.start, ring):
            scene = Scene(here, flags_for(world, held), where)

            offered = set(libcomplete.matches(world, scene, sources, "", verbs))

            assert offered <= written(world, held) | beside(world, here), (held, here)


@pytest.mark.parametrize("shape", SHAPES)
def test_away_from_a_door_exactly_the_names_the_documents_held_say_are_offered(
        shapes, shape):  # noqa: F811
    _, world = shapes[shape]
    verbs = {w for w, _ in buildif._words(world)[0]}

    for held in held_sets(world):
        scene = Scene(world.start, flags_for(world, held), (0,) * len(world.things))

        offered = set(libcomplete.matches(world, scene, (libcomplete.NAMES,), "", verbs))

        assert offered == written(world, held), held


@pytest.mark.parametrize("shape", SHAPES)
def test_with_nothing_held_a_tab_after_accuse_offers_nobody_who_is_not_at_a_door(
        shapes, shape):  # noqa: F811
    case, world = shapes[shape]
    verbs = {w for w, _ in buildif._words(world)[0]}
    scene = Scene(world.start, flags_for(world, set()), (0,) * len(world.things))
    sources = (*libcomplete.NAME_SOURCES, libcomplete.PEOPLE)

    assert libcomplete.matches(world, scene, sources, "", verbs) == []
    assert {s.name for s in case.circle}.isdisjoint(
        libcomplete.matches(world, scene, sources, "", verbs))


@pytest.mark.parametrize("shape", SHAPES)
def test_the_circle_is_not_listed_before_the_judicial_file_unless_other_papers_name_them(
        shapes, shape):  # noqa: F811
    case, world = shapes[shape]
    verbs = {w for w, _ in buildif._words(world)[0]}
    circle = {s.name for s in case.circle}
    others = {p for p in held_flags(world) if p != "file"}

    for held in (set(c) for n in range(len(others) + 1)
                 for c in itertools.combinations(sorted(others), n)):
        scene = Scene(world.start, flags_for(world, held), (0,) * len(world.things))

        offered = set(libcomplete.matches(world, scene, (libcomplete.NAMES,), "", verbs))

        assert offered & circle == written(world, held) & circle, held


@pytest.mark.parametrize("shape", SHAPES)
def test_the_killer_is_offered_exactly_when_an_innocent_is_by_the_same_rule(
        shapes, shape):  # noqa: F811
    case, world = shapes[shape]
    verbs = {w for w, _ in buildif._words(world)[0]}
    ring = rooms_with_doors(world)[0]
    innocent = next(s.name for s in case.circle if s.name != case.killer)
    was = world.culprit

    try:
        for held in held_sets(world):
            scene = Scene(ring, flags_for(world, held), (0,) * len(world.things))
            sources = (libcomplete.NAMES, libcomplete.HOUSE)
            offered = libcomplete.matches(world, scene, sources, "", verbs)
            world.culprit = innocent                 # who did it is nothing to a Tab
            swapped = libcomplete.matches(world, scene, sources, "", verbs)
            world.culprit = was

            assert offered == swapped
            for name in world.names:
                assert (name.title in offered) == (
                    name.title in written(world, held) | beside(world, ring)), (held, name)
    finally:
        world.culprit = was


def test_the_device_offers_the_same_on_a_real_case_for_random_documents_held(shapes):  # noqa: F811
    _, world = shapes["duty list"]
    rig = Rig(world)
    r = random.Random(7)
    papers = sorted(held_flags(world))
    ring = rooms_with_doors(world)[0]
    jobs = []
    for _ in range(18):
        held = {p for p in papers if r.random() < 0.5}
        scene = Scene(ring, flags_for(world, held), (0,) * len(world.things))
        jobs.append((scene, r.choice(["accuse ", "knock l", "ask 600a about "]) + TAB + TAB))

    rig.check(jobs)


# --- the device is the reference -----------------------------------------------------


class Rig:
    """A world built once, and a way to put the player in any state and type."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.builder = buildif.build(world)
        self.game = self.builder.build()
        self.verbs = {w for w, _ in buildif._words(world)[0]}
        host = AgonHost(stdin=["save 1", "quit"], files={})
        host.run(self.game, max_cycles=50_000_000)
        self.blank = host.files["SILO1.SAV"]

    def offset(self, label: str) -> int:
        """Where an overlay byte is in a save file: past the four of header."""
        return 4 + self.builder.labels[label] - self.builder.labels["HERE"]

    def save(self, scene: Scene) -> bytes:
        data = bytearray(self.blank)
        data[self.offset("HERE")] = scene.here
        for label, values in (("WHERE", scene.where), ("FLAGS", scene.flags),
                              ("PWHERE", scene.pwhere)):
            start = self.offset(label)
            data[start:start + len(values)] = bytes(values)
        return bytes(data)

    def run(self, jobs: list[tuple[Scene, str]]) -> list[tuple[str, str]]:
        """(screen, line) for each (scene, keys), a game per nine."""
        done: list[tuple[str, str]] = []
        for start in range(0, len(jobs), 9):
            batch = jobs[start:start + 9]
            files = {f"SILO{i + 1}.SAV": self.save(scene) for i, (scene, _) in enumerate(batch)}
            stdin = []
            for i, (_, keys) in enumerate(batch):
                stdin += [f"restore {i + 1}", AGON_PEEK + keys + AGON_PEEK + "\b" * 70]
            host = AgonHost(stdin=[*stdin, "quit"], files=files)
            host.peek = (self.builder.labels["INPBUF"], self.builder.labels["INPLEN"])
            host.run(self.game, max_cycles=1_000_000_000)
            assert len(host.peeks) == 2 * len(batch), "".join(host.output)[-300:]
            for i in range(len(batch)):
                (_, was), (line, now) = host.peeks[2 * i], host.peeks[2 * i + 1]
                done.append(("".join(host.output[was:now]), line))
        return done

    def check(self, jobs: list[tuple[Scene, str]]) -> None:
        """The device against the reference for every job: the same
        characters on the screen and the same line, and the up arrow brings
        back the `restore` that put the player there."""
        got = self.run(jobs)
        for index, ((scene, keys), (screen, line)) in enumerate(zip(jobs, got, strict=True)):
            editor = Editor(self.world, scene, self.verbs)
            editor.last = f"restore {index % 9 + 1}"
            want = "".join(editor.key(k) for k in keys)

            assert (screen, line) == (want, editor.line), (scene, keys)


FIRST = ["Lisa", "Lis", "Ann", "Anne", "Kevin", "Mary-Jane", "Zoë", "Sean", "Dana"]
LAST = ["Morris", "Morrison", "Lee", "O'Brien", "Ortiz", "Ann", "Kevin", "Smith"]
PAPERS = ["notice", "roster", "file", "log", "note1", "note2", "key"]
PLACES = ["Level 1", "Level 10", "Level 107", "Cafeteria", "Clinic", "Cistern", "Level 9, the ring"]
ROLE_WORDS = ["ARCHIVE", "ARCHIVIST", "QUARTERMASTER", "DEPUTY", "GATE"]
MOTIVE_WORDS = ["POST", "WATER", "FLAT", "VOTE", "SECOND", "POSTAL"]
VERB_TYPOS = ["kn","know", "ac", "go", "go to", "ta", "tak", "dr", "ex", "x", "sho", "show",
              "as", "ask", "talk", "he", "help", "us", "co", "con", "i", "w", "wh", "?"]


def title(r: random.Random) -> str:
    if r.random() < .1:
        return f"{r.choice(FIRST)} {r.choice(LAST)}"
    return f"{r.choice(FIRST)} {r.choice('AVPKL')}{r.choice(['.', ''])} {r.choice(LAST)}"


def random_world(r: random.Random) -> World:
    """Rings of households whose titles collide on first names and surnames,
    names with doors and flags, papers in rooms and in the hand, and a person
    or two - and the rest of a world only as much as a Tab can see."""
    rooms = [Room("Level 9, the ring", "Doors.", {"EAST": 1}),
             Room("Level 9", "The stair.", {"WEST": 0, "DOWN": 2}),
             Room("Level 10, the ring", "More.", {"UP": 1}),
             Room(r.choice(PLACES), "A room.", {"UP": 1}),
             Room(r.choice(PLACES), "Another.", {"UP": 1})]
    doors = [Door(room, f"{room}{r.choice('0123')}{'ABCDEFGH'[i % 8]}{i % 3}", "Door.",
                  subject=title(r) if r.random() < .8 else None)
             for room, count in ((0, r.randint(0, 14)), (2, r.randint(0, 9)))
             for i in range(count)]
    seen: set[str] = set()
    names: list[Name] = []
    for _ in range(r.randint(0, 8)):
        held = [d.subject for d in doors if d.subject]
        t = r.choice([*held, title(r)]) if held and r.random() < .5 else title(r)
        if t.upper() not in seen:
            seen.add(t.upper())
            names.append(Name(t, door=r.choice([None, *range(len(doors))]) if doors else None,
                              flags=tuple(r.sample(range(6), r.randint(0, 2)))))
    things = [Thing(w, "A paper.", r.choice([0, 1, 2, 3, CARRIED]))
              for w in r.sample(PAPERS, r.randint(0, 5))]
    people = [Person(w, "Standing.", r.randrange(5), "Nothing.")
              for w in r.sample(["deputy", "clerk", "porter"], r.randint(0, 2))]
    # Places by their work, and the motives a file names: the words a Tab offers
    # after `GO TO`, and after `ABOUT` once the flag that reads the file is set.
    roles = [Role(w, r.randrange(5), *r.choice([(NONE, NONE), (r.randrange(8), r.randrange(5))]))
             for w in r.sample(ROLE_WORDS, r.randint(0, 3))]
    words = r.sample(MOTIVE_WORDS, r.randint(0, 3))
    world = World(rooms=rooms, things=things, doors=doors, names=names, people=people,
                  roles=roles, interview_words=words,
                  known_by=r.randrange(8) if words and r.random() < .8 else None,
                  flags=8, start=1)
    world.check()
    return world


def random_scene(r: random.Random, world: World) -> Scene:
    return Scene(r.choice([0, 0, 2, 2, 1, 3, 4]),
                 tuple(int(r.random() < .5) for _ in range(world.flags)),
                 tuple(r.choice([0, 1, 2, 3, 4, CARRIED]) for _ in world.things),
                 tuple(r.randrange(5) for _ in world.people))


#: The verbs that take something, and so the ones a Tab has most to say after.
TAKING = ["knock", "accuse", "ask", "talk", "go to", "go", "take", "get", "drop", "examine",
          "x", "read", "use", "consult", "help"]


def random_keys(r: random.Random, world: World, scene: Scene) -> str:
    """What a player does with a Tab. Most of the time a verb that takes
    something, maybe a separator, part of something that exists - or of
    something that does not - and a Tab or two; the rest of the time anything:
    a typo, a backspace, the up arrow, a space, a control code."""
    pool = ([d.name for d in world.doors] + [d.subject or "x" for d in world.doors]
            + [n.title for n in world.names] + [t.name for t in world.things]
            + [room.name for room in world.rooms] + [p.name for p in world.people]
            + [r.word for r in world.roles] + world.interview_words
            + ["night", *libcomplete.VERBS])
    if r.random() < .6:
        keys = r.choice(TAKING)
        if keys in ("ask", "talk") or r.random() < .2:
            keys += " " + r.choice(pool)[:r.randint(1, 5)]
            keys += " " + r.choice(["about", "to", "the about", "ABOUT"])
        keys += " " + r.choice(pool)[:r.randint(0, 9)] + TAB * r.choice([1, 2, 2, 3])
    else:
        keys = r.choice([*VERB_TYPOS, *(v.lower() for v in libcomplete.VERBS)])
    for _ in range(r.randint(0, 6)):
        step = r.random()
        if step < .3:
            keys += " " + r.choice(pool)[:r.randint(0, 12)]
        elif step < .4:
            keys += " " + r.choice(["about", "to", "the", "ABOUT", "To", "a"])
        elif step < .7:
            keys += TAB * r.randint(1, 2)
        elif step < .78:
            keys += "\b" * r.randint(1, 4)
        elif step < .83:
            keys += UP
        elif step < .9:
            keys += " " * r.randint(1, 2)
        else:
            keys += r.choice("xQz9.-' \x01\x7f")
    if r.random() < .3:
        keys = keys.upper()
    return keys


def fuzz(seed: int, worlds: int = 3, jobs: int = 27) -> None:
    r = random.Random(seed)
    for _ in range(worlds):
        world = random_world(r)
        scenes = [random_scene(r, world) for _ in range(jobs)]
        Rig(world).check([(scene, random_keys(r, world, scene)) for scene in scenes])


@pytest.mark.parametrize("seed", range(4))
def test_the_device_edits_a_line_as_the_reference_does_on_random_worlds(seed):
    fuzz(seed)


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(100, 120))
def test_the_device_edits_a_line_as_the_reference_does_on_a_long_run_of_worlds(seed):
    fuzz(seed, worlds=6, jobs=54)


def test_the_device_edits_a_line_as_the_reference_does_on_a_real_case(shapes):  # noqa: F811
    _, world = shapes["rota"]
    rig = Rig(world)
    r = random.Random(11)
    ring = rooms_with_doors(world)[0]
    jobs = []
    for _ in range(27):
        scene = Scene(r.choice([ring, world.start, r.randrange(len(world.rooms))]),
                      tuple(int(r.random() < .5) for _ in range(world.flags)),
                      tuple(r.choice([0, CARRIED]) for _ in world.things))
        jobs.append((scene, random_keys(r, world, scene)))

    rig.check(jobs)


@pytest.mark.parametrize("word", ["dwon", "kncok", "knok", "inventroy", "xyzzy", "ak", "go",
                                  "zorkmid", "restor", "sav", "notess", "suspect", "lok",
                                  "a", "qq", "wat", "hlep", "examin", "examinee"])
def test_a_near_miss_is_the_verb_the_reference_names(word):
    world = small_world()
    verbs = {w for w, _ in buildif._words(world)[0]}
    near = libcomplete.did_you_mean(word, verbs)

    out = said(world, word)

    if near is None or word.upper() in verbs:
        assert "Did you mean" not in out
    else:
        assert f"Did you mean {near}?" in out


# --- the reference itself -----------------------------------------------------------


@pytest.mark.parametrize("a, b, d", [("DOWN", "DOWN", 0), ("DWON", "DOWN", 1),
                                     ("KNCOK", "KNOCK", 1), ("KNOK", "KNOCK", 1),
                                     ("ASK", "TASK", 1), ("DWON", "DROP", 2), ("", "UP", 2),
                                     ("ABC", "XYZ", 3)])
def test_a_letter_inserted_deleted_changed_or_two_swapped_is_a_distance_of_one(a, b, d):
    assert libcomplete.distance(a, b) == d


def test_a_short_word_is_forgiven_a_letter_and_a_longer_one_two():
    verbs = {"KNOCK", "GO", "UP", "DOWN"}

    assert libcomplete.did_you_mean("GOO", verbs) == "GO"
    assert libcomplete.did_you_mean("KNK", verbs) is None
    assert libcomplete.did_you_mean("DWNO", verbs) == "DOWN"
    assert libcomplete.did_you_mean("KNOOOK", verbs) == "KNOCK"
    assert libcomplete.did_you_mean("KNOOOOK", verbs) is None


def test_the_phrase_begins_after_the_last_separator_and_after_leading_noise():
    world = small_world()
    verbs = {w for w, _ in buildif._words(world)[0]}

    def phrase(line: str) -> str | None:
        found = libcomplete.parse(world, verbs, line)
        return None if found is None else found[1]

    assert phrase("ask the l") == "l"
    assert phrase("ask 600a about the n") == "n"
    assert phrase("ask 600a about lisa v") == "lisa v"
    assert phrase("knock lisa the ") == "lisa the "
    assert phrase("go to ") == ""
    assert phrase("notes ") is None
    assert phrase("") == ""


def test_a_world_without_doors_names_things_or_people_leaves_those_sources_out():
    world = World(rooms=[Room("Only", "Room.")], things=[])
    world.check()
    verbs = {w for w, _ in buildif._words(world)[0]}

    sources = {s for _, before, after in libcomplete.contexts(world, verbs)
               for s in (*before, *after)}

    assert sources == {libcomplete.PLACE, libcomplete.VERB}


# --- the editor and the host ---------------------------------------------------------


def test_the_console_without_completion_has_no_dependence_on_it():
    b = EZ80Builder()
    libagonio.emit_console(b, 60)
    for name in ("INPBUF", "INPLEN", "WRAPCOL"):
        b.label(name)
        b.db(0)

    assert "CP_COMPLETE" not in b.labels and len(b.build()) > 0


def test_a_halt_key_stops_a_run_with_the_line_half_typed():
    built = buildif.build(small_world())
    host = AgonHost(stdin=["look", "tak" + AGON_HALT + "e token"], files={})
    host.run(built.build(), max_cycles=50_000_000)

    assert host.finished
    assert bytes(host.cpu.mem[built.labels["INPBUF"]:built.labels["INPBUF"] + 3]) == b"tak"


def test_a_tab_on_the_oracles_own_terminal_is_not_a_world_word():
    """In the merged build the screen's words are the archive's: ATTERM set,
    Tab does nothing, and the line is as typed."""
    built = buildif.build(small_world())
    labels = built.labels
    game = bytearray(built.build())
    game[labels["ATTERM"] - built.org] = 1          # the player is at the screen
    host = AgonHost(stdin=[AGON_PEEK + "inv" + TAB + AGON_PEEK + AGON_HALT], files={})
    host.peek = (labels["INPBUF"], labels["INPLEN"])

    host.run(bytes(game), max_cycles=50_000_000)

    assert host.peeks[-1][0] == "inv"
