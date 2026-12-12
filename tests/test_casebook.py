"""`NOTES` and `SUSPECTS`: the casebook, held to the documents the player holds.

The notebook is derived, not kept: a case's clue table becomes rows in the
image, and a row shows when the flag its document raises is set. So the
property that matters is fair play - it shows exactly what has been picked
up, never a word more - and that is checked against the clue table itself
for every set of documents a player could be holding, in all three shapes
a case can take: the duty list broken by the gate log, a statement broken
by the rota, and a statement broken by the gate log.

The device is held to `World.notes` and `World.suspects` the way the name
resolver is held to `World.resolve`: random sets of documents, put on the
device as saved games and restored, and every word of both listings
compared. Then the same on random casebooks nobody wrote, for the
combinations a case does not happen to use. Issue #146.
"""

from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import buildif
import libworld
import worlds_mystery
from libhost import AgonHost
from libworld import IN_NOTES, IN_SUSPECTS, NONE, Name, Note, Room, World
from test_cases import EVEN_SEEDS, _database

#: What the clue table's documents are called in the notebook, by kind.
LABEL = {cases.NOTICE: "Death notice", cases.FILE: "Judicial file",
         cases.ROSTER: "Duty list", cases.LOG: "Gate log",
         cases.NOTE: "A neighbour's note", cases.STATEMENT: "Their own statement",
         cases.ROTA: "Rota"}


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    conn = _database(tmp_path_factory.mktemp("casebook"))
    yield conn
    conn.close()


def _presence(db, breaker: str) -> cases.Case:
    return next(case for seed in EVEN_SEEDS
                if (case := cases.generate(db, seed)).breaker == breaker)


@pytest.fixture(scope="module")
def shapes(db) -> dict[str, tuple[cases.Case, World]]:
    """A case of each shape, and its world."""
    made = {"duty list": cases.generate(db, seed=3),
            "rota": _presence(db, cases.ROTA),
            "statement and log": _presence(db, cases.LOG)}
    return {shape: (case, cases.build_world(db, case)) for shape, case in made.items()}


def held_flags(world: World) -> dict[str, int]:
    """Each document's word -> the flag picking it up sets, off the world's
    own rules rather than the casebook."""
    return {world.things[rule.when[0][1]].name: rule.then[0][1]
            for rule in world.rules
            if rule.when[0][0] == libworld.C_HAVE and rule.then[0][0] == libworld.A_SET}


def what_the_documents_say(case: cases.Case, held: set[str]) -> set[tuple[str, str]]:
    """(person, document) for every claim and record in the documents held,
    read straight off the clue table."""
    said: set[tuple[str, str]] = set()
    for clue in case.clues:
        paper = "roster" if clue.kind == cases.ROSTER else clue.word
        if paper not in held:
            continue
        if clue.kind == cases.FILE:
            said |= {(s.name, LABEL[cases.FILE]) for s in case.circle}
        elif clue.kind == cases.NOTICE:
            said.add((case.victim, LABEL[cases.NOTICE]))
        elif clue.kind == cases.ROTA:
            said |= {(s.name, f"Rota, {clue.place}") for s in case.circle
                     if s.name in clue.text}
        elif clue.alibis or clue.accuses:
            said.add((clue.alibis or clue.accuses, LABEL[clue.kind]))
    return said


def what_the_notebook_says(lines: list[str]) -> set[tuple[str, str]]:
    """(person, document) for every half-line of `NOTES`."""
    said: set[tuple[str, str]] = set()
    person = ""
    for line in lines:
        if not line.startswith("- "):
            person = line.removesuffix(":")
            continue
        for half in line[2:].split(" | "):
            said.add((person, half.split(":")[0]))
    return said


def flags_for(world: World, held: set[str]) -> tuple[int, ...]:
    flags = [0] * world.flags
    for word, flag in held_flags(world).items():
        flags[flag] = int(word in held)
    return tuple(flags)


# --- fair play, by the reference ----------------------------------------------------


@pytest.mark.parametrize("shape", ["duty list", "rota", "statement and log"])
def test_the_notebook_shows_exactly_the_documents_held_whichever_they_are(shapes, shape):
    case, world = shapes[shape]
    papers = sorted(held_flags(world))
    for count in range(len(papers) + 1):
        for held in map(set, itertools.combinations(papers, count)):
            notes = world.notes(flags_for(world, held))

            if held:
                assert what_the_notebook_says(notes) == what_the_documents_say(case, held)
            else:
                assert notes == [libworld.NOTES_EMPTY]


@pytest.mark.parametrize("shape", ["duty list", "rota", "statement and log"])
def test_a_contradiction_is_side_by_side_only_once_both_halves_are_held(shapes, shape):
    case, world = shapes[shape]
    alibi = next(c for c in case.clues if c.alibis == case.killer)
    claim = "roster" if alibi.kind == cases.ROSTER else alibi.word
    breaker = next(c for c in case.clues if c.accuses == case.killer).word

    for held, paired in (({claim}, False), ({breaker}, False), ({claim, breaker}, True)):
        notes = world.notes(flags_for(world, held | {"file"}))
        suspects = world.suspects(flags_for(world, held | {"file"}))

        assert any(" | " in line for line in notes) is paired, held
        assert any("contradicted by" in line for line in suspects) is paired, held


def test_seen_alone_the_claim_and_the_record_are_each_their_own_line(shapes):
    _, world = shapes["duty list"]

    claim_only = world.notes(flags_for(world, {"roster"}))
    log_only = world.notes(flags_for(world, {"log"}))

    assert "- Duty list: on post 2200 to 0600." in claim_only
    assert log_only[1].startswith("- Gate log: through the stair gate on Level ")


def test_suspects_names_nobody_until_the_judicial_file_is_held(shapes):
    case, world = shapes["duty list"]
    everything_else = set(held_flags(world)) - {"file"}

    before = world.suspects(flags_for(world, everything_else))
    after = world.suspects(flags_for(world, {"file"}))

    assert before == [libworld.SUSPECTS_UNKNOWN]
    assert [line for line in after if not line.startswith("- ")] == [
        f"{s.name}:" for s in case.circle]
    assert all(line.startswith("- Judicial file: ") for line in after
               if line.startswith("- "))


def test_suspects_leaves_out_the_victim_and_the_records(shapes):
    case, world = shapes["rota"]

    suspects = world.suspects(flags_for(world, set(held_flags(world))))

    assert f"{case.victim}:" not in suspects
    assert not any("Gate log:" in line or line.startswith("- Rota") for line in suspects)
    assert any(line.endswith("| contradicted by the Mechanical rota.") for line in suspects)


# --- the device ---------------------------------------------------------------------


def device_listings(world: World, flag_sets: list[tuple[int, ...]]) -> list[tuple[str, str]]:
    """(NOTES, SUSPECTS) as the device prints them, for each set of flags:
    each set a saved game, restored, then both verbs. Whitespace folded,
    since `PRWRAP` decides where a line breaks."""
    game = buildif.build(world).build()
    host = AgonHost(stdin=["save 1", "quit"], files={})
    host.run(game, max_cycles=50_000_000)
    blank = host.files["SILO1.SAV"]
    at = 4 + 1 + max(1, len(world.things))
    said: list[tuple[str, str]] = []
    for batch in (flag_sets[i:i + 9] for i in range(0, len(flag_sets), 9)):
        files = {f"SILO{slot + 1}.SAV": blank[:at] + bytes(flags) + blank[at + world.flags:]
                 for slot, flags in enumerate(batch)}
        commands = [c for slot in range(len(batch))
                    for c in (f"restore {slot + 1}", "notes", "suspects")]
        out = AgonHost(stdin=[*commands, "quit"], files=files).run(
            game, max_cycles=1_000_000_000)
        screens = [" ".join(s.split("\r\n", 1)[1].split()) for s in out.split("\r\n> ")[1:]]
        assert len(screens) == len(commands) + 1, out[-500:]
        said += [(screens[i + 1], screens[i + 2]) for i in range(0, len(commands), 3)]
    return said


def reference_listings(world: World, flags: tuple[int, ...]) -> tuple[str, str]:
    return (" ".join(" ".join(world.notes(flags)).split()),
            " ".join(" ".join(world.suspects(flags)).split()))


@pytest.mark.parametrize("shape", ["duty list", "rota", "statement and log"])
def test_the_device_lists_what_the_reference_lists_for_random_documents_held(shapes, shape):
    _, world = shapes[shape]
    papers = sorted(held_flags(world))
    r = random.Random(shape)
    flag_sets = [flags_for(world, set(papers)), flags_for(world, set())]
    flag_sets += [flags_for(world, {p for p in papers if r.random() < 0.5}) for _ in range(10)]

    device = device_listings(world, flag_sets)

    assert device == [reference_listings(world, flags) for flags in flag_sets]


SENTENCES = ["Duty list: on post 2200 to 0600.", "A short one.",
             "Gate log: through the stair gate on Level 107 at 0310, going down; "
             "no return before 0600.",
             "Judicial file: stood to keep the flat, which a widow keeps and a "
             "divorcee does not.", "x " * 60 + "end."]


def random_casebook_world(r: random.Random) -> World:
    """One room, up to nine names, and a casebook of random rows over
    twelve flags: every combination of `also`, `unless`, `then` and the
    two listings, which a generated case uses only some of."""
    names = [Name(f"Person {chr(65 + i)}. Number{i}") for i in range(r.randint(1, 9))]
    flags = range(12)

    def maybe() -> int:
        return r.choice([NONE, NONE, *flags])

    rows = sorted((Note(r.randrange(len(names)), r.choice(SENTENCES), r.choice(flags),
                        also=maybe(), unless=maybe(),
                        then=r.choice([None, *SENTENCES]),
                        views=r.choice([IN_NOTES, IN_SUSPECTS, IN_NOTES | IN_SUSPECTS]))
                   for _ in range(r.randint(0, 25))), key=lambda note: note.who)
    world = World(rooms=[Room("Level 1", "The stair.")], things=[], names=names,
                  casebook=rows, known_by=r.choice([None, *flags]), flags=16)
    world.check()
    return world


@pytest.mark.parametrize("seed", range(6))
def test_on_random_casebooks_the_device_lists_what_the_reference_lists(seed):
    r = random.Random(seed)
    world = random_casebook_world(r)
    flag_sets = [tuple(int(r.random() < 0.5) for _ in range(world.flags)) for _ in range(9)]

    device = device_listings(world, flag_sets)

    assert device == [reference_listings(world, flags) for flags in flag_sets]


# --- not a turn, and nothing stored -------------------------------------------------


def test_neither_verb_is_a_turn_and_a_save_is_the_same_with_or_without_them(shapes):
    case, world = shapes["duty list"]
    game = buildif.build(world).build()
    walk = case.walkthrough[:-1]
    plain = AgonHost(stdin=[*walk, "save 1", "quit"], files={})
    plain.run(game, max_cycles=1_000_000_000)
    noted = AgonHost(stdin=[c for step in walk for c in (step, "notes", "suspects")]
                     + ["save 1", "quit"], files={})
    noted.run(game, max_cycles=1_000_000_000)

    assert noted.files["SILO1.SAV"] == plain.files["SILO1.SAV"]


def test_a_casebook_adds_nothing_to_the_overlay_or_the_stamp(shapes):
    _, world = shapes["duty list"]
    without = World(**{**world.__dict__, "casebook": [], "known_by": None})

    assert world.overlay_bytes == without.overlay_bytes
    assert world.stamp == without.stamp


def test_a_world_with_no_case_has_an_empty_notebook_and_no_suspects():
    game = buildif.build(worlds_mystery.mystery()).build()

    out = AgonHost(stdin=["notes", "suspects", "quit"], files={}).run(
        game, max_cycles=50_000_000)

    assert libworld.NOTES_EMPTY in out
    assert libworld.SUSPECTS_UNKNOWN in out


def test_a_casebook_not_grouped_by_person_is_refused():
    world = World(rooms=[Room("Level 1", "The stair.")], things=[],
                  names=[Name("Ann B. Cole"), Name("Dan E. Ford")],
                  casebook=[Note(1, "Later.", 0), Note(0, "Earlier.", 0)])

    with pytest.raises(ValueError, match="not grouped by person"):
        world.check()
