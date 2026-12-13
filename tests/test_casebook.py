"""`NOTES` and `SUSPECTS`: the casebook, held to the documents the player holds.

The notebook is derived, not kept: a case's clue table becomes rows in the
image, and a row shows when the flag its document raises is set. Three
properties matter, and each is checked against the documents themselves
rather than against the code that summarises them:

- it shows exactly what has been picked up, never a document more, for
  every set of documents a player could hold;
- every time, level and claim it repeats is in the document it came from,
  over many seeds and all three lie shapes (the duty list broken by the
  gate log, a statement broken by the rota, a statement broken by the log);
- it never solves anything: the killer's lines are the same shapes as an
  innocent's, with no pairing and no verdict.

The device is held to `World.notes` and `World.suspects` the way the name
resolver is held to `World.resolve`: random sets of documents put on the
device as saved games and restored, and both listings compared line by
line. Then the same on random casebooks nobody wrote. Issue #146.
"""

from __future__ import annotations

import itertools
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import buildif
import libworld
import worlds_mystery
from libhost import AgonHost
from libworld import ALIBI, MOTIVE, NONE, RECORD, Name, Note, Room, World
from test_cases import EVEN_SEEDS, NEIGHBOURS, _database, _grudges

#: What the clue table's documents are called in the notebook, by kind.
LABEL = {cases.NOTICE: "Death notice", cases.FILE: "Judicial file",
         cases.ROSTER: "Duty list", cases.LOG: "Gate log",
         cases.NOTE: "A neighbour's note", cases.STATEMENT: "Their own statement",
         cases.ROTA: "Rota"}
SHAPES = ["duty list", "rota", "statement and log"]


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


def flags_for(world: World, held: set[str]) -> tuple[int, ...]:
    flags = [0] * world.flags
    for word, flag in held_flags(world).items():
        flags[flag] = int(word in held)
    return tuple(flags)


def blocks(lines: list[str]) -> list[tuple[str, str]]:
    """`NOTES` as (person, line) for every line under a heading."""
    out = []
    person = ""
    for line in lines:
        if line.startswith("- "):
            out.append((person, line))
        else:
            person = line.removesuffix(":")
    return out


def what_the_documents_say(case: cases.Case, held: set[str]) -> set[tuple[str, str]]:
    """(person, document) for every motive, claim and record in the
    documents held, read straight off the clue table."""
    said: set[tuple[str, str]] = set()
    for clue in case.clues:
        paper = "roster" if clue.kind == cases.ROSTER else clue.word
        if paper not in held:
            continue
        if clue.kind == cases.FILE:
            said |= {(s.name, LABEL[cases.FILE]) for s in case.circle
                     if s.name in clue.text}
            # The file also says where the other documents are kept.
            said.add((case.victim, "Records"))
        elif clue.kind == cases.NOTICE:
            said.add((case.victim, LABEL[cases.NOTICE]))
        elif clue.kind == cases.ROTA:
            said |= {(s.name, f"Rota, {clue.place}") for s in case.circle
                     if s.name in clue.text}
        elif clue.alibis or clue.accuses:
            said.add((clue.alibis or clue.accuses, LABEL[clue.kind]))
    return said


def what_the_notebook_says(lines: list[str]) -> set[tuple[str, str]]:
    return {(person, line[2:].split(": ")[0]) for person, line in blocks(lines)}


# --- fair play: exactly what is held ------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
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


# --- fair play: in the documents' own words -------------------------------------------


def misquotes(world: World) -> list[str]:
    """Every fragment of a notebook line - a time, a level, a claim, a
    motive, a department - that is not in a document of its kind naming
    its person. The documents are the world's things, as the player reads
    them."""
    every = tuple([1] * world.flags)
    wrong = []
    for person, line in blocks(world.notes(every)) + [
            (title, f"- {rest}.") for title, rest in suspect_parts(world, every)]:
        label, quote = line[2:].removesuffix(".").split(": ", 1)
        kind = cases.FILE if label == "Records" else next(
            k for k, name in LABEL.items() if label.startswith(name))
        texts = [t.description for t in world.things
                 if t.name.rstrip("0123456789") == kind and person in t.description
                 and all(part in t.description for part in label.split(", ")[1:])]
        wrong += [f"{person}: {fragment!r} of {line!r}"
                  for fragment in re.split(r"[,.;] +", quote)
                  if not any(fragment in text for text in texts)]
    return wrong


def suspect_parts(world: World, flags: tuple[int, ...]) -> list[tuple[str, str]]:
    """(suspect, `Judicial file: <motive>`) for each `SUSPECTS` line, so a
    motive's few words are held to the file like any line."""
    parts = []
    for line in world.suspects(flags):
        title, rest = line.split(": motive ", 1)
        parts.append((title, f"{LABEL[cases.FILE]}: {rest.split('; alibi ')[0]}"))
    return parts


def test_every_notebook_line_is_in_the_words_of_its_document_over_forty_seeds(db):
    shapes_seen = set()
    for seed in range(40):
        case = cases.generate(db, seed)
        shapes_seen.add((case.shape, case.breaker))

        assert misquotes(cases.build_world(db, case)) == [], seed

    assert shapes_seen == {(cases.ON_DUTY, cases.LOG), (cases.AT_HOME, cases.ROTA),
                           (cases.AT_HOME, cases.LOG)}


def test_every_notebook_line_is_in_the_words_of_its_document_on_the_shipped_corpus():
    """The same over thirty seeds of `data/silo.db`, which is not in git."""
    if not cases.DB_PATH.exists():
        pytest.skip(f"no database at {cases.DB_PATH}")
    for seed in range(30):
        assert misquotes(cases.world_for_seed(seed)) == [], seed


def test_a_misquoted_line_is_caught(shapes):
    _, world = shapes["duty list"]
    log = next(note for note in world.casebook if note.text.startswith("Gate log"))
    bent = Note(log.who, log.text.replace("0310, through, down", "0250, going up"), log.seen)
    world.casebook = [bent if note is log else note for note in world.casebook]
    try:
        assert misquotes(world) == [
            f"{world.names[log.who].title}: '0250' of '- {bent.text}.'",
            f"{world.names[log.who].title}: 'going up' of '- {bent.text}.'"]
    finally:
        world.casebook = [log if note is bent else note for note in world.casebook]


# --- it never solves anything -------------------------------------------------------


def masked(line: str, titles: list[str]) -> str:
    for title in titles:
        line = line.replace(title, "NAME")
    if line.startswith("- "):
        return re.sub(r"^- [^:]+: .+\.$", "- LABEL: TEXT.", line)
    return re.sub(r"^NAME: motive .+; alibi .+\.$", "NAME: motive M; alibi A.", line)


def counted(line: str, notes: list[str]) -> str:
    """A `SUSPECTS` line with its person, its motive's few words and its
    alibi - which must be the person's own `NOTES` line - taken out: what
    is left is the same words for everybody, or it carries something more
    about them, a count among it."""
    title, rest = line.split(": motive ", 1)
    motive, alibi = rest.removesuffix(".").split("; alibi ", 1)
    theirs = [text for person, text in blocks(notes) if person == title]
    assert any(text.startswith(f"- {LABEL[cases.FILE]}: ") and motive in text
               for text in theirs), line
    assert alibi == libworld.NONE_HELD or f"- {alibi}." in theirs, line
    return line.replace(title, "").replace(motive, "").replace(alibi, "")


@pytest.mark.parametrize("shape", SHAPES)
def test_the_killer_is_listed_in_the_same_shapes_as_everybody_else(shapes, shape):
    assert_one_shape(shapes[shape][1])


def assert_one_shape(world: World) -> None:
    """For every set of documents held, every line of both listings is one
    of the same few shapes, whoever it is about."""
    titles = [name.title for name in world.names]
    papers = sorted(held_flags(world))
    for count in range(len(papers) + 1):
        for held in map(set, itertools.combinations(papers, count)):
            flags = flags_for(world, held)
            notes, suspects = world.notes(flags), world.suspects(flags)

            assert {masked(line, titles) for line in notes} <= {
                "NAME:", "- LABEL: TEXT.", libworld.NOTES_EMPTY}
            assert {masked(line, titles) for line in suspects} <= {
                "NAME: motive M; alibi A.", libworld.SUSPECTS_UNKNOWN}
            if suspects != [libworld.SUSPECTS_UNKNOWN]:
                assert {counted(line, notes) for line in suspects} == {": motive ; alibi ."}
            assert not any("|" in line or "contradict" in line
                           for line in notes + suspects)


def test_suspects_is_one_line_a_suspect_once_the_judicial_file_is_held(shapes):
    case, world = shapes["duty list"]
    everything_else = set(held_flags(world)) - {"file"}

    before = world.suspects(flags_for(world, everything_else))
    only_the_file = world.suspects(flags_for(world, {"file"}))

    assert before == [libworld.SUSPECTS_UNKNOWN]
    assert [line.split(": motive ")[0] for line in only_the_file] == [
        s.name for s in case.circle]
    assert all(line.endswith("; alibi none held.") for line in only_the_file)


def test_an_alibi_and_a_record_are_their_own_lines_under_the_person(shapes):
    case, world = shapes["duty list"]

    notes = world.notes(flags_for(world, {"roster", "log"}))

    killers = [line for person, line in blocks(notes) if person == case.killer]
    assert killers == ["- Duty list: on post from 2200 to 0600.",
                       f"- Gate log: Level {case.victim_floor}, 0310, through, down. "
                       f"No return logged before 0600."]


# --- version 3: the file names only those with a motive -----------------------------


@pytest.fixture(scope="module")
def ledger(tmp_path_factory):
    """`test_cases`'s corpus with its version 3 ledger: a neighbour's old
    dispute and a colleague's repaid loan, and nobody else with a motive."""
    conn = _database(tmp_path_factory.mktemp("ledger"))
    _grudges(conn)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def ledger_world(ledger) -> tuple[cases.Case, World]:
    case = cases.generate(ledger, seed=3)
    return case, cases.build_world(ledger, case)


def test_with_a_ledger_notes_gives_a_motive_only_to_those_the_file_names(ledger_world):
    case, world = ledger_world
    every = tuple([1] * world.flags)

    motives = [(person, line) for person, line in blocks(world.notes(every))
               if line.startswith("- Judicial file: ")]

    assert motives == [
        ("Carl T. Reyes", "- Judicial file: named with the deceased in the Dispute in "
                          "Year 190, over noise through the wall."),
        ("Fay L. Nguyen", "- Judicial file: named with the deceased in the Ration loan "
                          "in Year 218, over a month's rations.")]
    assert [s.name for s in case.circle if s.motive] == ["Carl T. Reyes", "Fay L. Nguyen"]


def test_with_a_ledger_suspects_is_the_persons_of_interest_the_file_names(ledger_world):
    _, world = ledger_world
    every = tuple([1] * world.flags)

    suspects = world.suspects(every)

    assert [line.split("; alibi ")[0] for line in suspects] == [
        f"{NEIGHBOURS[0]}: motive Dispute in Year 190",
        "Fay L. Nguyen: motive Ration loan in Year 218"]


def test_with_a_ledger_every_line_is_in_the_words_of_its_document(ledger):
    for seed in range(8):
        world = cases.build_world(ledger, cases.generate(ledger, seed))

        assert misquotes(world) == [], seed


def test_with_a_ledger_the_killer_is_listed_in_the_same_shapes(ledger_world):
    assert_one_shape(ledger_world[1])


# --- the device ---------------------------------------------------------------------


def device_listings(world: World, flag_sets: list[tuple[int, ...]]
                    ) -> list[tuple[list[str], list[str]]]:
    """(NOTES, SUSPECTS) as the device prints them, screen line by screen
    line, for each set of flags: each set a saved game, restored, then
    both verbs."""
    game = buildif.build(world).build()
    host = AgonHost(stdin=["save 1", "quit"], files={})
    host.run(game, max_cycles=50_000_000)
    blank = host.files["SILO1.SAV"]
    at = 4 + 1 + max(1, len(world.things))
    said: list[tuple[list[str], list[str]]] = []
    for batch in (flag_sets[i:i + 9] for i in range(0, len(flag_sets), 9)):
        files = {f"SILO{slot + 1}.SAV": blank[:at] + bytes(flags) + blank[at + world.flags:]
                 for slot, flags in enumerate(batch)}
        commands = [c for slot in range(len(batch))
                    for c in (f"restore {slot + 1}", "notes", "suspects")]
        out = AgonHost(stdin=[*commands, "quit"], files=files).run(
            game, max_cycles=1_000_000_000)
        screens = [s.split("\r\n")[1:] for s in out.split("\r\n> ")[1:]]
        assert len(screens) == len(commands) + 1, out[-500:]
        said += [([x for x in screens[i + 1] if x], [x for x in screens[i + 2] if x])
                 for i in range(0, len(commands), 3)]
    return said


def unwrapped(screen: list[str], reference: list[str]) -> list[str]:
    """The screen's lines joined back into the reference's, a reference
    line from as many screen lines as `PRWRAP` broke it into - so a line
    that moved, or a heading that swapped with its line, does not match."""
    lines = []
    rest = list(screen)
    for want in reference:
        taken = [rest.pop(0)] if rest else []
        while rest and len(" ".join(taken)) < len(want):
            taken.append(rest.pop(0))
        lines.append(" ".join(taken))
    return lines + rest


def assert_device_matches(world: World, flag_sets: list[tuple[int, ...]]) -> None:
    for flags, (notes, suspects) in zip(flag_sets, device_listings(world, flag_sets),
                                        strict=True):
        assert unwrapped(notes, world.notes(flags)) == world.notes(flags)
        assert unwrapped(suspects, world.suspects(flags)) == world.suspects(flags)
        assert all(len(line) <= 76 for line in notes + suspects)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_device_lists_what_the_reference_lists_for_random_documents_held(shapes, shape):
    _, world = shapes[shape]
    papers = sorted(held_flags(world))
    r = random.Random(shape)
    flag_sets = [flags_for(world, set(papers)), flags_for(world, set())]
    flag_sets += [flags_for(world, {p for p in papers if r.random() < 0.5}) for _ in range(10)]

    assert_device_matches(world, flag_sets)


def test_unwrapping_catches_a_heading_swapped_with_its_line():
    reference = ["Ann B. Cole:", "- Duty list: on post from 2200 to 0600."]

    assert unwrapped(reference[::-1], reference) != reference


SENTENCES = ["Duty list: on post from 2200 to 0600", "A short one",
             "Gate log: Level 107, 0310, through, down. No return logged before 0600",
             "Judicial file: stood to keep the flat, which a widow keeps and a "
             "divorcee does not", "x " * 60 + "end"]
SHORTS = ["the flat", "the vote", "the second room"]


def random_casebook_world(r: random.Random) -> World:
    """One room, up to nine names, and a casebook of random rows over
    twelve flags: motives, alibis and records in any number and order, a
    person with no motive, a motive with no alibi."""
    names = [Name(f"Person {chr(65 + i)}. Number{i}") for i in range(r.randint(1, 9))]
    rows: list[Note] = []
    for who in range(len(names)):
        if r.random() < 0.7:
            rows.append(Note(who, r.choice(SENTENCES), r.randrange(12), MOTIVE,
                             r.choice(SHORTS)))
        rows += [Note(who, r.choice(SENTENCES), r.randrange(12), r.choice([ALIBI, RECORD]))
                 for _ in range(r.randint(0, 5))]
    world = World(rooms=[Room("Level 1", "The stair.")], things=[], names=names,
                  casebook=rows, known_by=r.choice([None, *range(12)]), flags=16)
    world.check()
    return world


@pytest.mark.parametrize("seed", range(6))
def test_on_random_casebooks_the_device_lists_what_the_reference_lists(seed):
    r = random.Random(seed)
    world = random_casebook_world(r)
    flag_sets = [tuple(int(r.random() < 0.5) for _ in range(world.flags)) for _ in range(9)]

    assert_device_matches(world, flag_sets)


# --- not a turn, nothing stored, and what is refused ---------------------------------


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


def one_room(*rows: Note) -> World:
    return World(rooms=[Room("Level 1", "The stair.")], things=[],
                 names=[Name("Ann B. Cole"), Name("Dan E. Ford")], casebook=list(rows))


def test_a_casebook_not_grouped_by_person_is_refused():
    with pytest.raises(ValueError, match="not grouped by person"):
        one_room(Note(1, "Later", 0), Note(0, "Earlier", 0)).check()


def test_a_note_shown_by_no_flag_is_refused():
    with pytest.raises(ValueError, match="shown by flag 255"):
        one_room(Note(0, "Never", NONE)).check()


def test_a_motive_without_its_few_words_is_refused():
    with pytest.raises(ValueError, match="only a motive"):
        one_room(Note(0, "Judicial file: wanted the flat", 0, MOTIVE)).check()


# --- fair play: the signposts ---------------------------------------------------------

SIGNPOST = re.compile(r"^(The|A|Any) [\w' ]+ for the night of the "
                      r"(\d+(?:st|nd|rd)|\d+th) is kept (at|on) [\w' ]+$")
DECIDING = (cases.ROSTER, cases.STATEMENT, cases.NOTE, cases.LOG, cases.ROTA)


def test_every_alibi_and_breaking_document_is_signposted(db):
    for seed in range(40):
        case = cases.generate(db, seed)
        kinds = {c.kind for c in case.clues} & set(DECIDING)
        signed = {kind for kind in DECIDING if kind in cases.SIGNED[case.shape]}
        assert kinds <= signed, seed
        assert len(case.signposts) == len(signed), seed
        assert all(SIGNPOST.match(line) for line in case.signposts), (seed, case.signposts)
        file = next(c.text for c in case.clues if c.kind == cases.FILE)
        assert all(line in file for line in case.signposts), seed


def test_the_death_notice_says_where_the_sheriffs_office_keeps_its_documents(db):
    for seed in range(40):
        case = cases.generate(db, seed)
        notice = next(c.text for c in case.clues if c.kind == cases.NOTICE)
        kept = [line for line in case.signposts if "at the Sheriff's Office" in line]
        assert kept and all(line in notice for line in kept), seed
        assert not any(line in notice for line in case.signposts if line not in kept), seed


def test_a_rota_is_placed_for_every_department_so_the_killers_is_not_singled_out(db):
    """The documents placed - which kinds, and in which departments - are the
    same for every suspect: one rota per department of the circle, the killer's
    department among them and not alone, and one gate log."""
    on_post = off_post = 0
    for seed in range(150):
        case = cases.generate(db, seed)
        if case.shape != cases.AT_HOME:
            continue
        rotas = sorted(c.place for c in case.clues if c.kind == cases.ROTA)
        assert rotas == sorted({s.department for s in case.circle if s.department}), seed
        assert [c.kind for c in case.clues].count(cases.LOG) == 1, seed
        accusing = [c.place for c in case.clues
                    if c.kind == cases.ROTA and c.accuses == case.killer]
        killer = next(s for s in case.circle if s.name == case.killer)
        assert accusing in ([], [killer.department]), seed
        on_post += bool(accusing)
        off_post += not accusing
    assert on_post and off_post


def test_the_second_shape_places_both_the_rota_and_the_gate_log(db):
    kinds_by_breaker = {}
    for seed in range(40):
        case = cases.generate(db, seed)
        if case.shape == cases.AT_HOME:
            kinds = {c.kind for c in case.clues}
            assert {cases.ROTA, cases.LOG} <= kinds, seed
            kinds_by_breaker[case.breaker] = kinds
    assert set(kinds_by_breaker) == {cases.ROTA, cases.LOG}


def test_signposts_depend_on_the_shape_and_the_day_never_the_killer(db):
    """Over many seeds, whoever the killer is and whichever shift they work,
    the same shape and day give the same signposts word for word."""
    said: dict[tuple[str, int], set[tuple[str, ...]]] = {}
    breakers: dict[tuple[str, int], set[str]] = {}
    for seed in range(150):
        case = cases.generate(db, seed)
        key = (case.shape, case.day)
        said.setdefault(key, set()).add(tuple(case.signposts))
        breakers.setdefault(key, set()).add(case.breaker)
        assert case.signposts == cases.signposts(case.shape, case.day), seed
        assert not any(s.name in " ".join(case.signposts) for s in case.circle), seed
    assert all(len(variants) == 1 for variants in said.values())
    # Some shape and day was seen with a killer on the post and one off it.
    assert any({cases.ROTA, cases.LOG} <= b for b in breakers.values())


@pytest.mark.parametrize(("day", "ordinal"), [
    (1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"), (12, "12th"),
    (13, "13th"), (21, "21st"), (22, "22nd"), (23, "23rd"), (28, "28th"), (31, "31st")])
def test_a_day_is_written_with_its_ordinal(day, ordinal):
    assert cases.ordinal(day) == ordinal


def test_signposts_say_where_and_never_what_a_document_proves(db):
    case = cases.generate(db, 3)
    said = " ".join(case.signposts)
    for clue in case.clues:
        if clue.quote and clue.kind != cases.NOTICE:
            assert clue.quote not in said


def test_the_notebook_shows_the_signposts_once_the_file_is_read(shapes):
    case, world = shapes["duty list"]
    unread = world.notes(flags_for(world, {"notice"}))
    assert not any(line.startswith("- Records") for _, line in blocks(unread))
    read = world.notes(flags_for(world, {"file"}))
    assert [line for _, line in blocks(read) if line.startswith("- Records")] == [
        f"- Records: {line}." for line in case.signposts]
