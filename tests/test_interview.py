"""An interview, not a lookup: what the people of a case say at their doors.

`ASK <person> ABOUT THE NIGHT` gives their claim in their alibi document's
own words, `ABOUT <the victim>` what they were to them, and `SHOW <thing>
TO <person>` holds a document up at their door. A question asked twice is
remembered. Issue #145.

What matters most is what none of it may do: tell the player anything
the documents they have held do not. So the tests here are mostly about shape:
every reply, with names and quotes masked, is the same for the killer as
for an innocent asked the same question about the same kind of document -
and a claim is said only once its document is held.
"""

from __future__ import annotations

import dataclasses
import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import buildif
import libinterview
import libplan
import libworld
import worlds_mystery
from libhost import AgonHost
from libworld import World
from test_casebook import flags_for, held_flags
from test_cases import EVEN_SEEDS, _database

SHAPES = ["duty list", "rota", "statement and log"]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    conn = _database(tmp_path_factory.mktemp("interview"))
    yield conn
    conn.close()


def _presence(db, breaker: str) -> cases.Case:
    return next(case for seed in EVEN_SEEDS
                if (case := cases.generate(db, seed)).breaker == breaker)


@pytest.fixture(scope="module")
def shapes(db) -> dict[str, tuple[cases.Case, World]]:
    made = {"duty list": cases.generate(db, seed=3),
            "rota": _presence(db, cases.ROTA),
            "statement and log": _presence(db, cases.LOG)}
    return {shape: (case, cases.build_world(db, case)) for shape, case in made.items()}


def at_door(world: World, who: int, held: set[str]) -> libworld._State:
    """The model's state standing at `who`'s door holding `held`."""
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


def suspects(world: World) -> list[int]:
    """Everybody with answers but the victim, who has one line about the night."""
    return [who for who in world.interviewed() if who != 0]


def mask(text: str, world: World, case: cases.Case) -> str:
    for name in world.names:
        text = text.replace(name.title, "NAME")
    for quote in sorted({c.quote for c in case.clues if c.quote}, key=len, reverse=True):
        text = text.replace(quote, "QUOTE").replace(quote[0].upper() + quote[1:], "QUOTE")
    return text


# --- the night ----------------------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
def test_the_night_is_their_claim_in_their_documents_words_once_it_is_held(shapes, shape):
    case, world = shapes[shape]
    alibi = {c.alibis: c for c in case.clues if c.alibis is not None}
    roster = next((c for c in case.clues if c.kind == cases.ROSTER and c.text), None)
    for who in suspects(world):
        title = world.names[who].title
        paper = alibi[title] if alibi[title].text else roster
        assert paper is not None

        before = said(world, who, set(), f"ask {door_of(world, who)} about the night")
        after = said(world, who, {paper.word}, f"ask {door_of(world, who)} about the night")

        assert before == cases._night(title)
        assert paper.quote not in before
        assert f"'I was {paper.quote},' says {title}." in after
        assert paper.quote in paper.text


@pytest.mark.parametrize("shape", SHAPES)
def test_before_its_document_every_suspect_deflects_the_night_in_the_same_words(shapes, shape):
    case, world = shapes[shape]
    answers = {mask(said(world, who, set(), f"ask {door_of(world, who)} about the night"),
                    world, case) for who in suspects(world)}

    assert answers == {"'Where I was that night is written down,' says NAME. 'Find it, "
                       "and you will not need me to tell you.'"}


def test_about_the_victim_is_what_they_were_to_them(shapes):
    case, world = shapes["duty list"]
    for who in suspects(world):
        s = next(s for s in case.circle if s.name == world.names[who].title)

        reply = said(world, who, set(), f"ask {door_of(world, who)} about {case.victim}")

        assert reply == f"'{case.victim}? {cases.RELATION[s.how]}' says {s.name}."


def test_holding_up_the_death_notice_asks_about_the_victim(shapes):
    case, world = shapes["duty list"]
    who = suspects(world)[0]

    by_paper = said(world, who, {"notice"}, f"ask {door_of(world, who)} about notice")

    assert by_paper == said(world, who, set(), f"ask {door_of(world, who)} about "
                                                f"{case.victim}")


# --- show: one shape a kind, whoever is shown -----------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
def test_every_document_shown_is_answered_in_its_kinds_words_whoever_is_asked(shapes, shape):
    """The killer shown the paper that breaks them says what an innocent
    named in a paper of that kind says, word for word once names and the
    document's quote are masked, and anybody a paper does not name says
    `NOT_MINE`. So the reply is fixed by the document and whether it names
    the person - which the player can read - and never by guilt."""
    case, world = shapes[shape]
    papers = [c for c in case.clues if c.text]
    for clue in papers:
        shapes_said: set[str] = set()
        for who in suspects(world):
            title = world.names[who].title

            reply = said(world, who, {clue.word}, f"show {clue.word} to {door_of(world, who)}")

            if clue.kind in cases.SHOWN_LINES and title in clue.text:
                shapes_said.add(mask(reply, world, case))
            else:
                assert reply == libworld.NOT_MINE, (title, clue.word)
        assert len(shapes_said) <= 1, (clue.kind, shapes_said)
        if shapes_said:
            want = cases.SHOWN_LINES[clue.kind].format(name="NAME", Quote="QUOTE")
            assert shapes_said == {want}


@pytest.mark.parametrize("shape", SHAPES)
def test_no_answer_says_more_than_the_documents_held_for_any_set_of_them(shapes, shape):
    """For every set of documents a player could hold, every suspect says
    the night's claim once their own document is held and not before, and
    every document shown is refused if it is not carried and answered in
    the kind's one form of words if it is."""
    case, world = shapes[shape]
    papers = sorted(held_flags(world))
    alibi = {c.alibis: c for c in case.clues if c.alibis is not None}
    roster = next((c for c in case.clues if c.kind == cases.ROSTER and c.text), None)
    for count in range(len(papers) + 1):
        for held in map(set, itertools.combinations(papers, count)):
            for who in suspects(world):
                title = world.names[who].title
                own = alibi[title] if alibi[title].text else roster
                assert own is not None
                night = said(world, who, held, f"ask {door_of(world, who)} about the night")
                assert (own.quote in night) == (own.word in held), (held, night)
                said_now = {c.quote for c in case.clues if c.quote and c.quote in night}
                assert said_now <= {c.quote for c in case.clues if c.word in held}, (held, night)
                for clue in (c for c in case.clues if c.word in papers):
                    shown = said(world, who, held, f"show {clue.word} to {door_of(world, who)}")
                    if clue.word not in held:
                        assert shown == "You are not carrying it.", (held, clue.word)
                    elif title in clue.text and clue.kind in cases.SHOWN_LINES:
                        assert mask(shown, world, case) == cases.SHOWN_LINES[clue.kind].format(
                            name="NAME", Quote="QUOTE")
                    else:
                        assert shown == libworld.NOT_MINE, (held, clue.word, title)


def test_a_document_not_carried_cannot_be_shown(shapes):
    case, world = shapes["duty list"]
    killer = world.names.index(next(n for n in world.names if n.title == case.killer))

    reply = said(world, killer, set(), f"show log to {door_of(world, killer)}")

    assert reply == "You are not carrying it."


# --- the proof ----------------------------------------------------------------------


def test_the_proof_refuses_a_case_where_only_the_killer_cracks(shapes):
    case, world = shapes["duty list"]
    killer = world.names.index(next(n for n in world.names if n.title == case.killer))
    confession = libworld.Answer(killer, libworld.SHOWN, f"{case.killer} goes white. "
                                 "'All right. It was me.'", thing=next(
                                     i for i, t in enumerate(world.things) if t.name == "file"))
    kept = world.interview
    world.interview = [confession, *kept]
    try:
        with pytest.raises(cases.Unfair, match="not one form of words"):
            cases._check_interview(case, world)
    finally:
        world.interview = kept


def test_the_proof_refuses_a_claim_said_before_its_document(shapes):
    case, world = shapes["duty list"]
    who = suspects(world)[0]
    kept = world.interview
    world.interview = [a if not (a.who == who and a.ask == libworld.NIGHT)
                       else libworld.Answer(a.who, a.ask, a.text) for a in kept]
    try:
        with pytest.raises(cases.Unfair, match="before its document"):
            cases._check_interview(case, world)
    finally:
        world.interview = kept


@pytest.mark.parametrize("shape", SHAPES)
def test_the_proof_refuses_a_claim_gated_on_another_documents_flag(shapes, shape):
    case, world = shapes[shape]
    killer = world.names.index(next(n for n in world.names if n.title == case.killer))
    row = next(a for a in world.interview if a.who == killer and a.ask == libworld.NIGHT)
    other = next(r.then[0][1] for r in world.rules if r.then[0][1] != row.gate)
    kept = world.interview
    world.interview = [dataclasses.replace(a, gate=other) if a is row else a for a in kept]
    try:
        with pytest.raises(cases.Unfair, match="does not hold it"):
            cases._check_interview(case, world)
    finally:
        world.interview = kept


# --- the planner reads what SHOW sets --------------------------------------------------


def confronted(case: cases.Case, world: World) -> int:
    """The flag the killer, shown the paper that breaks them, sets."""
    killer = next(i for i, n in enumerate(world.names) if n.title == case.killer)
    breaker = next(i for i, t in enumerate(world.things) if t.name == case.breaker_word)
    return next(a.sets for a in world.interview
                if a.who == killer and a.ask == libworld.SHOWN and a.thing == breaker)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_goal_that_needs_the_killer_confronted_is_planned_and_won_on_the_device(
        shapes, shape):
    case, world = shapes[shape]
    flag = confronted(case, world)
    goal = world.goal
    world.goal = [(libworld.C_FLAG, flag), *goal]
    try:
        walkthrough = libplan.plan(world)
        assert walkthrough is not None, libplan.explain(world)
        killer_door = next(d for d in world.doors if d.subject == case.killer).name.lower()
        assert f"show {case.breaker_word} to {killer_door}" in walkthrough

        out = AgonHost(stdin=[*walkthrough, "quit"], files={}).run(
            buildif.build(world).build(), max_cycles=2_000_000_000)
    finally:
        world.goal = goal
    assert " ".join(world.win_text.split()) in " ".join(out.split())
    assert f"{case.killer} reads" in out or f"{case.killer} finds" in out


def test_the_case_walkthrough_does_not_change_with_the_interview_in_it(shapes):
    case, world = shapes["duty list"]
    without = World(**{**world.__dict__, "interview": []})

    assert libplan.plan(world) == libplan.plan(without) == case.walkthrough


# --- explore models SHOW --------------------------------------------------------------


def test_explore_follows_a_show_that_sets_a_flag_and_nothing_else():
    world = small_case()
    search = world.explore()

    walkthrough = search.solve()

    assert walkthrough == ["west", "take log", "east", "east", "show log to 2a"]
    assert walkthrough == libplan.plan(world)
    # Three rooms and the log in the office or in hand, six states; and
    # once it has been shown, the same three rooms with the flag set.
    without = World(**{**world.__dict__, "interview": [], "goal": []})
    assert (len(without.explore().states), len(search.states)) == (6, 9)


def small_case() -> World:
    """A landing, an office with the log in it, and a ring with two doors:
    a suspect the log names, and one it does not."""
    rooms = [libworld.Room("Office", "Paper.", {"EAST": 1}),
             libworld.Room("Landing", "The stair.", {"WEST": 0, "EAST": 2}),
             libworld.Room("Ring", "Doors.", {"WEST": 1})]
    log = libworld.Thing("log", "Gate log: Ann B. Cole, through, down.", 0,
                         subject="Ann B. Cole")
    doors = [libworld.Door(2, "1A", "A door.", subject="Dan E. Ford"),
             libworld.Door(2, "2A", "A door.", subject="Ann B. Cole")]
    names = [libworld.Name("Ann B. Cole", door=1, flags=(0,)),
             libworld.Name("Dan E. Ford", door=0, flags=(0,))]
    interview = [libworld.Answer(0, libworld.SHOWN, "Ann B. Cole reads it.", thing=0, sets=5),
                 libworld.Answer(0, libworld.NIGHT, "'Home,' says Ann B. Cole.", gate=0),
                 libworld.Answer(1, libworld.NIGHT, "'Home,' says Dan E. Ford.")]
    world = World(rooms=rooms, things=[log], start=1, doors=doors, names=names,
                  interview=interview, flags=8,
                  rules=[libworld.Rule([(libworld.C_HAVE, 0)], [(libworld.A_SET, 0, 0)])],
                  goal=[(libworld.C_FLAG, 5)])
    world.check()
    return world


def test_an_answer_from_somebody_with_no_door_is_refused():
    world = small_case()
    world.names[1] = libworld.Name("Dan E. Ford")

    with pytest.raises(ValueError, match="no door to be asked at"):
        world.check()


def test_an_answer_an_ungated_one_before_it_shadows_is_refused():
    world = small_case()
    world.interview.insert(1, libworld.Answer(0, libworld.NIGHT, "'Out,' says Ann B. Cole."))

    with pytest.raises(ValueError, match="always wins"):
        world.check()


def test_a_world_with_no_interview_explores_as_it_did():
    assert len(worlds_mystery.mystery().explore().states) == 92_064


# --- manner, from the traits a version 3 corpus keeps --------------------------------


@pytest.mark.parametrize(("traits", "manner"), [
    (None, None), ((1, 1, 1), None), ((2, 1, 1), cases.CURT), ((1, 3, 2), cases.FORMAL),
    ((0, 1, 2), cases.RAMBLING), ((3, 3, 3), cases.CURT), ((1, 2, 2), cases.FORMAL)])
def test_a_manner_is_the_strongest_of_temper_piety_and_curiosity(traits, manner):
    assert cases.manner_of(traits) == manner


#: (temper, piety, curiosity) for each of the ledger corpus's circle.
TRAITS = {"Beth K. Moore": (3, 0, 0), "Carl T. Reyes": (0, 3, 1),
          "Dana P. Ortiz": (1, 1, 3), "Evan R. Shaw": (1, 1, 1),
          "Fay L. Nguyen": (2, 0, 0), "Gus W. Pratt": (0, 2, 0)}


@pytest.fixture(scope="module")
def mannered(tmp_path_factory) -> tuple[cases.Case, World, World]:
    """A version 3 case whose circle has traits on record, and the same case
    built without them."""
    from test_cases import SOURCE, _grudges

    conn = _database(tmp_path_factory.mktemp("manner"))
    _grudges(conn)
    plain = cases.build_world(conn, cases.generate(conn, seed=3))
    conn.executemany("INSERT INTO trait (source, person, thrift, temper, piety, curiosity) "
                     "VALUES (?, ?, 1, ?, ?, ?)",
                     [(SOURCE, name, *levels) for name, levels in TRAITS.items()])
    conn.commit()
    case = cases.generate(conn, seed=3)
    world = cases.build_world(conn, case)
    conn.close()
    return case, world, plain


def test_on_a_version_3_case_the_manner_follows_the_traits(mannered):
    case, _, _ = mannered

    manners = {s.name: s.manner for s in case.circle}

    assert manners == {name: cases.manner_of(levels) for name, levels in TRAITS.items()
                       if name in manners}
    assert len(set(manners.values())) >= 3


def test_a_manner_frames_what_is_said_and_never_changes_it(mannered):
    """Every answer is the plain one, word for word, and its manner's line
    after it: the same claim, the same relation, the same document."""
    case, world, plain = mannered
    manner = {s.name: s.manner for s in case.circle} | {case.victim: None}

    for said_now, said_plain in zip(world.interview, plain.interview, strict=True):
        who = world.names[said_now.who].title
        assert dataclasses.replace(said_now, text=said_plain.text) == said_plain
        if manner[who] is None:
            assert said_now.text == said_plain.text
        else:
            assert said_now.text == f"{said_plain.text} {cases.MANNER_LINES[manner[who]]}"


def test_the_proof_runs_on_a_mannered_case_and_its_killer_has_a_manner(mannered):
    case, world, _ = mannered

    cases._check_interview(case, world)

    killer = next(s for s in case.circle if s.name == case.killer)
    assert killer.manner is not None


def test_a_version_1_case_keeps_its_plain_register(shapes):
    case, world = shapes["duty list"]

    assert {s.manner for s in case.circle} == {None}
    assert not any(line in a.text for a in world.interview
                   for line in cases.MANNER_LINES.values())


# --- memory, and what it costs ---------------------------------------------------------


def test_a_question_asked_twice_is_remembered_across_a_save(shapes):
    case, world = shapes["duty list"]
    game = buildif.build(world).build()
    who = suspects(world)[0]
    door = world.doors[world.names[who].door]
    walk = libplan.solve(World(**{**world.__dict__, "goal": [(libworld.C_AT, door.room)]}))
    ask = f"ask {door.name.lower()} about {case.victim}"
    first = AgonHost(stdin=[*walk.commands, ask, ask, "save 1", "quit"], files={})
    out = first.run(game, max_cycles=2_000_000_000)

    again = AgonHost(stdin=["restore 1", ask, "quit"], files=dict(first.files)).run(
        game, max_cycles=2_000_000_000)

    answer = said(world, who, set(), ask)
    assert " ".join(answer.split()) in " ".join(out.split())
    assert out.count("You asked me that already.") == 1
    assert "You asked me that already." in again


def test_heard_is_a_byte_a_name_and_only_in_a_world_with_an_interview(shapes):
    _, world = shapes["duty list"]
    without = World(**{**world.__dict__, "interview": []})

    assert world.overlay_bytes - without.overlay_bytes == len(world.names)
    assert worlds_mystery.mystery().heard_bytes == 0


def walk(world: World, here: int, there: int) -> list[str]:
    """The moves from `here` to `there`, breadth first."""
    came: dict[int, tuple[int, str] | None] = {here: None}
    queue = [here]
    while queue:
        room = queue.pop(0)
        for direction, target in world.rooms[room].exits.items():
            if target not in came:
                came[target] = (room, direction.lower())
                queue.append(target)
    path: list[str] = []
    step = came[there]
    while step is not None:
        path.insert(0, step[1])
        step = came[step[0]]
    return path


@pytest.mark.parametrize("shape", SHAPES)
def test_the_answers_are_said_as_the_reference_says_them_on_the_device(shapes, shape):
    """Every document picked up, then every suspect's door: the night twice,
    the victim by name, and every document shown - the device's words
    against `libinterview`'s, a reply at a time, the model stepped along."""
    case, world = shapes[shape]
    # A bell is a line after whatever was said on the turn it falls, and the
    # ring's lesson one after the first ring: neither is what this compares.
    world = World(**{**world.__dict__, "bells": False, "ring_lesson": False})
    plan = libplan.solve(World(**{**world.__dict__, "goal": [
        (libworld.C_HAVE, i) for i, t in enumerate(world.things)
        if t.name in held_flags(world)]}))
    state, commands = plan.state, list(plan.commands)
    predicted: dict[int, str] = {}
    for who in suspects(world):
        door = world.doors[world.names[who].door]
        moves = walk(world, state.here, door.room)
        for command in [*moves,
                f"ask {door.name.lower()} about the night",
                f"ask {door.name.lower()} about the night",
                f"ask {world.names[who].title.lower()} about {case.victim.lower()}",
                *(f"show {w} to {door.name.lower()}" for w in sorted(held_flags(world)))]:
            if command not in moves:
                reply = libinterview.reply(world, state, command)
                assert reply is not None and reply.after is not None
                predicted[len(commands)] = reply.text
            commands.append(command)
            state = world.step(state, command)

    out = AgonHost(stdin=[*commands, "quit"], files={}).run(
        buildif.build(world).build(), max_cycles=4_000_000_000)
    screens = out.split("\r\n> ")[1:]

    assert len(predicted) > 3 * len(suspects(world))
    for index, want in predicted.items():
        got = " ".join(screens[index].split("\r\n", 1)[1].split())
        assert got == " ".join(want.split()), commands[index]


def test_a_world_without_an_interview_asks_as_it_did(shapes):
    _, world = shapes["duty list"]
    plain = World(**{**world.__dict__, "interview": []})

    with_it, without = buildif.build(world), buildif.build(plain)

    assert {"IV_NIGHT", "IV_ABOUT", "IV_SAY"} <= set(with_it.labels)
    assert not {"IV_NIGHT", "IV_ABOUT", "IV_SAY"} & set(without.labels)
