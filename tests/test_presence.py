"""Presence by schedule: the time of day off the clock, `C_SHIFT`, and a door
that nobody answers because the whole household is at work.

`libpresence` is the reference and the device is held to it door by door,
over a small hand-built card whose people keep every shift. The model and
the device have to agree on one more thing the clock already taught them:
a command reads the number of turns taken *including itself*, so the first
thing typed sees turn 1. Issue #101, steps two and three.
"""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path

import pytest

import buildif
import buildwikibin
import libgraphcard
import libnames
import libpresence
import libsearch
import libworld
from libhost import AgonHost
from libworld import Door, Name, Room, Rule, World

SHIFT_TITLES = list(libpresence.SHIFTS)
#: Flat, who lives there, and which shift each works - None for no edge.
HOUSEHOLDS = [
    ("2 600 A", [("Ann First", 0)]),
    ("2 630 A", [("Ben Second", 1)]),
    ("2 660 A", [("Cat Third", 2)]),
    ("2 690 A", [("Dan First", 0), ("Eve Third", 2)]),
    ("2 720 A", [("Fay Nobody", None)]),
]
DOORS = ["600A", "630A", "660A", "690A", "720A"]
AWAY = libpresence.AWAY


def presence_card(out: Path, named: bool = False):
    titles = [*SHIFT_TITLES, *(flat for flat, _ in HOUSEHOLDS),
              *(name for _, people in HOUSEHOLDS for name, _ in people)]
    doc = {t: i for i, t in enumerate(titles)}
    relations = ["lives_at", "shift_is"]
    edges = []
    for flat, people in HOUSEHOLDS:
        for name, shift in people:
            edges.append((doc[name], 0, doc[flat]))
            if shift is not None:
                edges.append((doc[name], 1, doc[SHIFT_TITLES[shift]]))
    index = libsearch.build(titles, ["An entry."] * len(titles), {})
    libsearch.write_index(index, out / "P.IDX")
    libsearch.write_text(index, out / "P.DAT")
    built = libgraphcard.build(titles, edges, relations, {}, paths=[])
    stats = libgraphcard.write(built, out / "P.GRF")
    names = libnames.write(libnames.build(titles), out / "P.NAM")
    spec = buildwikibin.OracleSpec(
        graph_name="P.GRF", forward_at=stats["forward_at"],
        num_edges=stats["edges"],
        types_at=libgraphcard.CardGraph(out / "P.GRF")._types_at,
        num_types=0, num_docs=len(titles), digest=built.digest, paths=[],
        names_name="P.NAM", num_names=names["records"], relations=relations)
    world = World(
        rooms=[Room("Level 2, the ring", "Doors all the way round.")],
        things=[],
        doors=[Door(0, word, f"{flat}.", subject=people[0][0])
               for word, (flat, people) in zip(DOORS, HOUSEHOLDS, strict=True)])
    if named:
        world.names = [Name(person, door=door, shift=shift)
                       for door, (_flat, people) in enumerate(HOUSEHOLDS)
                       for person, shift in people]
    game = buildwikibin.build(len(titles), "P.IDX", "P.DAT", oracle=spec,
                              world=world).build()
    files = {n: (out / n).read_bytes() for n in ("P.IDX", "P.DAT", "P.GRF", "P.NAM")}
    return game, files, edges, relations, doc


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    return presence_card(tmp_path_factory.mktemp("presence"))


def play(card, *lines: str) -> tuple[str, AgonHost]:
    game, files, *_ = card
    host = AgonHost(stdin=[*lines, "!"], files=files)
    return host.run(game, max_cycles=2_000_000_000), host


def replies(out: str) -> list[str]:
    """What each `ask` got back, one string a command."""
    turns = out.split("> ")[1:]
    return [" ".join(t.split()) for t in turns if t.startswith("ask")]


# --- the time of day ------------------------------------------------------------------


def test_the_day_opens_on_first_shift_and_turns_every_eight_hours():
    assert libworld.hour_of(0) == 6
    assert [libworld.shift_of(t) for t in (0, 31, 32, 63, 64, 95, 96)] == \
        [0, 0, 1, 1, 2, 2, 0]
    assert libworld.day_of(0) == 0 and libworld.day_of(72) == 1


def test_the_changeover_eats_and_only_the_waking_day_runs_errands():
    assert libpresence.away_mask(6) == 0b101        # First on, Third eating
    assert libpresence.away_mask(14) == 0b011 | libpresence.ERRANDS
    assert libpresence.away_mask(15) == 0b010 | libpresence.ERRANDS
    assert libpresence.away_mask(3) == 0b100


def test_a_second_shift_day_hour_by_hour():
    """Document 77 on Second Shift, from 0600: home, an errand at 1100 by
    the hash, at work 1400 to 2200, eating at 2200, home after. Pinned, so
    a change to the hash or the table shows here before it shows on a
    door."""
    day = "".join(libpresence.whereabouts(1, hour * 4, 77)[0]
                  for hour in range(24))
    assert day == "hhhhhehhwwwwwwwwchhhhhhh"


def test_the_clock_stops_at_its_top_and_the_hour_with_it():
    """The device saturates `CLOCK` at 65,535 and its time of day freezes;
    the reference does the same rather than keep cycling."""
    top = libworld.CLOCK_TOP
    assert libworld.hour_of(top + 500) == libworld.hour_of(top)
    assert libworld.day_of(top + 500) == libworld.day_of(top)


def test_somebody_off_shift_runs_an_errand_about_one_hour_in_eight():
    out = sum(libpresence.whereabouts(None, t, doc) == "errand"
              for doc in range(200) for t in range(8, 56, 4))
    assert 0.08 < out / (200 * 12) < 0.18


def test_the_place_is_the_persons_own_edges():
    edges = {"works_in": "Mechanical", "lives_at": "2 600 A"}
    located_in = {"Mechanical": "Level 2", "Cafeteria": "Level 1"}
    assert libpresence.place("work", edges, located_in) == "Level 2"
    assert libpresence.place("home", edges, located_in) == "2 600 A"
    assert libpresence.place("cafeteria", edges, located_in) == "Level 1"
    assert libpresence.place("errand", edges, located_in) is None
    assert libpresence.place("work", {}, located_in) is None


def test_on_the_shipped_corpus_everybody_on_shift_is_at_their_department():
    """Against the stored edges: everybody housed in `data/silo.db`, three
    hours into their own shift, is on the level the database's
    `located_in` gives their department - joined here in SQL, apart from
    `place` - and two hours after it ends is at their `lives_at` or out on
    an errand."""
    db_path = Path(__file__).resolve().parent.parent / "data" / "silo.db"
    if not db_path.exists():
        pytest.skip(f"no database at {db_path}")
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    rows = db.execute(
        "SELECT l.object, w.object, s.object, d.object FROM edge l "
        "JOIN edge w ON w.subject = l.subject AND w.relation = 'works_in' "
        "JOIN edge s ON s.subject = l.subject AND s.relation = 'shift_is' "
        "JOIN edge d ON d.subject = w.object AND d.relation = 'located_in' "
        "WHERE l.relation = 'lives_at'").fetchall()
    located_in = dict(db.execute(
        "SELECT subject, object FROM edge WHERE relation = 'located_in'"))
    db.close()
    assert len(rows) > 2000
    for doc, (flat, dept, shift, level) in enumerate(rows):
        edges = {"works_in": dept, "lives_at": flat}
        n = SHIFT_TITLES.index(shift)
        start = (libworld.SHIFT_STARTS[n] - libworld.START_HOUR) % 24
        during = (start + 3) * libworld.TURNS_PER_HOUR
        after = (start + libworld.SHIFT_HOURS + 2) * libworld.TURNS_PER_HOUR
        assert level.startswith("Level ")
        assert libpresence.place(libpresence.whereabouts(n, during, doc),
                                 edges, located_in) == level
        assert libpresence.place(libpresence.whereabouts(n, after, doc),
                                 edges, located_in) in (flat, None)


# --- C_SHIFT --------------------------------------------------------------------------


def shift_world() -> World:
    return World(rooms=[Room("A", "a")], things=[],
                 messages=["The shift bell goes."],
                 rules=[Rule(when=[(libworld.C_SHIFT, 1)],
                             then=[(libworld.A_PRINT, 0, 0)])])


def test_a_shift_rule_fires_on_the_device_when_the_model_says():
    world = shift_world()
    state, fired_at = world.start_state(), None
    for turn in range(1, 40):
        state = world.step(state, "look")
        assert state is not None
        if state.fired[0] and fired_at is None:
            fired_at = turn
    assert fired_at == 32

    game = buildif.build(world).build()
    out = AgonHost(stdin=["look"] * 40 + ["quit"], files={}).run(
        game, max_cycles=400_000_000)
    looks = out.split("> look")
    assert "The shift bell goes." not in "".join(looks[:32])
    assert "The shift bell goes." in looks[32]


def test_a_shift_reads_round_the_day_past_a_deadline():
    """The cycle as state: past the last `C_TURN` the model keeps the
    remainder, so a shift still means the right hour on day three."""
    clock = libworld._Clock(cap=10, cycle=libworld.DAY)
    turn = -1
    for real in range(300):
        turn = clock.tick(turn)
        assert libworld.shift_of(turn) == libworld.shift_of(real)
        assert (turn >= 10) == (real >= 10)


def test_the_planner_waits_for_a_shift():
    import libplan

    world = shift_world()
    world.goal = [(libworld.C_SHIFT, 2)]
    plan = libplan.plan(world)
    assert plan == ["look"] * 64


def test_explore_on_a_shift_world_is_bounded_at_one_shift_by_default():
    world = shift_world()
    world.goal = [(libworld.C_SHIFT, 1)]
    assert world.explore().solve() == ["look"] * 32
    world.goal = [(libworld.C_SHIFT, 2)]
    search = world.explore()
    assert search.solve() is None                   # not inside the horizon
    assert search.unreached == "not reached within 32 turns"
    assert world.explore(cycle=True).solve() == ["look"] * 64


def test_a_rule_on_a_later_shift_is_late_not_dead():
    """The world the review found: one rule on `SHIFT 2`, which the bounded
    search cannot reach and the cycle can. The search says it was cut, and
    the build reports "not reached within 32 turns" rather than
    "unreachable" - and does not refuse a world it cannot prove unwinnable."""
    world = shift_world()
    world.rules[0].when = [(libworld.C_SHIFT, 2)]
    world.goal = [(libworld.C_SHIFT, 2)]

    bounded, exact = world.explore(), world.explore(cycle=True)
    assert bounded.cut_at == 32 and exact.cut_at is None
    assert bounded.unseen()["rules"] == ["rule 0"]
    assert exact.unseen()["rules"] == []
    assert exact.unreached == "unreachable"

    report = "\n".join(buildif.fair_play(world))
    assert "within 32 turns" in report
    assert "not reached within 32 turns rules: rule 0" in report
    assert "unreachable" not in report


def test_an_exact_search_still_refuses_an_unwinnable_world():
    world = World(rooms=[Room("A", "a")], things=[],
                  goal=[(libworld.C_FLAG, 0)])
    with pytest.raises(SystemExit, match="not reachable"):
        buildif.fair_play(world)


def test_shift_out_of_range_is_refused():
    world = shift_world()
    world.rules[0].when = [(libworld.C_SHIFT, 3)]
    with pytest.raises(ValueError, match="SHIFT 3"):
        world.check()


# --- the door -------------------------------------------------------------------------


def test_a_door_is_out_during_the_households_shift(card):
    """06:00, the first three commands: First Shift on, Third eating at the
    changeover, and no errands at that hour - so Dan and Eve's door is out
    because both of them are. At 07:00, the fourth command, Third has eaten
    and gone home, and Ben on Second was never out."""
    out, _ = play(card, "ask 690A about 600A", "ask 600A about 630A",
                  "ask 660A about 600A", "ask 660A about 600A",
                  "ask 630A about 600A")
    said = replies(out)
    assert AWAY in said[0]                          # Dan at work, Eve eating
    assert AWAY in said[1]                          # Ann, on First
    assert AWAY in said[2]                          # Cat, eating
    assert AWAY not in said[3]                      # Cat, home at 0700
    assert AWAY not in said[4]                      # Ben, Second, asleep


def test_at_night_the_mixed_household_answers(card):
    """22:00 is turn 64: Third on, Second eating, First home - and one of
    the two at 690A is enough to answer the door."""
    out, _ = play(card, *["look"] * 63, "ask 690A about 600A",
                  "ask 630A about 600A", "ask 600A about 630A")
    said = replies(out)
    assert AWAY not in said[0]
    assert AWAY in said[1]
    assert AWAY not in said[2]


def device_against_reference(card, commands: list[str]) -> tuple[list[bool], list[bool], set[int]]:
    """What the device said at each door ask, what the reference says, and
    the hours they were asked at. A command reads the turns taken
    including itself, so the n-th is turn n."""
    _, _, edges, relations, doc = card
    shift_docs = {doc[t]: i for i, t in enumerate(SHIFT_TITLES)}
    subject = {word: doc[people[0][0]]
               for word, (_flat, people) in zip(DOORS, HOUSEHOLDS, strict=True)}
    expected, hours = [], set()
    for turn, command in enumerate(commands, start=1):
        if command.startswith("ask "):
            expected.append(libpresence.household_out(
                edges, relations, shift_docs, subject[command.split()[1]], turn))
            hours.add(libworld.hour_of(turn))
    out, _ = play(card, *commands)
    return [AWAY in reply for reply in replies(out)], expected, hours


def test_the_device_agrees_with_the_reference_round_the_clock(card):
    """Every door, every hour from 0600 round past midnight to 0500 the next
    day - the changeovers, the errand hours, and the wrap at 2400."""
    commands: list[str] = []
    for hour in range(24):
        commands += ["look"] * (hour * libworld.TURNS_PER_HOUR + 1 - len(commands))
        commands += [f"ask {word} about 600A" for word in DOORS]
    said, expected, hours = device_against_reference(card, commands)
    assert hours == set(range(24))
    assert said == expected
    assert True in expected and False in expected


def test_the_device_agrees_with_the_reference_over_a_random_500_turns(card):
    rng = random.Random(101)
    commands = [f"ask {rng.choice(DOORS)} about 600A" if rng.random() < 0.3
                else "look" for _ in range(500)]
    said, expected, hours = device_against_reference(card, commands)
    assert len(said) > 100 and hours == set(range(24))
    assert said == expected


def test_a_knock_and_a_move_read_nothing_with_the_clock_running(card):
    """The merged binary reads the card once when it opens; forty turns of
    the clock and a knock add nothing to that. Only `ASK` at a door reads."""
    _, idle = play(card)
    _, walked = play(card, *["look"] * 40, "knock 600A")
    _, asked = play(card, "ask 600A about 630A")
    assert walked.io_bytes == idle.io_bytes
    assert asked.io_bytes > idle.io_bytes
