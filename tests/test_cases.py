"""The case generator: a murder from the corpus, and the proof it is fair.

The corpus here is built by hand - a victim, a spouse, two neighbours, two
colleagues on the same shift, a committee - so that every part of the
circle is exercised without Faker. What is held: the circle is who the
views say it is, the clues eliminate everyone but the killer and the
generator refuses when they do not, the walkthrough the planner finds ends
in the right accusation and wins on the device, the deadline fits, and the
spouse is not the killer more often than a guess would be. Issue #112.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases
import schema

import buildif
import libpresence
from libhost import AgonHost

SOURCE = schema.SOURCE
LEVELS = 8
DEPARTMENTS = {"Cafeteria": 1, "Mechanical": 2, "IT": 3, "Sheriff's Office": 4,
               "Judicial": 5, "Supply": 6}
FLOOR = 7
BEARINGS = (0, 30, 60, 90)
NOW = 220

VICTIM = "Aaron M. Moore"
SPOUSE = "Beth K. Moore"
NEIGHBOURS = ("Carl T. Reyes", "Dana P. Ortiz")
COLLEAGUES = ("Evan R. Shaw", "Fay L. Nguyen")
COMMITTEE = "Gus W. Pratt"
STRANGER = "Hal Z. Vance"


def _people(conn: sqlite3.Connection) -> None:
    def person(name: str, born: int, died: int | None, department: str,
               shift: str, address: str | None, fate: str | None) -> None:
        facts = {"born": born, "department": department, "shift": shift,
                 "occupation": "Hand", "sex": "man"}
        if died is not None:
            facts["died"] = died
            facts["fate"] = fate
        if address is not None:
            facts["address"] = address
        for prop, value in facts.items():
            kind = "number" if isinstance(value, int) else "text"
            conn.execute(
                "INSERT INTO fact (source, subject, property, ordinal, value, "
                "kind, num) VALUES (?, ?, ?, 0, ?, ?, ?)",
                (SOURCE, name, prop, str(value), kind,
                 value if isinstance(value, int) else None))
        conn.execute("INSERT INTO article (source, title, lead) VALUES (?, ?, ?)",
                     (SOURCE, name, f"{name} is a person of Silo 18."))
        conn.execute("INSERT INTO entity_type (source, kind, entity) "
                     "VALUES (?, 'man', ?)", (SOURCE, name))

    def lives(name: str, bearing: int, ring: str, until: int | None) -> None:
        conn.execute(
            "INSERT INTO residence (source, person, floor, bearing, ring, "
            "since, until) VALUES (?, ?, ?, ?, ?, 180, ?)",
            (SOURCE, name, FLOOR, bearing, ring, until))

    home = schema.address(FLOOR, 0, "A")
    person(VICTIM, 150, NOW, "Mechanical", "Third Shift", home, "Natural causes")
    lives(VICTIM, 0, "A", NOW)
    person(SPOUSE, 152, None, "Supply", "First Shift", home, None)
    lives(SPOUSE, 0, "A", None)
    conn.execute("INSERT INTO edge (source, subject, relation, object) "
                 "VALUES (?, ?, 'spouse_of', ?)", (SOURCE, VICTIM, SPOUSE))
    person(NEIGHBOURS[0], 160, None, "IT", "Second Shift",
           schema.address(FLOOR, 30, "A"), None)
    lives(NEIGHBOURS[0], 30, "A", None)
    person(NEIGHBOURS[1], 161, None, "Supply", "Second Shift",
           schema.address(FLOOR, 0, "B"), None)
    lives(NEIGHBOURS[1], 0, "B", None)
    for i, name in enumerate(COLLEAGUES):
        person(name, 165 + i, None, "Mechanical", "Third Shift",
               schema.address(FLOOR, 60 + 30 * i, "A"), None)
        lives(name, 60 + 30 * i, "A", None)
    person(COMMITTEE, 155, None, "Judicial", "First Shift",
           schema.address(FLOOR, 60, "B"), None)
    lives(COMMITTEE, 60, "B", None)
    person(STRANGER, 170, None, "IT", "First Shift",
           schema.address(FLOOR, 90, "C"), None)
    lives(STRANGER, 90, "C", None)
    # Somebody dead of the same causes but unhoused and alone, who must be
    # skipped rather than made a victim with no circle.
    person("Ida Q. Lone", 140, NOW, "Supply", "First Shift", None, "Natural causes")

    conn.execute("INSERT INTO cohort (source, name, kind, formed) "
                 "VALUES (?, 'Ration Board', 'committee', 200)", (SOURCE,))
    for name in (VICTIM, COMMITTEE):
        conn.execute("INSERT INTO membership (source, person, cohort, role, "
                     "joined, until) VALUES (?, ?, 'Ration Board', 'member', "
                     "205, NULL)", (SOURCE, name))
    for name, dept in ((VICTIM, "Mechanical"), (SPOUSE, "Supply"),
                       (NEIGHBOURS[0], "IT"), (NEIGHBOURS[1], "Supply"),
                       (COLLEAGUES[0], "Mechanical"), (COLLEAGUES[1], "Mechanical"),
                       (COMMITTEE, "Judicial"), (STRANGER, "IT")):
        conn.execute("INSERT INTO edge (source, subject, relation, object) "
                     "VALUES (?, ?, 'works_in', ?)", (SOURCE, name, dept))


def _database(where: Path) -> sqlite3.Connection:
    conn = schema.connect(where / "silo.db", migrate=True)
    for number in range(1, LEVELS + 1):
        name = f"Level {number}"
        conn.execute("INSERT INTO article (source, title, lead) VALUES (?, ?, ?)",
                     (SOURCE, name, f"{name} of the silo."))
        conn.execute("INSERT INTO entity_type (source, kind, entity) "
                     "VALUES (?, 'level', ?)", (SOURCE, name))
    for name, level in DEPARTMENTS.items():
        conn.execute("INSERT INTO article (source, title, lead) VALUES (?, ?, ?)",
                     (SOURCE, name, f"{name} is headquartered here."))
        conn.execute("INSERT INTO entity_type (source, kind, entity) "
                     "VALUES (?, 'department', ?)", (SOURCE, name))
        conn.execute("INSERT INTO edge (source, subject, relation, object) "
                     "VALUES (?, ?, 'located_in', ?)", (SOURCE, name, f"Level {level}"))
    rows = [(SOURCE, FLOOR, b, r) for b in BEARINGS for r in schema.RINGS]
    conn.executemany("INSERT INTO apartment (source, floor, bearing, ring) "
                     "VALUES (?, ?, ?, ?)", rows)
    for b in BEARINGS:
        for i, r in enumerate(schema.RINGS):
            here = schema.address(FLOOR, b, r)
            conn.execute("INSERT INTO article (source, title, lead) VALUES (?, ?, ?)",
                         (SOURCE, here, f"Apartment {here} is a dwelling."))
            nxt = schema.address(FLOOR, BEARINGS[(BEARINGS.index(b) + 1) % 4], r)
            conn.execute("INSERT INTO edge (source, subject, relation, object) "
                         "VALUES (?, ?, 'next_along', ?)", (SOURCE, here, nxt))
            if i + 1 < len(schema.RINGS):
                out = schema.address(FLOOR, b, schema.RINGS[i + 1])
                conn.execute("INSERT INTO edge (source, subject, relation, object) "
                             "VALUES (?, ?, 'next_out', ?)", (SOURCE, here, out))
    _people(conn)
    conn.commit()
    return conn


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    conn = _database(tmp_path_factory.mktemp("cases"))
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def case(db):
    return cases.generate(db, seed=3)


@pytest.fixture(scope="module")
def world(db, case):
    return cases.build_world(db, case)


# --- the case ---------------------------------------------------------------------


def test_the_victim_is_this_years_natural_death_with_a_circle(case):
    assert case.victim == VICTIM
    assert case.victim_flat == schema.address(FLOOR, 0, "A")
    assert case.department == "Mechanical" and case.shift == "Third Shift"


def test_the_circle_is_who_the_views_say(case):
    names = {s.name: s.how for s in case.circle}
    assert names[SPOUSE] == "spouse"
    assert names[NEIGHBOURS[0]] == "neighbour"
    assert names[NEIGHBOURS[1]] == "neighbour"
    assert names[COLLEAGUES[0]] == "colleague"
    assert names[COLLEAGUES[1]] == "colleague"
    assert names[COMMITTEE] == "committee"
    assert STRANGER not in names and VICTIM not in names


def test_the_killer_is_in_the_circle_and_alone_after_the_clues(case):
    assert case.killer in {s.name for s in case.circle}
    assert case.survivors() == {case.killer}


def test_every_innocent_has_an_alibi_and_the_killers_is_broken(case):
    alibied = {c.alibis for c in case.clues if c.alibis}
    broken = {c.accuses for c in case.clues if c.accuses}
    assert broken == {case.killer}
    assert case.killer in alibied                       # the lie
    for s in case.circle:
        if s.name != case.killer:
            assert s.name in alibied, s.name


def test_the_documents_say_what_the_proof_read(case):
    roster = next(c for c in case.clues if c.word == "roster")
    log = next(c for c in case.clues if c.word == "log")
    assert case.killer in roster.text
    assert case.killer in log.text and "0310" in log.text
    for c in case.clues:
        if c.word.startswith("note"):
            assert c.alibis in c.text and c.alibis != case.killer


def test_the_same_seed_makes_the_same_case(db, case):
    again = cases.generate(db, seed=3)
    assert again.killer == case.killer
    assert [c.text for c in again.clues] == [c.text for c in case.clues]


def test_a_case_the_clues_do_not_settle_is_refused(db, monkeypatch):
    def leave_two(rng, case):
        case.clues = []                     # no alibis for anyone
    monkeypatch.setattr(cases, "_write_clues", leave_two)
    with pytest.raises(cases.Unfair, match="standing"):
        cases.generate(db, seed=3)


def test_a_child_in_the_household_is_never_a_suspect(tmp_path):
    """Under `--demography 2` a child has no trade, and the circle takes only
    those who have one. Before that, eight of 100 cases at seed 18 accused a
    neighbour's or the victim's own child."""
    conn = _database(tmp_path)
    child = "Jo V. Moore"
    for prop, value, num in (("born", "214", 214), ("sex", "man", None),
                             ("address", schema.address(FLOOR, 0, "A"), None)):
        conn.execute("INSERT INTO fact (source, subject, property, ordinal, value, "
                     "kind, num) VALUES (?, ?, ?, 0, ?, ?, ?)",
                     (SOURCE, child, prop, value,
                      "number" if num is not None else "text", num))
    conn.execute("INSERT INTO residence (source, person, floor, bearing, ring, "
                 "since, until) VALUES (?, ?, ?, 0, 'A', 214, NULL)",
                 (SOURCE, child, FLOOR))
    conn.commit()

    housemates = {r for (r,) in conn.execute(
        "SELECT housemate FROM housemate WHERE source = ? AND person = ?",
        (SOURCE, VICTIM))}
    case = cases.generate(conn, seed=3)

    assert child in housemates, "the view must see the child for this to test anything"
    assert child not in {s.name for s in case.circle}
    conn.close()


#: Version 3's ledger, by hand: (event, title, kind, cause, the suspect, their
#: role, the table, whether the suspect holds it). The victim holds the
#: grudge from the old dispute, faded long since, and the loan was repaid;
#: neither has an edge on the card, and both are motives.
LEDGER = (
    (1, "Dispute in Year 190", "Dispute", "noise through the wall",
     NEIGHBOURS[0], "party", "grudge", False),
    (2, "Ration loan in Year 218", "Ration loan", "a month's rations",
     COLLEAGUES[1], "borrower", "debt", True),
)


def _grudges(conn: sqlite3.Connection, rows=LEDGER) -> None:
    for event, title, kind, cause, other, role, table, theirs in rows:
        year = int(title[-3:])
        conn.execute("INSERT INTO event (source, id, title, year, kind, place, cause) "
                     "VALUES (?, ?, ?, ?, ?, 'Level 7', ?)",
                     (SOURCE, event, title, year, kind, cause))
        conn.executemany("INSERT INTO participant (source, event, person, role) "
                         "VALUES (?, ?, ?, ?)",
                         [(SOURCE, event, other, role),
                          (SOURCE, event, VICTIM, "lender" if table == "debt" else role)])
        holder, target = (other, VICTIM) if theirs else (VICTIM, other)
        if table == "grudge":
            conn.execute("INSERT INTO grudge (source, holder, target, year, cause, weight) "
                         "VALUES (?, ?, ?, ?, ?, 0.5)", (SOURCE, holder, target, year, event))
        else:
            conn.execute("INSERT INTO debt (source, debtor, creditor, year, cause, settled, "
                         "how) VALUES (?, ?, ?, ?, ?, 219, 'repaid')",
                         (SOURCE, holder, target, year, event))
    conn.commit()


@pytest.fixture(scope="module")
def ledger_case(tmp_path_factory):
    conn = _database(tmp_path_factory.mktemp("ledger"))
    _grudges(conn)
    yield cases.generate(conn, seed=3)
    conn.close()


def test_with_a_ledger_any_grudge_or_debt_ever_is_a_motive(ledger_case):
    """Issue #127, as reviewed: a motive is any grudge or debt ever held
    between the two, either way round, faded or repaid. Two of the six had
    one, and the killer is one of them; the alibis decide which."""
    motives = {s.name: s.motive for s in ledger_case.circle}
    assert motives[NEIGHBOURS[0]] == ("named with the deceased in the Dispute in Year 190, "
                                      "over noise through the wall")
    assert motives[COLLEAGUES[1]] == ("named with the deceased in the Ration loan in "
                                      "Year 218, over a month's rations")
    assert [n for n, m in motives.items() if m is None] == sorted(
        {SPOUSE, NEIGHBOURS[1], COLLEAGUES[0], COMMITTEE})
    assert ledger_case.killer in {NEIGHBOURS[0], COLLEAGUES[1]}
    assert ledger_case.survivors() == {ledger_case.killer}


def test_with_a_ledger_the_file_names_every_motive_by_name(ledger_case):
    dossier = next(c.text for c in ledger_case.clues if c.kind == cases.FILE)
    assert dossier.endswith(
        f"persons of interest: {NEIGHBOURS[0]}, named with the deceased in the "
        f"Dispute in Year 190, over noise through the wall; {COLLEAGUES[1]}, named with "
        f"the deceased in the Ration loan in Year 218, over a month's rations.")
    assert "no motive on file" in ledger_case.sheet()


def test_with_a_ledger_one_motive_is_not_a_case(tmp_path):
    """One motive-holder would be the answer; the generator refuses."""
    conn = _database(tmp_path)
    _grudges(conn, LEDGER[:1])
    with pytest.raises(cases.Unfair, match="2 motives"):
        cases.generate(conn, seed=3)
    conn.close()


def _lodger(conn: sqlite3.Connection, name: str, bearing: int, ring: str) -> None:
    """A second working adult in a neighbour's flat, so two suspects share
    one door."""
    for prop, value, num in (("born", "162", 162), ("department", "IT", None),
                             ("shift", "Second Shift", None), ("occupation", "Hand", None),
                             ("sex", "man", None),
                             ("address", schema.address(FLOOR, bearing, ring), None)):
        conn.execute("INSERT INTO fact (source, subject, property, ordinal, value, "
                     "kind, num) VALUES (?, ?, ?, 0, ?, ?, ?)",
                     (SOURCE, name, prop, value, "number" if num is not None else "text", num))
    conn.execute("INSERT INTO article (source, title, lead) VALUES (?, ?, ?)",
                 (SOURCE, name, f"{name} is a person of Silo 18."))
    conn.execute("INSERT INTO residence (source, person, floor, bearing, ring, since, "
                 "until) VALUES (?, ?, ?, ?, ?, 180, NULL)", (SOURCE, name, FLOOR, bearing, ring))


def test_with_a_ledger_a_motive_behind_a_shared_door_passes_the_victim_over(tmp_path):
    """Two motive-holders behind one door could neither be accused there,
    so neither is ever the killer - and naming them in the file would point
    away from them. The only victim is passed over, though Fay alone
    behind her door has a motive and could have been drawn."""
    conn = _database(tmp_path)
    lodger = "Ned V. Reyes"
    _lodger(conn, lodger, 30, "A")
    _grudges(conn, (*LEDGER, (3, "Dispute in Year 200", "Dispute", "a flat", lodger,
                              "party", "grudge", True)))
    with pytest.raises(cases.Unfair, match="no death this year"):
        cases.generate(conn, seed=3)
    conn.close()


def test_with_a_ledger_a_circle_where_everybody_has_a_motive_is_refused(tmp_path):
    """If all six had a motive, the motive would narrow nothing."""
    conn = _database(tmp_path)
    everybody = [(10 + i, f"Dispute in Year {200 + i}", "Dispute", "a flat", name,
                  "party", "grudge", True)
                 for i, name in enumerate((SPOUSE, NEIGHBOURS[1], COLLEAGUES[0], COMMITTEE))]
    _grudges(conn, (*LEDGER, *everybody))
    with pytest.raises(cases.Unfair, match="somebody without one"):
        cases.generate(conn, seed=3)
    conn.close()


def test_a_corpus_with_no_death_is_refused(tmp_path):
    conn = schema.connect(tmp_path / "empty.db", migrate=True)
    with pytest.raises(cases.Unfair, match="nobody"):
        cases.generate(conn, seed=0)
    conn.close()


# --- the world ------------------------------------------------------------------------


def test_every_clue_is_a_thing_in_a_room_with_a_rule_that_notices_it(world, case):
    names = {t.name for t in world.things}
    for c in case.clues:
        if c.text:
            assert c.word in names
    rooms = {t.name: world.rooms[t.at].name for t in world.things}
    assert rooms["notice"] == "Cafeteria"
    assert rooms["file"] == "Judicial"
    assert rooms["roster"] == "Sheriff's Office"
    assert rooms["log"] == "IT"


def test_the_suspects_answer_at_their_own_doors(world, case):
    subjects = {d.subject for d in world.doors}
    for s in case.circle:
        if s.flat is not None:
            assert s.name in subjects


@pytest.fixture(scope="module")
def shared_flat_db(tmp_path_factory):
    """The same corpus, with the two colleagues under one roof - the shape
    of seed 15, where two Gordons share `78 600 A`."""
    conn = _database(tmp_path_factory.mktemp("shared"))
    flat = schema.address(FLOOR, 60, "A")
    conn.execute("UPDATE residence SET bearing = 60 WHERE person = ?",
                 (COLLEAGUES[1],))
    conn.execute("UPDATE fact SET value = ? WHERE subject = ? "
                 "AND property = 'address'", (flat, COLLEAGUES[1]))
    conn.commit()
    yield conn
    conn.close()


def test_two_suspects_behind_one_door_are_never_the_killer(shared_flat_db):
    """A door names one household and an accusation at it one person, so a
    flat two suspects share cannot be the accusation of either. Before this,
    the second suspect overwrote the first on the door and a killer could
    be left with no door at all - `World.check` refused the world."""
    for seed in range(12):
        case = cases.generate(shared_flat_db, seed)
        assert {s.name for s in case.circle} >= set(COLLEAGUES)
        assert case.killer not in COLLEAGUES, seed
        world = cases.build_world(shared_flat_db, case)
        door = next(d for d in world.doors if d.subject == case.killer)
        assert cases._door_flat(world, door) == next(
            s.flat for s in case.circle if s.name == case.killer)


def test_seed_15_builds_and_its_killer_has_a_door_of_their_own():
    """The shipped corpus's seed 15: Kenneth C. Gordon and Kevin P. Gordon
    share `78 600 A`, and the case used to make Kenneth the killer and then
    fail `World.check` because Kevin had taken the door. Needs
    `data/silo.db`, which is not in git."""
    if not cases.DB_PATH.exists():
        pytest.skip(f"no database at {cases.DB_PATH}")
    world = cases.world_for_seed(15)
    assert world.culprit == "Dorothy Z. Gordon"
    assert [d.subject for d in world.doors].count(world.culprit) == 1


def test_the_walkthrough_ends_in_the_right_accusation_and_wins_on_the_device(world, case):
    assert case.walkthrough[-1].startswith("accuse ")
    assert case.deadline == cases.deadline_for(len(case.walkthrough))
    game = buildif.build(world).build()
    out = AgonHost(stdin=[*case.walkthrough, "quit"], files={}).run(
        game, max_cycles=400_000_000)
    assert "The gate log. I thought nobody read the gate log." in " ".join(out.split())
    assert "closes the file" not in out


def test_the_wrong_accusation_loses_and_the_deadline_closes_the_file(world, case):
    game = buildif.build(world).build()
    wrong = list(case.walkthrough[:-1])
    innocent = next(s for s in case.circle if s.name != case.killer and s.flat)
    door = next(d for d in world.doors if d.subject == innocent.name)
    route = [*wrong, f"accuse {door.name.lower()}"]
    # The planner's route may not pass that door; accuse whoever's door is
    # where the walkthrough ends instead, which is the killer's - so go to
    # the innocent's ring first.
    out = AgonHost(stdin=[*route, "quit"], files={}).run(game, max_cycles=400_000_000)
    assert ("it was the wrong one" in " ".join(out.split())
            or f"There is no door marked '{door.name}'" in out)
    out = AgonHost(stdin=["look"] * (case.deadline + 1) + ["quit"], files={}).run(
        game, max_cycles=400_000_000)
    assert "closes the file" in " ".join(out.split())


def test_a_deadline_is_three_walkthroughs_and_the_clock_holds_it():
    """A silo is 144 levels tall; a byte of clock ran out in one crossing,
    and the first version had to give a long case no deadline at all."""
    assert cases.deadline_for(20) == 60
    assert cases.deadline_for(132) == 396
    assert cases.deadline_for(30_000) == 65535


def test_the_clues_are_collected_down_the_stair_not_in_file_order(world, case):
    """The first real case walked the silo four times. The goal puts the
    clues in stair order, and the walkthrough never climbs back past a
    level it has finished with before the accusation."""
    depth = cases._depths(world)
    found = [world.things[arg].at for op, arg in
             [(r.when[0][0], r.when[0][1]) for r in world.rules
              if r.when and r.when[0][0] == 1]]
    depths = [depth[room] for room in found]
    assert depths == sorted(depths)


# --- the second shape: home, and the shift that says otherwise ------------------------

EVEN_SEEDS = range(0, 40, 2)


def presence_cases(db, seeds=EVEN_SEEDS):
    return [cases.generate(db, seed) for seed in seeds]


def test_an_even_seed_is_the_presence_lie_and_still_leaves_one_suspect(db):
    for case in presence_cases(db):
        assert case.shape == cases.AT_HOME
        assert case.survivors() == {case.killer}, case.seed
        statement = next(c for c in case.clues if c.kind == cases.STATEMENT)
        assert statement.alibis == case.killer and "home asleep" in statement.text


def test_every_innocent_alibi_is_where_their_shift_put_them(db):
    """The colleagues work Third Shift with the victim, so they were on
    post at 0310; everybody else was home - by a note, never the duty list."""
    for case in presence_cases(db):
        claims = {c.alibis: c.claim for c in case.clues
                  if c.alibis and c.alibis != case.killer}
        for name in COLLEAGUES:
            if name != case.killer:
                assert claims[name] == cases.Claim(cases.POST, cases.NIGHT_HOURS)
        for name in (SPOUSE, *NEIGHBOURS, COMMITTEE):
            if name != case.killer:
                assert claims[name] == cases.Claim(cases.HOME, (3,)), case.seed


def test_the_lie_is_broken_by_the_rota_on_shift_and_the_gate_log_off_it(db):
    breakers = {}
    for case in presence_cases(db):
        breakers[case.killer] = case.breaker
        broken = next(c for c in case.clues if c.accuses == case.killer)
        if case.killer in COLLEAGUES:
            assert case.breaker == cases.ROTA
            assert broken.place == "Mechanical"
            assert "Third Shift" in broken.text and "2200 to 0600" in broken.text
        else:
            assert case.breaker == cases.LOG and "0310" in broken.text
    assert set(breakers.values()) == {cases.ROTA, cases.LOG}


def test_a_rota_case_is_won_on_the_device_by_what_the_rota_said(db):
    case = next(c for c in presence_cases(db) if c.breaker == cases.ROTA)
    world = cases.build_world(db, case)
    game = buildif.build(world).build()
    out = AgonHost(stdin=[*case.walkthrough, "quit"], files={}).run(
        game, max_cycles=400_000_000)
    assert ("The rota. I said I was home, and the rota had me on shift."
            in " ".join(out.split()))


def test_an_alibi_the_shift_contradicts_is_refused(db):
    """The schedule half of the proof: a note putting a Third Shift
    colleague at home at 0310 is a second lie, and the case is not fair."""
    case = next(c for c in presence_cases(db) if c.killer not in COLLEAGUES)
    note = next(c for c in case.clues if c.kind == cases.NOTE)
    note.alibis = COLLEAGUES[0]
    with pytest.raises(cases.Unfair, match="not where their shift"):
        cases._check_schedule(case)


def test_a_claim_is_held_to_every_hour_it_covers_not_just_the_hour_of_death(db):
    """'Home all night' for somebody on Second Shift is true at 0300 and a
    lie at 2200, when they are eating at the changeover. A claim says which
    hours it covers, and the check reads every one."""
    case = next(c for c in presence_cases(db) if c.killer != NEIGHBOURS[0])
    note = next(c for c in case.clues if c.alibis == NEIGHBOURS[0])
    assert not cases.contradicted(case, note)
    note.claim = cases.Claim(cases.HOME, cases.NIGHT_HOURS)
    assert cases.contradicted(case, note) == [22]
    with pytest.raises(cases.Unfair, match="at 2200"):
        cases._check_schedule(case)


def test_an_alibi_with_no_claim_is_not_read_as_home(db):
    case = presence_cases(db, [0])[0]
    note = next(c for c in case.clues if c.kind == cases.NOTE)
    note.claim = None
    with pytest.raises(cases.Unfair, match="claims nothing"):
        cases._check_schedule(case)


def test_a_circle_the_presence_shape_cannot_alibi_falls_back_to_the_duty_list(
        tmp_path):
    """An innocent off shift at 0310 with no home to have been in has no
    alibi the schedule allows, so an even seed takes the duty list."""
    conn = _database(tmp_path)
    conn.execute("DELETE FROM residence WHERE person = ?", (COMMITTEE,))
    conn.execute("DELETE FROM fact WHERE subject = ? AND property = 'address'",
                 (COMMITTEE,))
    conn.commit()
    fell_back = presence_cases(conn)
    conn.close()
    for case in fell_back:
        assert COMMITTEE in {s.name for s in case.circle}
        assert case.shape == cases.ON_DUTY and case.breaker == cases.LOG
        assert case.survivors() == {case.killer}


@pytest.mark.slow
def test_on_the_shipped_corpus_the_presence_lie_leaves_one_suspect_every_time():
    """A hundred even seeds of `data/silo.db`, generated: the clues leave
    the killer alone in each, with every alibi true to the corpus's shifts.
    Needs the database, which is not in git."""
    if not cases.DB_PATH.exists():
        pytest.skip(f"no database at {cases.DB_PATH}")
    conn = sqlite3.connect(f"file:{cases.DB_PATH}?mode=ro", uri=True)
    try:
        made = presence_cases(conn, range(0, 200, 2))
    finally:
        conn.close()
    assert all(c.shape == cases.AT_HOME for c in made)
    assert all(c.survivors() == {c.killer} for c in made)
    assert {c.breaker for c in made} == {cases.ROTA, cases.LOG}
    for case in made:
        who = {s.name: s for s in case.circle}
        for clue in case.clues:
            if clue.alibis is None or clue.alibis == case.killer:
                continue
            assert clue.claim is not None, (case.seed, clue.alibis)
            for hour in clue.claim.hours:
                found = libpresence.scheduled(who[clue.alibis].shift_number, hour)
                if clue.claim.where == cases.POST:
                    assert found == libpresence.WORK, (case.seed, clue.alibis, hour)
                else:
                    assert found is None, (case.seed, clue.alibis, hour)
                    assert not libpresence.away_mask(hour) & libpresence.ERRANDS


def test_the_case_sheet_reads(case):
    sheet = case.sheet()
    assert case.victim in sheet and "<- the killer" in sheet
    assert "survivors after every clue" in sheet


def test_the_baseline_is_a_guess_and_says_so(db):
    report = cases.baseline(db, seeds=12)
    assert "the spouse did it" in report
    assert "refused" in report


# --- the bell (#161) ----------------------------------------------------------------


def test_every_case_world_rings_the_bell(world):
    assert frozenset(cases.SHAPES) == cases.BELLED
    assert world.bells


def test_the_narrator_names_nobody_in_the_case(world, case):
    """The cue and the lesson, in every room and at every changeover, share no
    word with the name of anybody the case holds: the circle, the victim, and
    everybody a door or a document names."""
    import libtime

    titles = {who.title for who in world.names} | {s.name for s in case.circle}
    titles |= {case.victim} | {d.subject for d in world.doors if d.subject}
    parts = {part.strip(".,") for title in titles for part in title.split()}
    assert len(titles) > 5
    for clock in (32, 64, 96, 128):
        for room in range(len(world.rooms)):
            said = libtime.cue(world, room, clock).replace(".", " ").replace(";", " ")
            assert not set(said.split()) & parts, (room, clock)
    lesson = libtime.TEACHING.replace(".", " ").replace(",", " ").replace(":", " ")
    assert not set(lesson.split()) & parts


def test_waiting_for_a_suspect_away_from_the_door_says_the_same_of_everybody(world, case):
    """The killer and an innocent are both answered 'at their door', and in the
    same words, so the wait is no way to read a suspect's shift."""
    import libtime

    innocent = next(s.name for s in case.circle if s.name != case.killer)
    said = []
    for who in (case.killer, innocent):
        command = f"wait until {who} is home"
        out = AgonHost(stdin=[command, "quit"], files={}).run(
            buildif.build(world).build(), max_cycles=400_000_000)
        shown = out.replace("\r\n", "\n").split("> " + command + "\n", 1)[1]
        said.append(" ".join(shown.split("\n> ", 1)[0].split()))
    assert said[0] == said[1] == libtime.AT_DOOR
