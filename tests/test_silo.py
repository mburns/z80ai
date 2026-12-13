"""The synthetic silo corpus: is it coherent, and does the graph agree with it?

Two different jobs, and keeping them apart is the point of this file.

**Is the corpus coherent** - nobody is their own ancestor, no parent died
before their child was born, no tenancy begins after the archive is dated.
These are properties of the simulation, and they are checked here because a
generator is the one place a bug produces data that looks perfectly fine.

**Do the three readings agree** - the `edge` graph that `libgraph` walks, the
SQL views in `schema.py`, and the `fact`/`residence`/`membership` tables.
Neighbours are the sharpest of these: the graph reaches them by following
`next_along` and `next_out`, and the view finds them by arithmetic on the
bearings. Two implementations of one idea, written to disagree if either is
wrong.

The corpus is built once per session at 600 people rather than 10,000. Same
seven generations, same shape, about a fifth of a second. It is built once
per `--demography`, and every invariant here holds for all three; the checks
only version 2 passes - the ones issue #125 is about - come next, and the
ones version 3's history adds (issue #126) are at the end. Under version 3
600 is the living, about 2,300 people in all, and it takes about a second.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sqlite3
from pathlib import Path
from random import Random

import pytest

pytest.importorskip("faker", reason="pip install -r data/silo/requirements.txt")

REPO = Path(__file__).resolve().parent.parent
PEOPLE = 600
SEED = 5


#: demography -> (generate, schema, connection, world). Each corpus is built
#: once per session however many fixtures ask for it.
_BUILT: dict[int, tuple] = {}


def _corpus(tmp_path_factory, demography: int):
    """Generate a small corpus, and hand back (module, module, connection)."""
    import sys

    if demography in _BUILT:
        return _BUILT[demography][:3]
    for path in (str(REPO), str(REPO / "data" / "silo")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import generate
    import schema

    db_path = tmp_path_factory.mktemp(f"silo-v{demography}") / "silo.db"
    world = generate.populate(Random(SEED), SEED, PEOPLE, demography)
    db = schema.connect(db_path, migrate=True)
    generate.write(db, world, SEED)
    db.row_factory = sqlite3.Row
    _BUILT[demography] = (generate, schema, db, world)
    return generate, schema, db


@pytest.fixture(scope="session", params=[1, 2, 3], ids=["v1", "v2", "v3"])
def silo(tmp_path_factory, request):
    """The corpus under each demography in turn."""
    return _corpus(tmp_path_factory, request.param)


@pytest.fixture(scope="session")
def silo_v2(tmp_path_factory):
    return _corpus(tmp_path_factory, 2)


@pytest.fixture(scope="session")
def silo_v3(tmp_path_factory):
    return _corpus(tmp_path_factory, 3)


@pytest.fixture(scope="session")
def modules():
    """`generate` and `schema`, for the tests that read no corpus."""
    import sys

    for path in (str(REPO), str(REPO / "data" / "silo")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import generate
    import schema

    return generate, schema


@pytest.fixture(scope="session")
def planted(tmp_path_factory):
    """The same corpus with contradictions in it, and the key that says which.

    A separate fixture rather than a flag on the one above, because every other
    test in this file asserts the corpus is coherent and they all have to keep
    passing - planting is off by default for exactly that reason.
    """
    import sys

    for path in (str(REPO), str(REPO / "data" / "silo")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import generate
    import plant
    import schema

    rng = Random(SEED)
    world = generate.populate(rng, SEED, PEOPLE)
    anomalies = plant.plant(rng, world, 4)     # one of each kind
    db_path = tmp_path_factory.mktemp("planted") / "silo.db"
    db = schema.connect(db_path, migrate=True)
    generate.write(db, world, SEED, planted=len(anomalies))
    db.row_factory = sqlite3.Row
    return anomalies, db


def test_a_count_label_names_the_end_the_subjects_come_from(modules):
    """`resolve` decides who a question is worth asking about, and a count runs
    backwards: "how many children does X have" counts `child_of` records
    pointing *at* X, so X has to be an object of that relation rather than a
    subject of it.

    `count_child_of` and `born_on count_born_on` now ship, so this pins the
    reading rather than reserving it. The walkability test below is what checks
    they reach the card; this checks they point the right way, which nothing
    downstream would notice - a count drawn from subjects rather than objects
    trains the classifier on people who have no children and teaches it the
    phrasing against an answer of nought.
    """
    import sys

    if str(REPO / "data" / "silo") not in sys.path:  # pragma: no cover
        sys.path.insert(0, str(REPO / "data" / "silo"))
    import relationpaths

    import libgraph

    have = {"child_of", "born_on"}
    assert relationpaths.resolve("count_child_of", have) == ("child_of", True)
    assert relationpaths.resolve("child_of", have) == ("child_of", False)
    assert relationpaths.resolve("count_born_on", have) == ("born_on", True)
    assert libgraph.COUNT == "count_"


def test_planting_is_off_unless_asked_for(silo):
    """Every measurement in `data/silo/README.md` was taken on a corpus with
    none of this in it."""
    _, _, db = silo
    assert db.execute("SELECT value FROM meta WHERE key = 'silo.planted'"
                      ).fetchone()[0] == "0"


def test_an_impossible_father_is_planted_exactly_once_each(planted):
    """The invariant `test_no_parent_died_before_their_child_was_born` asserts
    is the detector, and the count has to match the key exactly.

    It did not at first, twice. Moving a death earlier makes every child born
    after it impossible, so aiming at a random child planted three and created
    ten; and the purge moved deaths earlier too, which made four more that were
    indistinguishable from the planted ones.
    """
    anomalies, db = planted
    want = {a.subject for a in anomalies if a.kind == "impossible_father"}
    found = {r["name"] for r in db.execute(
        "SELECT c.name FROM edge e "
        "JOIN person c ON c.source = e.source AND c.name = e.subject "
        "JOIN person p ON p.source = e.source AND p.name = e.object "
        "WHERE e.relation = 'father_is' AND p.died IS NOT NULL "
        "AND p.died < c.born")}
    assert found == want


def test_an_altered_record_disagrees_with_the_graph_and_nothing_else_does(planted):
    """The `fact` table and the `edge` table are written from one pass, so they
    cannot disagree unless somebody made them - which is what a falsified
    record looks like from the inside."""
    anomalies, db = planted
    want = {a.subject for a in anomalies if a.kind == "altered_parentage"}
    found = {r["name"] for r in db.execute(
        "SELECT p.name FROM person p JOIN edge e "
        "ON e.source = 'silo' AND e.subject = p.name AND e.relation = 'father_is' "
        "WHERE p.father <> e.object")}
    assert found == want


def test_an_outdated_residence_is_a_dead_tenant_the_census_still_houses(planted):
    """`test_the_graph_carries_the_present_and_the_table_carries_the_history`
    is the detector: the dead have no `lives_at` edge and a closed residence
    row. Here exactly one of them has both, and it is the one in the key."""
    anomalies, db = planted
    want = {a.subject for a in anomalies if a.kind == "outdated_residence"}
    housed = {r["name"] for r in db.execute(
        "SELECT p.name FROM person p JOIN edge e ON e.source = p.source "
        "AND e.subject = p.name AND e.relation = 'lives_at' "
        "WHERE p.died IS NOT NULL")}
    open_rows = {r["name"] for r in db.execute(
        "SELECT p.name FROM person p JOIN residence r ON r.source = p.source "
        "AND r.person = p.name WHERE p.died IS NOT NULL AND r.until IS NULL")}
    assert housed == want and open_rows == want and len(want) == 1


def test_the_key_is_beside_the_database_and_not_in_it(planted, tmp_path):
    """Answers in the corpus would be answers a player could query for."""
    import plant

    anomalies, db = planted
    key = tmp_path / "silo.key.json"
    plant.write_key(key, anomalies, SEED)
    assert json.loads(key.read_text())["planted"] == len(anomalies)

    tables = {r[0] for r in db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert not any("anomal" in t or "planted" in t or "key" in t for t in tables)


def test_the_database_is_internally_consistent(silo):
    _, _, db = silo
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_every_address_matches_its_generated_column(silo):
    """The writer formats an address in Python; the table formats it in SQL.

    Two implementations exist because the writer needs the string before the
    row does. Nothing but this test says they agree, and an address that
    disagrees is invisible - both spellings look like addresses.
    """
    _, schema, db = silo
    rows = db.execute("SELECT floor, bearing, ring, address FROM apartment "
                      "WHERE source = ?", (schema.SOURCE,)).fetchall()
    assert rows
    wrong = [r["address"] for r in rows
             if schema.address(r["floor"], r["bearing"], r["ring"]) != r["address"]]
    assert wrong == []


def test_the_address_format_is_the_one_that_was_asked_for(modules):
    """`FLOOR TIME RING` - "42 600 A" is floor 42, six o'clock, inner ring."""
    _, schema = modules
    assert schema.address(42, 360, "A") == "42 600 A"
    assert schema.address(1, 0, "C") == "1 1200 C"
    assert schema.address(144, 690, "B") == "144 1130 B"


def test_nobody_is_their_own_ancestor(silo):
    """A cycle in the pedigree would make the recursive view run forever."""
    _, _, db = silo
    assert db.execute("SELECT COUNT(*) FROM ancestor "
                      "WHERE person = ancestor").fetchone()[0] == 0


def test_no_parent_died_before_their_child_was_born(silo):
    _, _, db = silo
    assert db.execute(
        "SELECT COUNT(*) FROM edge e "
        "JOIN person c ON c.source = e.source AND c.name = e.subject "
        "JOIN person p ON p.source = e.source AND p.name = e.object "
        "WHERE e.relation = 'child_of' AND p.died IS NOT NULL "
        "AND p.died < c.born").fetchone()[0] == 0


def test_the_archive_records_nothing_from_the_future(silo):
    """Births and tenancies both stop at the present year.

    This one has bitten: seven generations at 22-34 years apart run past year
    200, and with the archive dated 175 the youngest generation was born in the
    future, alive, and living in flats they had not moved into - which made
    them neighbours of people they had never met.
    """
    generate, _, db = silo
    assert db.execute("SELECT COUNT(*) FROM person WHERE born >= ?",
                      (generate.NOW,)).fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM residence WHERE since > ?",
                      (generate.NOW,)).fetchone()[0] == 0


def test_the_graph_carries_the_present_and_the_table_carries_the_history(silo):
    """`lives_at` is for the living; `residence` is for everyone.

    A deliberate asymmetry rather than an oversight, so it is worth a test that
    fails if either half drifts: the graph has no notion of time, and "who
    lives next door" answered across two centuries of occupants is wrong rather
    than merely broad.
    """
    _, schema, db = silo
    living_with_edge = db.execute(
        "SELECT COUNT(*) FROM person p WHERE p.died IS NULL AND NOT EXISTS ("
        " SELECT 1 FROM edge e WHERE e.source = p.source AND e.subject = p.name"
        " AND e.relation = 'lives_at')").fetchone()[0]
    dead_with_edge = db.execute(
        "SELECT COUNT(*) FROM person p JOIN edge e ON e.source = p.source "
        "AND e.subject = p.name AND e.relation = 'lives_at' "
        "WHERE p.died IS NOT NULL").fetchone()[0]
    assert (living_with_edge, dead_with_edge) == (0, 0)
    assert db.execute("SELECT COUNT(*) FROM residence WHERE source = ?",
                      (schema.SOURCE,)).fetchone()[0] > 0


def test_the_ring_edges_and_the_bearing_arithmetic_find_the_same_neighbours(silo):
    """The graph walks `next_along`; the view subtracts bearings.

    The whole reason adjacency is stored as edges is that an eZ80 has no
    modulo, so the arithmetic happens once at build time. If the two ever
    disagree, the device is wrong and nothing else would say so.
    """
    _, schema, db = silo
    walked = {(r["subject"], r["object"]) for r in db.execute(
        "SELECT subject, object FROM edge WHERE source = ? "
        "AND relation IN ('next_along', 'next_out')", (schema.SOURCE,))}
    assert walked

    computed: set[tuple[str, str]] = set()
    dwellings = {(r["floor"], r["bearing"], r["ring"]) for r in db.execute(
        "SELECT floor, bearing, ring FROM apartment WHERE source = ?",
        (schema.SOURCE,))}
    for floor, bearing, ring in dwellings:
        along = (floor, (bearing + schema.BEARING_STEP) % schema.CLOCK, ring)
        if along in dwellings:
            computed.add((schema.address(floor, bearing, ring),
                          schema.address(*along)))
        index = schema.RINGS.index(ring)
        if index + 1 < len(schema.RINGS):
            out = (floor, bearing, schema.RINGS[index + 1])
            if out in dwellings:
                computed.add((schema.address(floor, bearing, ring),
                              schema.address(*out)))
    assert walked == computed


def test_the_neighbour_view_never_pairs_people_who_missed_each_other(silo):
    """Overlapping tenancies, or they are not neighbours.

    2,088 flats hold 10,000 people across the corpus's whole history, so a flat
    has several successive households and "same floor, next door along" without
    a date is a claim about the building.
    """
    _, _, db = silo
    assert db.execute(
        "SELECT COUNT(*) FROM neighbour n "
        "JOIN residence a ON a.person = n.person "
        "JOIN residence b ON b.person = n.neighbour "
        "WHERE a.since > coalesce(b.until, 1000000) "
        "   OR b.since > coalesce(a.until, 1000000)").fetchone()[0] == 0


def test_the_sibling_view_agrees_with_the_parent_edges(silo):
    """Half-siblings share one parent and full siblings share two.

    Checked against a second count taken straight off `child_of`, because the
    `shared_parents` column is what tells the two apart and an aggregate that
    is quietly wrong looks exactly like an aggregate that is right.
    """
    _, schema, db = silo
    parents: dict[str, set[str]] = {}
    for subject, obj in db.execute(
            "SELECT subject, object FROM edge WHERE source = ? "
            "AND relation = 'child_of'", (schema.SOURCE,)):
        parents.setdefault(subject, set()).add(obj)
    for row in db.execute("SELECT person, sibling, shared_parents FROM sibling "
                          "WHERE source = ? LIMIT 400", (schema.SOURCE,)):
        shared = parents[row["person"]] & parents[row["sibling"]]
        assert len(shared) == row["shared_parents"]
        assert 1 <= row["shared_parents"] <= 2


def test_a_class_list_and_a_class_edge_say_the_same_thing(silo):
    """`membership` and `class_is` are written from the same enrolment.

    They came apart once: a child who died before six was given a class edge,
    and the matching membership row failed its own `until >= joined` check and
    was dropped by an `INSERT OR IGNORE` without a word.
    """
    _, schema, db = silo
    assert db.execute(
        "SELECT COUNT(*) FROM edge e WHERE e.source = ? AND e.relation = 'class_is'"
        " AND NOT EXISTS (SELECT 1 FROM membership m WHERE m.source = e.source"
        " AND m.person = e.subject AND m.cohort = e.object)",
        (schema.SOURCE,)).fetchone()[0] == 0


def founders_reached(libgraph, schema, db) -> dict[int, set[bool]]:
    """Which generations reach their founder, at whatever limit is in force."""
    reached: dict[int, set[bool]] = {}
    for row in db.execute(
            "SELECT name, generation FROM person WHERE source = ? "
            "AND generation > 0 ORDER BY name", (schema.SOURCE,)):
        answer = libgraph.follow(db, schema.SOURCE, row["name"],
                                 ["founding_father"])
        reached.setdefault(row["generation"], set()).add(answer.complete)
    return reached


def test_every_generation_now_reaches_its_founder(silo):
    """Seven cohorts, and a limit of eight examines enough to answer them all.

    This used to stop at generation 5 and assert that 6 fell one short. The
    limit went to 8 because importing Wikidata's containment made *Wikipedia's*
    chains longer, and this corpus came along for the ride: generation g is
    exactly g hops from its founder, so eight covers every generation there is.
    """
    import libgraph

    _, schema, db = silo
    assert libgraph.CLIMB["founding_father"] == ("father_is", "founder")
    reached = founders_reached(libgraph, schema, db)
    assert reached, "no generations to check"
    within = libgraph.CLIMB_LIMIT - 1
    for generation, complete in sorted(reached.items()):
        assert complete == ({True} if generation <= within else {False}), generation
    # A limit of n examines n values and permits n - 1 hops, so the drawn
    # corpora no longer reach it. That is worth asserting rather than
    # assuming: if versions 1 or 2 ever grow an eighth cohort, this says so.
    # Version 3 is lived for 220 years and runs ten or eleven generations
    # deep, and the limit is visible again there.
    db_version = int(db.execute("SELECT value FROM meta WHERE key = 'silo.demography'"
                                ).fetchone()[0])
    assert (max(reached) > within) == (db_version == 3)


def test_extra_wordings_train_without_moving_what_is_scored(silo):
    """The property the whole phrasing measurement rests on.

    `relationpaths.EXTRA` exists to ask whether more grammar is worth anything,
    and the answer is only meaningful if both arms are scored on the same
    questions. It broke once already and did not announce itself: drawing the
    extra wordings' subjects from the shared `Random` advanced it, so every
    path after the first extended one shuffled differently and reserved
    different wordings, while both arms still looked like they held out three
    apiece.

    Held-out *order* is allowed to differ - `shuffle(train)` consumes randomness
    in proportion to the training set, which is longer in one arm - and order is
    not something a score can see.
    """
    import sys

    if str(REPO / "data" / "silo") not in sys.path:  # pragma: no cover
        sys.path.insert(0, str(REPO / "data" / "silo"))
    import relationpaths

    _, schema, db = silo
    have = {r for (r,) in db.execute(
        "SELECT DISTINCT relation FROM edge WHERE source = ?", (schema.SOURCE,))}

    plain, plain_unseen = relationpaths.build(db, have, 2, 3, 0, extra=False)
    more, more_unseen = relationpaths.build(db, have, 2, 3, 0, extra=True)

    assert sorted(plain_unseen) == sorted(more_unseen)
    assert set(plain) < set(more), "the extra arm must only ever add rows"
    assert len(more) - len(plain) == 2 * sum(
        len(v) for v in relationpaths.EXTRA.values())

    # And the same for a *subset*, which is how the three-arm run works: each
    # arm grows a different group and all three must be scored on one set.
    first, first_unseen = relationpaths.build(
        db, have, 2, 3, 0, extra=relationpaths.FIRST_FIVE)
    assert sorted(first_unseen) == sorted(plain_unseen)
    assert set(plain) < set(first) < set(more)
    groups = (relationpaths.FIRST_FIVE, relationpaths.SECOND_FIVE,
              relationpaths.REMAINING_TEN)
    for i, group in enumerate(groups):
        for other in groups[i + 1:]:
            assert group.isdisjoint(other)
    assert set(relationpaths.EXTRA) == set().union(*groups)

    # And nothing in EXTRA may be reserved, which is the other half of why it
    # is not simply appended to PATHS.
    written = {w for v in relationpaths.EXTRA.values() for w in v}
    assert not {q for q, _ in more_unseen} & written


def test_every_answerable_path_ends_on_the_same_grammar(modules):
    """Twenty-one trained wordings apiece, by two different routes.

    Six paths were taken to twenty-four *inside* `PATHS` by the prefix repair
    and hold out three of those; the other twenty hold out three of twelve and
    take another twelve from `EXTRA`. Both arrive at twenty-one, and the
    measurement that says growth is worth something only holds if they do -
    a class left on nine is not merely behind, it loses five points to its
    neighbours having grown.

    `refuse` is exempt: it has forty-eight wordings of its own and is four
    question shapes rather than one.
    """
    import sys

    if str(REPO / "data" / "silo") not in sys.path:  # pragma: no cover
        sys.path.insert(0, str(REPO / "data" / "silo"))
    import relationpaths

    import libgraphcard

    for path, wordings in relationpaths.PATHS.items():
        if path == libgraphcard.REFUSE_PATH:
            continue
        trained = len(wordings) - 3 + len(relationpaths.EXTRA.get(path, ()))
        assert trained == 21, f"{path} trains on {trained} wordings, not 21"


def test_a_year_sorts_by_document_id_and_not_by_its_title(silo):
    """What makes ranking reachable, and it is not written down in the schema.

    `libgraph.extreme` finds the oldest person in a group by comparing the
    document ids of their birth years, because a 24-bit compare is the only
    comparison the eZ80 has. That gives chronological order only because
    `generate.write` emits year articles in ascending order and ids follow
    insertion.

    Sorting the same titles as *text* does not: `Year 100` comes before
    `Year 11`, which comes before `Year 2`. So a build that ever assigned ids
    by title would leave every ranking question confidently wrong with nothing
    to show for it, and this is the assertion that would fail instead.
    """
    _, schema, db = silo
    rows = db.execute(
        "SELECT id, title FROM article WHERE source = ? AND title LIKE 'Year %' "
        "ORDER BY id", (schema.SOURCE,)).fetchall()
    assert rows, "no year articles; born_in_year has nothing to point at"

    years = [int(title.split()[1]) for _, title in rows]
    assert years == sorted(years), "document ids do not ascend with the year"

    # The other half of the point: text order would have been wrong, so the
    # property above is a real decision and not a tautology.
    by_text = [int(t.split()[1]) for _, t in sorted(rows, key=lambda r: r[1])]
    assert by_text != sorted(by_text)


def test_the_eldest_of_a_group_is_a_scan_and_a_compare(silo):
    """A maximum was listed as out of reach and is not, for the same reason a
    count was not: the reverse table is sorted, so a group is contiguous."""
    import libgraph

    _, schema, db = silo
    who, crew = db.execute(
        "SELECT subject, object FROM edge WHERE source = ? AND relation = "
        "'crew_is' LIMIT 1", (schema.SOURCE,)).fetchone()

    members = {p for (p,) in db.execute(
        "SELECT subject FROM edge WHERE source = ? AND relation = 'crew_is' "
        "AND object = ?", (schema.SOURCE, crew))}
    born = dict(db.execute(
        "SELECT subject, CAST(num AS INTEGER) FROM fact WHERE source = ? "
        "AND property = 'born'", (schema.SOURCE,)))

    got = libgraph.extreme(db, schema.SOURCE, who, "crew_is", "born_in_year")
    assert got is not None
    name, value = got
    assert name in members
    assert born[name] == min(born[p] for p in members)
    assert value == f"Year {born[name]}"

    last = libgraph.extreme(db, schema.SOURCE, who, "crew_is", "born_in_year",
                            last=True)
    assert last is not None
    assert born[last[0]] == max(born[p] for p in members)


def test_the_hop_limit_is_still_what_stops_a_climb(silo, monkeypatch):
    """The limit is a real cost of running where a loop must terminate.

    It stopped being visible in this corpus when it was raised, so it is
    demonstrated at a limit rather than at *the* limit - otherwise the only
    test of it would be one that passes because nothing exercises it.
    """
    import libgraph

    _, schema, db = silo
    deepest = max(founders_reached(libgraph, schema, db))
    monkeypatch.setattr(libgraph, "CLIMB_LIMIT", deepest)
    reached = founders_reached(libgraph, schema, db)
    for generation in range(1, deepest):
        assert reached[generation] == {True}, generation
    assert reached[deepest] == {False}


def test_the_generator_stops_long_before_the_card_does(modules):
    """Issue #62 assumed the card was what limited this corpus. It is not.

    A search card scores 502,016 articles (`buildwikibin.max_docs`), and the
    generator refuses somewhere near 37,558 people - about 55,000 articles, a
    ninth of that. Two separate walls stand in front of the card, and neither
    of them is in the card:

    the calendar, at 37,559, because the seventh cohort is born in year 220
    and `NOW` is 220; and the dwellings, at around 57,500, because 144 levels
    of 24 bearings by 3 rings is 10,368 homes and no more.

    Pinned as an inequality rather than as the two numbers, which move with the
    seed. What must not change quietly is which side of the card they are on -
    if a generator change ever put them past it, `buildwikibin`'s assertion
    would start firing from `data/silo/buildcard.py` with no warning here.
    """
    generate, _schema = modules
    import buildwikibin

    ceiling = buildwikibin.max_docs(
        buildwikibin.fixed_bytes(1, len(buildwikibin.build(1).code)))
    dwellings = generate.LEVELS * _schema.BEARINGS * len(_schema.RINGS)
    assert dwellings == 10_368
    assert dwellings < ceiling

    with pytest.raises(SystemExit, match="archive is dated"):
        generate.populate(Random(18), 18, 37_559)


def _fingerprint(world) -> str:
    """Every simulated field of every person, as one digest."""
    rows = [(p.name, p.born, p.died, p.fate, p.father, p.mother, p.spouses,
             p.department, p.job, p.shift, p.home, p.moved, p.school, p.crew,
             p.seats) for p in world.people]
    return hashlib.sha256(repr(rows).encode()).hexdigest()


@pytest.mark.parametrize("demography", [1, 2])
def test_the_same_seed_builds_the_same_silo(modules, demography):
    """Faker is seeded, so a corpus is reproducible from its number alone.

    Which is what lets the database stay out of git: a 25MB file that three
    seconds rebuilds exactly is not something to commit.
    """
    generate, _ = modules
    again = generate.populate(Random(SEED), SEED, PEOPLE, demography)
    once = generate.populate(Random(SEED), SEED, PEOPLE, demography)
    assert _fingerprint(again) == _fingerprint(once)


def test_version_one_is_still_the_corpus_the_readme_measured(modules):
    """`--demography 1` is the default and must not move.

    `data/silo/README.md`, `tests/transcripts/case7.txt` and CASE7.bin were
    all made from it, so a change to the generator that shifts one draw of
    the shared `Random` changes every one of them. Pinned at the fixture size;
    the full 10,000 was checked byte for byte when version 2 went in.
    """
    generate, _ = modules
    world = generate.populate(Random(SEED), SEED, PEOPLE)
    assert _fingerprint(world) == V1_FINGERPRINT


V1_FINGERPRINT = "3e72393bec8c2986d247be1aa981fa5b5bea7ec506ea886bb1667947bb61341c"


def test_version_two_is_still_the_corpus_the_readme_measured(modules):
    """`--demography 2` must not move either, now that version 3 has a
    department table of its own (#138). Taken from the code before it did."""
    generate, _ = modules
    world = generate.populate(Random(SEED), SEED, PEOPLE, demography=2)
    assert _fingerprint(world) == V2_FINGERPRINT


V2_FINGERPRINT = "06d81462cea273dbf7c28b38ebdc102c7a19d0bf9540093de9bd94775a42c95d"


def _written(db: sqlite3.Connection) -> str:
    """Articles with their ids, facts, edges and meta, as one digest.

    Ids are in it because the card numbers documents by them; `generated` and
    `demography` are not, because one is a clock and the other is new.
    """
    rows = [db.execute("SELECT id, title, lead FROM article ORDER BY id").fetchall(),
            db.execute("SELECT subject, property, ordinal, value FROM fact "
                       "ORDER BY subject, property, ordinal").fetchall(),
            db.execute("SELECT subject, relation, object FROM edge "
                       "ORDER BY subject, relation, object").fetchall(),
            db.execute("SELECT key, value FROM meta WHERE key NOT IN "
                       "('silo.generated', 'silo.demography') ORDER BY key").fetchall()]
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def test_version_one_writes_the_same_database_at_a_tiny_size(modules, tmp_path):
    """The world can be unchanged and the file not.

    Sixty people do not reach the seventh generation, and version 1 writes
    a `Generation N` article for all seven anyway. Counting the generations
    instead dropped the empty ones, renumbered every article after them and
    said 3 in `meta` - with the people themselves identical, so the pin
    above could not see it. This digest was taken from the code before
    version 2 existed.
    """
    generate, schema = modules
    world = generate.populate(Random(7), 7, 60)
    db = schema.connect(tmp_path / "silo.db", migrate=True)
    generate.write(db, world, 7)
    assert _written(db) == V1_WRITTEN_AT_60
    assert db.execute("SELECT value FROM meta WHERE key = 'silo.generations'"
                      ).fetchone()[0] == "7"


V1_WRITTEN_AT_60 = "89f5834152e00432d8a0c89d6e1221163e3a59acec9afb43e6c37e04bf394d4f"


def test_every_phrase_the_classifier_knows_is_a_path_the_card_can_walk(silo):
    """The one card-build failure with no symptom.

    `buildwikigraph.paths_for` turns each of the classifier's labels into a
    list of steps, and a label it cannot read becomes an **empty** row in the
    card's path table rather than an error. The machine then classifies the
    question correctly and answers it with silence, which is indistinguishable
    from a corpus that has no answer.

    Three of these labels are climbs, and climbs live in `libgraph.CLIMB`,
    which `data/silo/generate.py` populates on import. A card built without
    that import is exactly the failure above - so this is really a test that
    importing the corpus is enough.
    """
    import sys

    if str(REPO / "data" / "silo") not in sys.path:  # pragma: no cover
        sys.path.insert(0, str(REPO / "data" / "silo"))
    import relationpaths

    import buildwikigraph
    from buildwikibin import PATH_STRIDE

    _, schema, db = silo
    have = sorted({r for (r,) in db.execute(
        "SELECT DISTINCT relation FROM edge WHERE source = ?", (schema.SOURCE,))})
    kinds = sorted({k for (k,) in db.execute(
        "SELECT DISTINCT kind FROM entity_type WHERE source = ?",
        (schema.SOURCE,))})

    import libgraphcard

    labels = list(relationpaths.PATHS)
    steps = buildwikigraph.paths_for(labels, have, kinds)

    # `[]` is the failure - a label whose path this corpus has no edges for.
    # `None` is the refusal class, which is deliberate, and testing `not path`
    # cannot tell them apart.
    inert = [label for label, path in zip(labels, steps, strict=True)
             if path == []]
    assert inert == [], f"the card would answer these with silence: {inert}"

    refusals = [label for label, path in zip(labels, steps, strict=True)
                if path is None]
    assert refusals == [libgraphcard.REFUSE_PATH], refusals

    # One byte of length plus two per step, and the table is fixed-stride. A
    # refusal is one byte and no steps.
    assert max(1 + 2 * len(path) for path in steps
               if path is not None) <= PATH_STRIDE


def test_the_climbs_are_registered_by_importing_the_corpus(modules):
    import libgraph

    generate, _ = modules
    for name, step in generate.CLIMBS.items():
        assert libgraph.CLIMB[name] == step


def test_every_silo_climb_steps_a_relation_the_silo_emits(silo):
    """A climb over a relation with no edges would never move.

    The silo's half of `test_relation_questions.py`'s check, which holds
    libgraph's own climbs to the infobox relations instead.
    """
    generate, schema, db = silo
    have = {r for (r,) in db.execute(
        "SELECT DISTINCT relation FROM edge WHERE source = ?", (schema.SOURCE,))}
    for name, (step, _kind) in generate.CLIMBS.items():
        assert step in have, f"{name} steps {step}"


def test_the_card_builder_takes_its_arguments_as_arguments(modules):
    """`buildcard.py` calls `buildwikisearch.main(argv)` rather than setting
    `sys.argv` around it, which only works because `main` accepts a list."""
    import inspect

    import buildwikisearch

    assert "argv" in inspect.signature(buildwikisearch.main).parameters


def test_the_corpus_tables_are_the_ones_ingest_defines(modules):
    """Shared, not copied.

    `libgraph`, `liboracle` and `buildwikisearch` read this corpus with no idea
    it is not Wikipedia, and that only holds while the definitions are the same
    text rather than two texts that agree today.
    """
    _, schema = modules
    shared = schema.load_ingest()._schema()
    assert shared in schema.script()
    for table in ("article", "fact", "edge", "entity_type"):
        assert f"CREATE TABLE IF NOT EXISTS {table} " in shared


def test_the_answers_are_worth_more_than_a_guess(silo):
    """The point of the corpus, reduced to one assertion.

    A synthetic dataset can be made to report any number, so the harness prints
    a trivial baseline beside every result. This checks that the baselines are
    real competitors and the walk still beats them - "who is X's father" is
    guessable from the surname roughly half the time, because children take
    their father's name.
    """
    import sys

    if str(REPO / "data" / "silo") not in sys.path:  # pragma: no cover
        sys.path.insert(0, str(REPO / "data" / "silo"))
    import questions

    _, _, db = silo
    archive = questions.load(db)
    subjects = Random(0).sample(archive.people, 200)
    scored = {q.label: (q, s) for q, s in questions.run(db, archive, subjects, 0)}

    _, score = scored["who is X's father"]
    assert score.asked > 100
    assert score.walked == score.asked
    assert 0.25 < score.guessed / score.asked < 0.75, "the baseline is a straw man"

    _, department = scored["which department does X's father work in"]
    assert department.walked == department.asked
    assert department.guessed / department.asked < 0.6


# --- version 2: lives that add up (issue #125) --------------------------------
#
# Each of these fails on version 1, which is the point of version 2. They read
# the `World` rather than the database because the truth is there in full -
# the database is checked against the world by everything above - and they
# run at the fixture size and at the full 10,000, which costs about a second.


@pytest.fixture(scope="session", params=[(SEED, PEOPLE), (18, 10_000)],
                ids=["600", "10k"])
def lives(modules, request):
    """A version 2 world, at the fixture size and at the README's size."""
    generate, _ = modules
    seed, people = request.param
    return generate.populate(Random(seed), seed, people, demography=2)


def test_every_birth_is_inside_both_parents_fertile_years(lives):
    """Mother 18 to 42, father 18 to 55 - version 1 had a mother of 75."""
    people = lives.people
    mothers = [c.born - people[c.mother].born for c in people if c.mother is not None]
    fathers = [c.born - people[c.father].born for c in people if c.father is not None]
    assert mothers and fathers
    assert min(mothers) >= 18
    assert max(mothers) <= 42
    assert min(fathers) >= 18
    assert max(fathers) <= 55


def test_nobody_ever_has_two_living_spouses(lives):
    """Every marriage after the first begins after every earlier spouse died.

    Not only "two alive today": a widower who remarried while his first wife
    still lived had two living spouses then, and the archive would date it.
    `wed` is the year each marriage in `spouses` began.
    """
    people = lives.people
    remarried = [p for p in people if len(p.spouses) > 1]
    assert remarried, "no second marriages, so no half-siblings"
    undated = [p.name for p in people if len(p.wed) != len(p.spouses)]
    overlapping = [(p.name, people[earlier].name)
                   for p in remarried
                   for i, start in enumerate(p.wed) if i > 0
                   for earlier in p.spouses[:i]
                   if people[earlier].died is None or people[earlier].died >= start]
    bigamous_now = [p.name for p in people
                    if sum(people[s].alive for s in p.spouses) > 1]
    assert (undated, overlapping, bigamous_now) == ([], [], [])


def test_spouses_are_within_ten_years_of_each_other(lives):
    people = lives.people
    gaps = [abs(p.born - people[s].born) for p in people for s in p.spouses]
    assert gaps
    assert max(gaps) <= 10


def test_no_child_has_a_job(modules, lives):
    """Nobody under sixteen now, or who died before sixteen, has a trade."""
    generate, _ = modules
    children = [p for p in lives.people
                if (p.died if p.died is not None else generate.NOW) - p.born < 16]
    assert children
    employed = [p.name for p in children if p.job or p.department or p.shift]
    assert employed == []


def test_no_child_has_a_job_in_the_database_either(silo_v2):
    """The writer leaves the facts and edges out rather than writing blanks,
    so the `person` view reads NULL - which is what `cases.py` filters on."""
    generate, schema, db = silo_v2
    assert db.execute(
        "SELECT COUNT(*) FROM person WHERE source = ? AND occupation IS NOT NULL "
        "AND coalesce(died, ?) - born < 16",
        (schema.SOURCE, generate.NOW)).fetchone()[0] == 0
    assert db.execute(
        "SELECT COUNT(*) FROM edge e JOIN person p ON p.source = e.source "
        "AND p.name = e.subject WHERE e.source = ? "
        "AND e.relation IN ('works_in', 'job_is', 'shift_is', 'crew_is') "
        "AND coalesce(p.died, ?) - p.born < 16",
        (schema.SOURCE, generate.NOW)).fetchone()[0] == 0
    assert db.execute("SELECT value FROM meta WHERE key = 'silo.demography'"
                      ).fetchone()[0] == "2"


def test_a_capped_title_has_at_most_its_cap_alive(modules, lives):
    """One Sheriff and one Judge alive, not forty-six and twenty-one.

    Every title in `TITLE_CAPS` is held to its cap. Exactly one Sheriff and
    one Judge holds at both of these seeds, but not at every seed: a small
    office can run out of staff of appointable age (seed 3 at 300 people has
    no living Sheriff), so the general claim is the cap and not the one.
    """
    generate, _ = modules
    alive = [p.job for p in lives.people if p.alive]
    over = {title: alive.count(title) for title, cap in generate.TITLE_CAPS.items()
            if alive.count(title) > cap}
    assert over == {}
    assert alive.count("Sheriff") == 1
    assert alive.count("Judge") == 1


def test_the_living_workforce_is_held_to_its_quotas(lives):
    """Judicial is the smallest department and Mechanical and Farms the largest,
    to within the one person largest-remainder rounding allows."""
    from collections import Counter

    staff = Counter(p.department for p in lives.people if p.alive and p.department)
    assert min(staff, key=lambda d: (staff[d], d)) == "Judicial"
    assert staff["Mechanical"] - staff["Farms"] in (-1, 0, 1)
    assert staff["Mechanical"] >= 6 * staff["Judicial"]


def test_children_are_a_fifth_of_the_living(modules, lives):
    """Version 1 had under 4% and nobody under four; a silo that has a birth
    lottery has a nursery."""
    generate, _ = modules
    living = [p for p in lives.people if p.alive]
    children = [p for p in living if generate.NOW - p.born < 16]
    infants = [p for p in living if generate.NOW - p.born < 4]
    assert 0.15 < len(children) / len(living) < 0.30
    assert infants


@pytest.mark.parametrize(("seed", "asked", "slack"), [(SEED, PEOPLE, 3), (4, 10_000, 50)])
def test_the_total_is_within_half_a_percent_of_the_number_asked_for(
        modules, seed, asked, slack):
    """The lottery's room adds up to the target, and a few early years that
    nobody is old enough to fill are all it falls short by."""
    generate, _ = modules
    world = generate.populate(Random(seed), seed, asked, demography=2)
    assert asked - slack <= len(world.people) <= asked


def test_a_silo_too_small_to_keep_its_line_going_is_refused(modules):
    """At seed 1, 100 people asked for made 39 and nobody alive. Writing that
    without a word would hand a measurement a corpus a third the size it
    asked for."""
    generate, _ = modules
    with pytest.raises(SystemExit, match=r"made 39 of the 100 people asked for"):
        generate.populate(Random(1), 1, 100, demography=2)

def test_miners_die_younger(modules):
    """The hazard is loaded for Mining and Mechanical, and it shows."""
    generate, _ = modules
    world = generate.populate(Random(18), 18, 10_000, demography=2)
    adults = [p for p in world.people if p.died is not None and p.department]

    def mean_age(rows) -> float:
        return sum(p.died - p.born for p in rows) / len(rows)

    loaded = [p for p in adults if p.department in ("Mining", "Mechanical")]
    others = [p for p in adults if p.department not in ("Mining", "Mechanical")]
    assert mean_age(loaded) < mean_age(others) - 2


# --- version 3: years that happen (issue #126) --------------------------------
#
# Version 3 has to pass everything version 2 does, so the first group below
# repeats those checks on a lived history. The rest are what a history adds:
# the Lottery holding the population without tuning, a residence history, an
# event log, and streams that do not disturb each other.


@pytest.fixture(scope="session")
def lived(tmp_path_factory):
    """The world behind the version 3 corpus: 600 living, about 2,300 people.
    The same one `silo[v3]` wrote, not a second run."""
    _corpus(tmp_path_factory, 3)
    return _BUILT[3][3]


@pytest.fixture(scope="session")
def history(modules):
    import history

    return history


def test_v3_every_birth_is_inside_both_parents_fertile_years(lived):
    people = lived.people
    mothers = [c.born - people[c.mother].born for c in people if c.mother is not None]
    fathers = [c.born - people[c.father].born for c in people if c.father is not None]
    assert (min(mothers), max(mothers)) >= (20, 0)
    assert max(mothers) <= 40
    assert (min(fathers), max(fathers)) >= (18, 0)
    assert max(fathers) <= 55


def test_v3_nobody_ever_has_two_living_spouses(lived):
    """Remarriage only after widowhood, read from the year each marriage began."""
    people = lived.people
    assert [p for p in people if len(p.spouses) > 1], "nobody was widowed and remarried"
    overlapping = [(p.name, people[earlier].name)
                   for p in people
                   for i, start in enumerate(p.wed) if i > 0
                   for earlier in p.spouses[:i]
                   if people[earlier].died is None or people[earlier].died > start]
    assert overlapping == []


def test_v3_spouses_are_within_ten_years_of_each_other(lived):
    people = lived.people
    assert max(abs(p.born - people[s].born) for p in people for s in p.spouses) <= 10


def test_v3_no_couple_is_kin(history, lived):
    """Nobody married at a coefficient of relationship of 0.05 or more."""
    kin = history.Kinship(lived.people)
    couples = [(p, lived.people[s]) for p in lived.people if p.male for s in p.spouses]
    assert couples
    assert max(kin.relationship(a, b) for a, b in couples) < history.KINSHIP_LIMIT


@pytest.fixture
def pedigree(modules, history):
    """Four generations by hand, and a `Kinship` over them.

    Two couples have a daughter and a son, who marry and have a sister and a
    brother; each of those has a child by an outsider, and each of those
    children has a child. The grandfather also has a half-line by another
    woman, two generations long.
    """
    generate, _ = modules
    people: list = []

    def person(father=None, mother=None):
        people.append(generate.Person(len(people), "A", "B", "C", True, 0, 0,
                                      father=father, mother=mother))
        return len(people) - 1

    grandma = person(person(), person())
    grandpa = person(person(), person())
    sister, brother = person(grandpa, grandma), person(grandpa, grandma)
    her_child, his_child = person(None, sister), person(brother, None)
    half_cousin = person(person(grandpa, person()), None)
    named = {"sister": sister, "brother": brother, "her_child": her_child,
             "his_child": his_child, "her_grandchild": person(None, her_child),
             "his_grandchild": person(his_child, None), "half_cousin": half_cousin}
    kin = history.Kinship(people)
    return lambda a, b: kin.relationship(people[named[a]], people[named[b]])


def test_siblings_are_related_by_a_half(pedigree):
    assert pedigree("sister", "brother") == 0.5


def test_a_parent_and_child_are_related_by_a_half(pedigree):
    assert pedigree("sister", "her_child") == 0.5


def test_first_cousins_are_related_by_an_eighth_and_refused(pedigree, history):
    assert pedigree("her_child", "his_child") == 0.125
    assert pedigree("her_child", "his_child") >= history.KINSHIP_LIMIT


def test_first_cousins_once_removed_are_refused(pedigree, history):
    """SimSilo pins this one: 1/16, over the limit of 0.05."""
    assert pedigree("her_child", "his_grandchild") == 0.0625
    assert pedigree("her_child", "his_grandchild") >= history.KINSHIP_LIMIT


def test_half_first_cousins_are_refused(pedigree, history):
    assert pedigree("her_child", "half_cousin") == 0.0625
    assert pedigree("her_child", "half_cousin") >= history.KINSHIP_LIMIT


def test_second_cousins_may_marry(pedigree, history):
    assert pedigree("her_grandchild", "his_grandchild") == 0.03125
    assert pedigree("her_grandchild", "his_grandchild") < history.KINSHIP_LIMIT


def test_v3_no_child_has_a_job(modules, lived):
    generate, _ = modules
    children = [p for p in lived.people
                if (p.died if p.died is not None else generate.NOW) - p.born < 16]
    assert children
    assert [p.name for p in children if p.job or p.department or p.shift] == []


def test_v3_no_child_has_a_job_in_the_database_either(silo_v3):
    generate, schema, db = silo_v3
    assert db.execute(
        "SELECT COUNT(*) FROM person WHERE source = ? AND occupation IS NOT NULL "
        "AND coalesce(died, ?) - born < 16",
        (schema.SOURCE, generate.NOW)).fetchone()[0] == 0


def test_v3_a_capped_title_has_at_most_its_cap_at_work(modules, lived):
    """A retired Sheriff keeps the title on the record and leaves the office."""
    generate, _ = modules
    working = [p.job for p in lived.people if p.alive and p.retired is None]
    over = {t: working.count(t) for t, cap in generate.TITLE_CAPS.items()
            if working.count(t) > cap}
    assert over == {}


def test_v3_the_silo_has_a_sheriff_and_a_judge_at_its_full_size(lived_10k):
    """At 10,000, the size the README claims it for. At 600 the Sheriff's
    Office is four people, and when every one of appointable age is already
    a Deputy the post stays empty: seeds 3 and 7 had no Sheriff before
    version 3 took SimSilo's jobs, and seed 5 has none after."""
    working = [p.job for p in lived_10k.people if p.alive and p.retired is None]
    assert working.count("Sheriff") == 1
    assert working.count("Judge") == 1


def test_v3_the_workforce_follows_the_recalibrated_weights(history, lived):
    """Farms the largest, the Sheriff's Office the smallest, Mining a few
    percent; each department within three workers of its weighted share.
    A transfer moves a whole worker, and only from a department one over to
    one a whole worker short, so two short is as close as it is held."""
    from collections import Counter

    staff = Counter(p.department for p in lived.people
                    if p.alive and p.job and p.retired is None)
    total = sum(staff.values())
    weights = history.DEPARTMENT_WEIGHTS
    share = {d: total * w / sum(weights.values()) for d, w in weights.items()}
    assert max(staff, key=staff.__getitem__) == "Farms"
    assert min(staff, key=staff.__getitem__) == "Sheriff's Office"
    assert {d: n for d, n in staff.items() if abs(n - share[d]) > 3} == {}


def test_v3_children_are_a_fifth_of_the_living(modules, lived):
    generate, _ = modules
    living = [p for p in lived.people if p.alive]
    assert 0.15 < sum(generate.NOW - p.born < 16 for p in living) / len(living) < 0.25
    assert [p for p in living if generate.NOW - p.born < 4]


def test_v3_a_silo_too_small_for_its_lottery_is_refused(modules):
    """At 100 the Lottery's cap is one ticket a year against 1.3 deaths."""
    generate, _ = modules
    with pytest.raises(SystemExit, match=r"has 1 living of the 100 asked for.*"
                                         r"ask for at least 250"):
        generate.populate(Random(1), 1, 100, demography=3)


def test_v3_work_kills_only_the_loaded_trades(history, lived):
    """The fatal injuries are a loading on Mining, the three machinery
    trades, and SimSilo's carrying, burns and fields, so an office worker is
    never killed at work."""
    killed = {p.department for p in lived.people if p.fate == history.AT_WORK}
    assert killed
    assert killed <= set(history.FATAL_SHARE)


def test_v3_the_lottery_holds_the_living_within_fifteen_percent(lived):
    """No tuning: last year's deaths and a quarter of the gap, every year."""
    settled = [living for year, living, _, _ in lived.census if year >= 60]
    assert len(settled) == 160
    assert min(settled) >= 0.85 * PEOPLE
    assert max(settled) <= 1.15 * PEOPLE


def test_v3_a_persons_tenancies_never_overlap(lived):
    """Half-open, in order: each ends the year the next begins."""
    broken = [p.name for p in lived.people
              for (_, _, until), (_, since, _) in zip(p.tenancies, p.tenancies[1:],
                                                      strict=False)
              if until is None or until > since]
    assert broken == []
    assert sum(len(p.tenancies) > 1 for p in lived.people) > len(lived.people) / 2


def test_v3_the_open_tenancy_is_the_flat_lives_at_names(silo_v3):
    """`tenancy` has the history; `lives_at` and `residence` still mean now."""
    _, schema, db = silo_v3
    rows = db.execute(
        "SELECT e.subject, e.object, a.address FROM edge e "
        "JOIN tenancy t ON t.source = e.source AND t.person = e.subject "
        "AND t.until IS NULL "
        "JOIN apartment a ON a.source = t.source AND a.floor = t.floor "
        "AND a.bearing = t.bearing AND a.ring = t.ring "
        "WHERE e.source = ? AND e.relation = 'lives_at'", (schema.SOURCE,)).fetchall()
    living = db.execute("SELECT COUNT(*) FROM living WHERE source = ?",
                        (schema.SOURCE,)).fetchone()[0]
    assert len(rows) == living
    assert [r["subject"] for r in rows if r["object"] != r["address"]] == []
    assert db.execute(
        "SELECT COUNT(*) FROM residence r JOIN tenancy t ON t.source = r.source "
        "AND t.person = r.person AND t.since = r.since "
        "AND t.floor = r.floor AND t.bearing = r.bearing AND t.ring = r.ring "
        "WHERE r.source = ?", (schema.SOURCE,)).fetchone()[0] == db.execute(
        "SELECT COUNT(*) FROM residence WHERE source = ?",
        (schema.SOURCE,)).fetchone()[0]


def test_v3_everyone_named_in_a_report_was_alive_that_year(silo_v3):
    _, schema, db = silo_v3
    assert db.execute("SELECT COUNT(*) FROM event WHERE source = ?",
                      (schema.SOURCE,)).fetchone()[0] > 100
    assert db.execute(
        "SELECT COUNT(*) FROM participant x "
        "JOIN event e ON e.source = x.source AND e.id = x.event "
        "JOIN person p ON p.source = x.source AND p.name = x.person "
        "WHERE x.source = ? AND (p.born > e.year OR p.died < e.year)",
        (schema.SOURCE,)).fetchone()[0] == 0


def test_v3_every_notable_event_is_reachable_by_the_walk(silo_v3):
    """Each participant in a notable event has a `took_part_in` edge to it,
    and it has an `event_at` edge to its place, all articles the card can
    land on. An injury stays in the tables and is not an article, and nor is
    a theft, a dispute, a loan or an appointment unless a grudge or a debt
    on the card cites it."""
    _, schema, db = silo_v3
    source = (schema.SOURCE,)
    participants = db.execute(
        "SELECT COUNT(*) FROM participant x JOIN event v ON v.source = x.source "
        "AND v.id = x.event JOIN article a ON a.title = v.title "
        "WHERE x.source = ?", source).fetchone()[0]
    walked = db.execute(
        "SELECT COUNT(*) FROM edge e JOIN event v ON v.source = e.source "
        "AND v.title = e.object JOIN participant x ON x.source = v.source "
        "AND x.event = v.id AND x.person = e.subject "
        "WHERE e.source = ? AND e.relation = 'took_part_in'", source).fetchone()[0]
    assert participants > 0
    assert walked == participants
    assert db.execute(
        "SELECT COUNT(*) FROM edge e WHERE e.source = ? AND e.relation IN "
        "('took_part_in', 'event_at', 'retired_in_year') "
        "AND NOT EXISTS (SELECT 1 FROM article a WHERE a.title = e.object)",
        source).fetchone()[0] == 0
    assert db.execute(
        "SELECT COUNT(*) FROM event v JOIN article a ON a.title = v.title "
        "WHERE v.source = ? AND v.kind = 'Injury'", source).fetchone()[0] == 0
    uncited = db.execute(
        "SELECT COUNT(*) FROM event v JOIN article a ON a.title = v.title "
        "WHERE v.source = ? AND v.kind IN ('Theft', 'Dispute', 'Ration loan', "
        "'Appointment') AND NOT EXISTS (SELECT 1 FROM edge e WHERE e.source = v.source "
        "AND e.relation IN ('bears_grudge_against', 'owes') "
        "AND EXISTS (SELECT 1 FROM grudge g WHERE g.source = v.source AND g.cause = v.id "
        "AND g.holder = e.subject AND g.target = e.object UNION ALL "
        "SELECT 1 FROM debt d WHERE d.source = v.source AND d.cause = v.id "
        "AND d.debtor = e.subject AND d.creditor = e.object)) "
        # ... or a case can cite it: it names one of the last year's natural
        # deaths, whom a case may make its victim.
        "AND NOT EXISTS (SELECT 1 FROM participant x JOIN person p "
        "ON p.source = x.source AND p.name = x.person WHERE x.source = v.source "
        "AND x.event = v.id AND p.fate = 'Natural causes' "
        "AND p.died = (SELECT MAX(died) FROM person WHERE source = v.source))",
        source).fetchone()[0]
    assert uncited == 0


def test_v3_events_are_not_people(silo_v3):
    """The `person` view is every subject with a fact, so an event with one
    would be a person nobody bore."""
    _, schema, db = silo_v3
    assert db.execute(
        "SELECT COUNT(*) FROM person p JOIN entity_type t ON t.source = p.source "
        "AND t.entity = p.name WHERE p.source = ? AND t.kind = 'event'",
        (schema.SOURCE,)).fetchone()[0] == 0


def test_v3_every_death_has_a_cause(history, lived):
    dead = [p for p in lived.people if p.died is not None]
    assert dead
    assert [p.name for p in dead if p.fate not in history.FATES] == []


def test_versions_one_and_two_carry_no_history(silo):
    """No event, tenancy or retirement under the drawn versions, so nothing
    the classifier or the card is built from changes for them."""
    _, _, db = silo
    version = db.execute("SELECT value FROM meta WHERE key = 'silo.demography'"
                         ).fetchone()[0]
    found = db.execute(
        "SELECT (SELECT COUNT(*) FROM event) + (SELECT COUNT(*) FROM tenancy) + "
        "(SELECT COUNT(*) FROM edge WHERE relation IN ('took_part_in', "
        "'event_at', 'retired_in_year'))").fetchone()[0]
    assert (found > 0) == (version == "3")


#: Run in a fresh interpreter, so `PYTHONHASHSEED` reaches it.
_PRINT_HISTORY = """
import hashlib, sys
sys.path[:0] = [{repo!r}, {silo!r}]
import history
w = history.simulate(3, 250)
rows = [(p.name, p.born, p.died, p.spouses, p.tenancies, p.events, p.crew, p.seats,
         p.traits) for p in w.people]
print(hashlib.sha256(repr((rows, [(e.title, e.roles) for e in w.events],
                           w.ledger.edges, w.ledger.kept, w.upkeep.part_rows,
                           w.upkeep.asset_rows, w.upkeep.requisitions,
                           w.upkeep.crew_now)).encode()).hexdigest())
"""


def test_v3_the_history_does_not_depend_on_the_hash_seed():
    """The same seed lives the same history, in two fresh interpreters.

    Python salts `hash` per process, so set and dict order over strings can
    differ between runs, and a test inside one process cannot see that. Two
    hash seeds, one history."""
    import os
    import subprocess
    import sys

    script = _PRINT_HISTORY.format(repo=str(REPO), silo=str(REPO / "data" / "silo"))
    digests = {subprocess.run([sys.executable, "-c", script], check=True,
                              capture_output=True, text=True,
                              env={**os.environ, "PYTHONHASHSEED": seed}).stdout
               for seed in ("1", "2")}
    assert len(digests) == 1


def test_v3_switching_incidents_off_changes_no_birth(history, lived):
    """Each subsystem has its own stream, and incidents only write reports,
    so a silo with no incidents has exactly the same people."""
    without = history.simulate(SEED, PEOPLE, incidents=False)
    assert _fingerprint(lived) == _fingerprint(without)
    assert {e.kind for e in without.events} <= {history.TRANSFERRED}
    assert len(lived.events) > len(without.events)


def test_v3_nobody_lives_past_a_hundred(modules, lived):
    generate, _ = modules
    ages = [(p.died if p.died is not None else generate.NOW) - p.born
            for p in lived.people]
    assert max(ages) <= 100


def test_v3_no_two_households_share_a_flat(lived):
    """Everybody under one roof in a given year is one family: joined by
    parentage or marriage, however distantly. The founding is the exception:
    a child no founding couple could have borne is fostered, so a family made
    only of founders may share a flat with another one.

    Two households in one flat is what a flat handed out twice looks like.

    The ties may run through somebody who lived there before and has gone: a
    widower who remarries brings his children, and when he dies his widow
    and her stepchildren are one family through him and through nobody
    still in the flat. Siblings are a tie of their own, because orphans
    rehoused with an adult brother live in a flat their parents never held.

    Checked once, outside the suite, at `history.simulate(seed, 600)` for
    seeds 1 to 10: no shared flat at any of them.
    """
    assert _shared_flats(lived) == []


def _shared_flats(world) -> list:
    """(flat, year, families) wherever two families shared one flat."""
    people = world.people
    by_flat: dict = {}
    for p in people:
        for home, since, until in p.tenancies:
            by_flat.setdefault(home, []).append((p.index, since, until))
    founders = {p.index for p in people if p.tenancies and p.tenancies[0][1] == 0}

    def ties(i):
        p = people[i]
        parents = [j for j in (p.father, p.mother) if j is not None]
        siblings = {c for j in parents for c in people[j].children}
        return {*parents, *p.spouses, *p.children, *siblings} - {i}

    def families(here, through):
        left, out = set(here), []
        while left:
            seen, todo = set(), [min(left)]
            while todo:
                i = todo.pop()
                if i not in seen:
                    seen.add(i)
                    todo += list(ties(i) & through)
            out.append(seen & here)
            left -= seen
        return out

    shared = []
    for home, stays in by_flat.items():
        years = {y for _, since, until in stays
                 for y in range(since, until if until is not None else 220)}
        for year in years:
            here = {i for i, since, until in stays
                    if since <= year and (until is None or year < until)}
            through = {i for i, since, _ in stays if since <= year}
            later = [f for f in families(here, through) if f - founders]
            if len(later) > 1:
                shared.append((home, year, [sorted(f) for f in later]))
    return shared


#: Roles in which somebody does something, and so must be old enough to.
_AGENTS = ("accused", "victim", "party", "witness", "crew", "injured", "killed",
           "cleaned", "sheriff", "judge", "transferred", "kin", "accuser",
           "lender", "borrower", "appointed", "passed over", "refused")


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_v3_nobody_named_as_doing_anything_is_a_child(history, seed):
    """Over several seeds, because the theft that accused a baby did so at
    one seed in four. A child may be a resident in a fire report."""
    world = history.simulate(seed, 300)
    ages = [(world.events[i].kind, role, world.events[i].year - p.born)
            for p in world.people for i, role in p.events]
    assert {role for _, role, _ in ages} <= {*_AGENTS, "resident"}
    young = [(kind, role, age) for kind, role, age in ages
             if role != "resident" and age < history.RESPONSIBLE]
    assert young == []


def test_v3_refuses_to_plant_anomalies_it_would_not_record(modules):
    generate, _ = modules
    with pytest.raises(SystemExit, match="--plant does not work with --demography 3"):
        generate.main(["--demography", "3", "--plant", "2", "--people", "300"])


def test_the_motive_report_counts_shared_events(silo):
    """`cases.py --seeds N --motive-report`, which the README's motive
    numbers come from. Only version 3 has a log to read."""
    import cases

    _, _, db = silo
    version = db.execute("SELECT value FROM meta WHERE key = 'silo.demography'"
                         ).fetchone()[0]
    report = cases.motive_report(db, 3)
    assert ("named in an event with the victim" in report) == (version == "3")


# --- version 3: jobs and levels after SimSilo (issue #138, phase 2) -----------


@pytest.fixture(scope="session")
def lived_10k(history):
    """Version 3 at the README's size, where a share is worth checking to a
    point: 600 living is 360 workers, and one of them is 0.3 points."""
    return history.simulate(18, 10_000)


def test_v3_the_workforce_is_simsilos_split_at_ten_thousand(history, lived_10k):
    from collections import Counter

    staff = Counter(p.department for p in lived_10k.people
                    if p.alive and p.job and p.retired is None)
    total = sum(staff.values())
    weights = history.DEPARTMENT_WEIGHTS
    off = {d: round(100 * staff[d] / total - 100 * w / sum(weights.values()), 2)
           for d, w in weights.items()}
    assert {d: x for d, x in off.items() if abs(x) > 1} == {}


def test_v3_the_workforce_matches_simsilos_measured_workers(lived_10k):
    """Against `simsilo.MEASURED_WORKERS` itself, through the mapping: each
    group of departments is within 1.5 points of SimSilo's share, except
    the four `economy.DEPARTURES` the README gives reasons for."""
    from collections import Counter

    import economy
    import simsilo

    staff = Counter(p.department for p in lived_10k.people
                    if p.alive and p.job and p.retired is None)
    total, measured = sum(staff.values()), sum(simsilo.MEASURED_WORKERS.values())
    groups = economy.MEASURED_GROUPS
    off = {theirs[0]: round(100 * sum(staff[d] for d in ours) / total
                            - 100 * sum(simsilo.MEASURED_WORKERS[s] for s in theirs) / measured, 1)
           for theirs, ours in groups}
    assert {s for theirs, _ in groups for s in theirs} == set(simsilo.MEASURED_WORKERS)
    assert {d for _, ours in groups for d in ours} == set(staff)
    assert {s for s, x in off.items() if abs(x) > 1.5} == economy.DEPARTURES


def test_v3_titles_inside_a_department_follow_simsilos_roles(lived_10k):
    """Half of Supply carries, about 8% of Farms keeps animals, 79% of
    Recycling is sanitation and 75% of the Cafeteria cooks: SimSilo's 245
    porters to 250 in supply, 81 animal workers to 926 on the farms, and so on."""
    from collections import Counter

    jobs = Counter(p.job for p in lived_10k.people if p.alive and p.job and p.retired is None)
    supply = jobs["Runner"] + jobs["Porter"] + jobs["Freight Dispatcher"] + jobs["Landing Keeper"]
    supply_all = supply + sum(jobs[t] for t in (
        "Ledger Clerk", "Sorter", "Storekeeper", "Spinner", "Weaver", "Dyer", "Tailor",
        "Cobbler", "Papermaker", "Printer"))
    animals = jobs["Herder"] + jobs["Fish Keeper"] + jobs["Hatchery Keeper"] + jobs["Veterinarian"]
    farms = animals + sum(jobs[t] for t in (
        "Grower", "Irrigator", "Seed Keeper", "Harvester", "Soil Tender", "Nutrient Tech",
        "Pollinator", "Blight Warden"))
    sanitation = (jobs["Sweeper"] + jobs["Launderer"] + jobs["Waste Handler"]
                  + jobs["Pest Controller"])
    recycling = sanitation + sum(jobs[t] for t in (
        "Reclaimer", "Reclaim Sorter", "Melt Operator", "Scrapper"))
    assert 0.44 < supply / supply_all < 0.56
    assert 0.05 < animals / farms < 0.11
    assert 0.72 < sanitation / recycling < 0.86


def test_v3_every_title_is_one_article_with_one_part_of_edge(silo_v3):
    """62 titles from version 1 and 48 from SimSilo's roles, each unique
    silo-wide, because a title is an article and an article is its title."""
    _, schema, db = silo_v3
    source = (schema.SOURCE,)
    titles = [r[0] for r in db.execute(
        "SELECT entity FROM entity_type WHERE source = ? AND kind = 'occupation'", source)]
    assert len(titles) == 110
    assert len(set(titles)) == 110
    assert db.execute(
        "SELECT COUNT(*) FROM entity_type t JOIN edge e ON e.source = t.source "
        "AND e.subject = t.entity AND e.relation = 'part_of' "
        "JOIN entity_type d ON d.source = e.source AND d.entity = e.object "
        "AND d.kind = 'department' "
        "WHERE t.source = ? AND t.kind = 'occupation'", source).fetchone()[0] == 110
    assert {"Porter", "Sweeper", "Freight Dispatcher", "Herder"} <= set(titles)


def test_v3_departments_sit_in_simsilos_bands(silo_v3):
    """Each department's `located_in` level, on the card, is inside the
    `simsilo.LEVELS` band `economy.HOME_BANDS_V3` names for it."""
    import economy
    import simsilo

    _, schema, db = silo_v3
    homes = dict(db.execute(
        "SELECT e.subject, e.object FROM edge e JOIN entity_type t ON t.source = e.source "
        "AND t.entity = e.subject AND t.kind = 'department' "
        "WHERE e.source = ? AND e.relation = 'located_in'", (schema.SOURCE,)).fetchall())
    bands = {b.name: (b.first, b.last) for b in simsilo.LEVELS}
    outside = {d: (level, economy.HOME_BANDS_V3[d]) for d, level in homes.items()
               if not bands[economy.HOME_BANDS_V3[d]][0] <= int(level.split()[1])
               <= bands[economy.HOME_BANDS_V3[d]][1]}
    assert set(homes) == set(economy.HOME_BANDS_V3)
    assert outside == {}
    assert homes["Medical"] == "Level 18"


def test_versions_one_and_two_keep_their_department_levels(silo):
    """Only version 3 moves: Medical is on Level 82 everywhere else."""
    _, schema, db = silo
    version = db.execute("SELECT value FROM meta WHERE key = 'silo.demography'"
                         ).fetchone()[0]
    medical = db.execute("SELECT object FROM edge WHERE source = ? AND subject = 'Medical' "
                         "AND relation = 'located_in'", (schema.SOURCE,)).fetchone()[0]
    assert medical == ("Level 18" if version == "3" else "Level 82")


def test_v3_departments_still_span_three_sections(modules):
    """Five Up Top, four in the Mids, five Down Deep: "which section" keeps
    three answers worth scoring."""
    from collections import Counter

    generate, _ = modules
    sections = Counter(generate.section_of(home) for home, _ in generate.departments(3).values())
    assert sections == {"Up Top": 5, "The Mids": 4, "Down Deep": 5}


def test_the_department_level_questions_are_scored_against_the_corpus_version(silo):
    """`questions.py` reads the version from `meta`; reading version 1's
    table scored version 3's seven moved departments as misses."""
    import questions

    _, _, db = silo
    archive = questions.load(db)
    subjects = Random(0).sample(archive.people, 200)
    scored = {q.label: s for q, s in questions.run(db, archive, subjects, 0)}
    level = scored["which level is X's department on"]
    section = scored["which section does X's father's department sit in"]
    assert level.asked > 50
    assert level.walked == level.asked
    assert section.asked > 20
    assert section.walked == section.asked


def test_no_v3_title_is_a_fate_or_an_event_kind(modules, history):
    """A title called Cleaner would share a word with the Cleaning fate, in
    BM25 and in a player's reading; SimSilo's cleaner is a Sweeper here."""
    generate, _ = modules
    titles = {t for _, jobs in generate.departments(3).values() for t in jobs}
    words = {w for t in titles for w in t.lower().split()}
    assert titles & {*history.FATES, *history.EVENT_KINDS} == set()
    assert {"cleaner", "cleaning"} & words == set()


def test_every_simsilo_role_has_a_title_or_an_office(modules):
    """74 roles, 73 names - `baker` is in two of SimSilo's departments - and
    every one is a version 3 title or "" for an office that is a department
    here. Every title version 3 adds comes from one of them."""
    import economy
    import simsilo

    generate, _ = modules
    roles = [r.name for d in simsilo.ROLES for r in d.roles]
    titles = {t for _, jobs in generate.departments(3).values() for t in jobs}
    added = {t for jobs in economy.NEW_TITLES_V3.values() for t in jobs}
    assert len(roles) == 74
    assert set(roles) == set(economy.ROLE_TITLE)
    assert set(economy.ROLE_TITLE.values()) - {""} <= titles
    assert added <= set(economy.ROLE_TITLE.values())
    assert len(added) == 48
    assert set(economy.TITLE_WEIGHTS_V3) <= titles - set(generate.TITLE_CAPS)


# --- version 3: what people keep (issue #127) -----------------------------------


@pytest.fixture(scope="session")
def quiet(history):
    """The same silo with incidents off: the same people, and no ledger."""
    return history.simulate(SEED, PEOPLE, incidents=False)


def test_v3_traits_are_the_same_with_or_without_the_incidents(lived, quiet):
    """Traits have their own stream, so they do not move when the incident
    and motive streams are switched off - nor does anything they decide
    move a birth, which `test_v3_switching_incidents_off_changes_no_birth`
    holds."""
    assert [p.traits for p in lived.people] == [p.traits for p in quiet.people]
    assert quiet.ledger is not None and quiet.ledger.grudges == []


def test_v3_traits_follow_the_parents(lived):
    """A child is the mid-parent plus N(0, 0.08), so the two correlate
    strongly, trait by trait; founders' traits are drawn at sd 0.15."""
    import statistics

    people = lived.people
    children = [p for p in people if p.father is not None and p.mother is not None]
    assert len(children) > 1000
    for t in range(4):
        mid = [(people[c.father].traits[t] + people[c.mother].traits[t]) / 2
               for c in children]
        assert statistics.correlation(mid, [c.traits[t] for c in children]) > 0.6
    values = [x for p in people for x in p.traits]
    assert min(values) >= 0.05
    assert max(values) <= 0.95


def test_v3_traits_are_written_as_levels(silo_v3):
    _, schema, db = silo_v3
    people, low, high = db.execute(
        "SELECT COUNT(*), MIN(MIN(thrift, temper, piety, curiosity)), "
        "MAX(MAX(thrift, temper, piety, curiosity)) FROM trait WHERE source = ?",
        (schema.SOURCE,)).fetchone()
    assert (low, high) == (0, 3)
    assert people == db.execute("SELECT COUNT(*) FROM person WHERE source = ?",
                                (schema.SOURCE,)).fetchone()[0]


def _heir(people, dead, year):
    """Who should inherit, read off the people rather than `Ledger.heir`:
    the spouse alive that year, else the eldest child alive and 16."""
    def alive(i):
        return people[i].born <= year and (people[i].died is None or people[i].died > year)

    if dead.spouses and alive(dead.spouses[-1]):
        return dead.spouses[-1]
    children = sorted((people[i].born, i) for i in dead.children
                      if alive(i) and year - people[i].born >= 16)
    return children[0][1] if children else None


def test_v3_a_thing_goes_to_the_spouse_then_the_eldest_adult_child(lived):
    """At a holder's death a thing goes to the living spouse, else the eldest
    living adult child, else the store."""
    people = lived.people
    passed = [(item.title, before, after) for item in lived.ledger.items
              for before, after in itertools.pairwise(item.hands)
              if after.how == "inherited"]
    assert len(passed) > 5
    wrong = [(title, before.person, after.person) for title, before, after in passed
             if people[before.person].died != after.since
             or after.person != _heir(people, people[before.person], after.since)]
    assert wrong == []
    # And nobody's thing went to the store while an heir was alive.
    stored = [(item.title, before.person) for item in lived.ledger.items
              for before, after in itertools.pairwise(item.hands)
              if after.how == "to the store" and before.person >= 0
              and _heir(people, people[before.person], after.since) is not None]
    assert stored == []


def test_v3_no_thing_is_held_by_two_people_at_once(silo_v3):
    _, schema, db = silo_v3
    rows = db.execute("SELECT item, person, since, until FROM possession "
                      "WHERE source = ? ORDER BY item, since, until IS NULL",
                      (schema.SOURCE,)).fetchall()
    assert len(rows) > 10
    overlapping = [(a["item"], a["person"], b["person"]) for a, b in itertools.pairwise(rows)
                   if a["item"] == b["item"] and (a["until"] is None or a["until"] > b["since"])]
    assert overlapping == []
    assert db.execute(
        "SELECT COUNT(*) FROM possession x JOIN person p ON p.source = x.source "
        "AND p.name = x.person WHERE x.source = ? AND x.until IS NULL "
        "AND p.died IS NOT NULL", (schema.SOURCE,)).fetchone()[0] == 0


def test_v3_the_owns_edge_is_the_open_holding(silo_v3):
    _, schema, db = silo_v3
    edges = set(db.execute("SELECT subject, object FROM edge WHERE source = ? "
                           "AND relation = 'owns'", (schema.SOURCE,)).fetchall())
    open_ = set(db.execute("SELECT person, item FROM possession WHERE source = ? "
                           "AND until IS NULL", (schema.SOURCE,)).fetchall())
    assert edges and {tuple(r) for r in edges} == {tuple(r) for r in open_}


@pytest.mark.parametrize("table, us, them", [("grudge", "holder", "target"),
                                              ("debt", "debtor", "creditor")])
def test_v3_a_grudge_or_a_debt_is_caused_by_an_event_naming_both(silo_v3, table, us, them):
    """Except a cleaning's kin, who are in its report as `kin` and blame the
    accuser or the Sheriff, who is in it too."""
    _, schema, db = silo_v3
    total = db.execute(f"SELECT COUNT(*) FROM {table} WHERE source = ?",
                       (schema.SOURCE,)).fetchone()[0]
    assert total > 50
    assert db.execute(
        f"SELECT COUNT(*) FROM {table} t WHERE t.source = ? AND NOT ("
        f"EXISTS (SELECT 1 FROM participant x WHERE x.source = t.source "
        f"AND x.event = t.cause AND x.person = t.{us}) AND "
        f"EXISTS (SELECT 1 FROM participant x WHERE x.source = t.source "
        f"AND x.event = t.cause AND x.person = t.{them}))",
        (schema.SOURCE,)).fetchone()[0] == 0
    assert db.execute(
        f"SELECT COUNT(*) FROM {table} t JOIN event v ON v.source = t.source "
        f"AND v.id = t.cause WHERE t.source = ? AND v.year <> t.year",
        (schema.SOURCE,)).fetchone()[0] == 0


def test_v3_grudges_form_only_between_people_who_meet(history, monkeypatch):
    """Each two-party theft, dispute or loan is between a person and somebody
    `Ledger.met` returned for them that year - crew, household, the flats
    beside and across, a committee - checked as the report is written, and
    the other party is in that flat, crew or committee at the time."""
    import motives

    seen: dict[str, object] = {}
    met, event = motives.Ledger.met, history.History._event

    def recording_met(self, p, year):
        found = met(self, p, year)
        seen["last"] = (p.index, set(found))
        crew = set(self.h.crews.get(p.crew, ())) if p.crew else set()
        floor = p.home[0] if p.home else None
        for i in found:
            q = self.h.people[i]
            committee = {s[0] for s in p.seats if s[2] is None} & {
                s[0] for s in q.seats if s[2] is None}
            assert i in crew or (q.home and q.home[0] == floor) or committee, (p.name, q.name)
        return found

    checked = []

    def checking_event(self, year, kind, place, cause, roles):
        if kind in (motives.THEFT, motives.DISPUTE, motives.LOAN) and len(roles) == 2:
            who, near = seen["last"]
            pair = {p.index for p, _ in roles}
            assert who in pair and (pair - {who}) <= near, (kind, year)
            checked.append(kind)
        return event(self, year, kind, place, cause, roles)

    monkeypatch.setattr(motives.Ledger, "met", recording_met)
    monkeypatch.setattr(history.History, "_event", checking_event)
    history.simulate(2, 300)
    assert {motives.THEFT, motives.DISPUTE, motives.LOAN} <= set(checked)


def test_v3_a_live_grudge_edge_is_held_by_the_living_and_cites_an_article(silo_v3):
    _, schema, db = silo_v3
    source = (schema.SOURCE,)
    edges = db.execute("SELECT COUNT(*) FROM edge WHERE source = ? AND relation IN "
                       "('bears_grudge_against', 'owes')", source).fetchone()[0]
    assert edges > 10
    assert db.execute(
        "SELECT COUNT(*) FROM edge e JOIN person p ON p.source = e.source "
        "AND p.name = e.subject WHERE e.source = ? AND e.relation IN "
        "('bears_grudge_against', 'owes') AND p.died IS NOT NULL", source).fetchone()[0] == 0
    # Every edge's lead sentence cites an event, and every cited event is an
    # article the walk reaches from both of them.
    leads = dict(db.execute("SELECT title, lead FROM article WHERE source = ?", source))
    titles = set(leads)
    uncited = []
    for subject, relation, obj in db.execute(
            "SELECT subject, relation, object FROM edge WHERE source = ? AND relation IN "
            "('bears_grudge_against', 'owes')", source):
        verb = "bears a grudge against" if relation == "bears_grudge_against" else "owes"
        said = leads[subject].partition(f" {verb} {obj}, from the ")[2]
        if said.split(".", 1)[0] not in titles:
            uncited.append((subject, relation, obj))
    assert uncited == []


def test_v3_no_lead_outgrows_what_the_device_reads(silo_v3):
    """The device reads 2,048 packed bytes of an article. The first draft
    named the Sheriff in every theft report, and at 10,000 the Sheriff's
    lead was 17,686 bytes of 'named in the report of the Theft'."""
    _, schema, db = silo_v3
    assert db.execute("SELECT MAX(length(lead)) FROM article WHERE source = ?",
                      (schema.SOURCE,)).fetchone()[0] < 2048


def test_v3_a_secret_is_a_held_thing_and_a_record_against_it(silo_v3):
    _, schema, db = silo_v3
    rows = db.execute(
        "SELECT s.person, s.kind, s.subject, s.fact, s.record, x.person AS holder "
        "FROM secret s LEFT JOIN possession x ON x.source = s.source "
        "AND x.item = s.subject AND x.until IS NULL WHERE s.source = ?",
        (schema.SOURCE,)).fetchall()
    assert rows, "no secret at all, so nothing here was checked"
    for r in rows:
        assert r["holder"] == r["person"]
        assert r["subject"] in r["fact"] and r["subject"] in r["record"]
        assert r["kind"] in ("stolen", "kept", "drawn")


@pytest.fixture(scope="session")
def v3_cases(silo_v3):
    """Cases from the version 3 corpus, the seeds that make one."""
    import cases

    def case_or_none(seed):
        try:
            return cases.generate(db, seed)
        except cases.Unfair:
            return None

    _, _, db = silo_v3
    made = [c for c in map(case_or_none, range(8)) if c is not None]
    assert made
    return made


def test_v3_a_case_has_two_motives_and_somebody_without_one(v3_cases):
    """Motive narrows the circle and alibis decide it: at least two had a
    motive, somebody had none, the killer is one of those with one, and
    everybody else still has an alibi."""
    import cases

    for case in v3_cases:
        killer = next(s for s in case.circle if s.name == case.killer)
        assert killer.motive
        assert sum(s.motive is not None for s in case.circle) >= cases.MIN_MOTIVES
        assert any(s.motive is None for s in case.circle)
        # Anybody the file names could have been the killer: housed, and
        # alone behind their door.
        doors = cases._door_names(case.circle)
        assert all(s.flat and doors[s.flat] == s.name for s in case.circle if s.motive)
        assert case.survivors() == {case.killer}


def test_v3_the_file_names_every_motive_alike_and_in_name_order(v3_cases):
    """Nothing in the file singles out the killer: every motive-holder,
    sorted by name, in one form of words."""
    import cases

    for case in v3_cases:
        dossier = next(c.text for c in case.clues if c.kind == cases.FILE)
        # The signposts follow the motives, and name no one.
        dossier = dossier.removesuffix("".join(f" {line}." for line in case.signposts))
        named = [s for s in case.circle if s.motive]
        assert [s.name for s in named] == sorted(s.name for s in named)
        assert dossier.endswith("; ".join(f"{s.name}, {s.motive}" for s in named) + ".")
        assert all(s.motive.startswith("named with the deceased in the ") for s in named)
        for s in case.circle:
            assert (s.name in dossier) == (s.motive is not None)


def test_v3_every_event_the_file_cites_is_an_article(silo_v3, v3_cases):
    _, schema, db = silo_v3
    titles = {t for (t,) in db.execute("SELECT title FROM article WHERE source = ?",
                                       (schema.SOURCE,))}
    cited = [s.cause for case in v3_cases for s in case.circle if s.cause]
    assert cited
    assert [c for c in cited if c not in titles] == []


def test_v3_a_debt_is_repaid_or_ended_by_a_death(lived):
    """Thrift repays; a death ends the rest. Every settled debt says which,
    in its year, and a repaid one's debtor was alive to repay it."""
    people, debts = lived.people, lived.ledger.debts
    assert {d.how for d in debts} >= {"repaid", "creditor died", "debtor died"}
    for d in debts:
        if d.how == "repaid":
            assert d.settled > d.year
            assert people[d.debtor].died is None or people[d.debtor].died >= d.settled
        elif d.how == "creditor died":
            assert people[d.creditor].died == d.settled
        elif d.how == "debtor died":
            assert people[d.debtor].died == d.settled
        else:
            assert d.settled is None and people[d.debtor].died is None
            assert people[d.creditor].died is None


def test_v3_a_grudge_fades_by_half_each_half_life_and_dies_below_live(history):
    import motives

    quarrel = motives.Grudge(0, 1, 100, 0, motives.QUARREL)
    assert quarrel.strength(100) == 0.5
    assert quarrel.strength(100 + int(motives.HALF_LIFE)) == pytest.approx(0.25)
    assert quarrel.strength(100 + int(motives.HALF_LIFE) - 1) >= motives.LIVE
    assert quarrel.strength(100 + int(motives.HALF_LIFE) + 1) < motives.LIVE
    cells = motives.Grudge(0, 1, 100, 0, motives.CELLS)
    assert cells.strength(102) >= motives.LIVE > cells.strength(103)


def test_v3_only_a_pair_whose_grudges_sum_to_live_gets_an_edge(lived):
    """Between two of the living, the card has a grudge edge exactly when the
    pair's grudges, faded to the present, sum to `LIVE` or more."""
    import generate
    import motives

    ledger, people = lived.ledger, lived.people
    pairs: dict = {}
    for x in ledger.grudges:
        pairs.setdefault((x.holder, x.target), []).append(x)
    edges = {(e[0], e[2]) for e in ledger.edges if e[1] == motives.GRUDGE}
    both_alive = {k: v for k, v in pairs.items()
                  if people[k[0]].died is None and people[k[1]].died is None}
    live = {k for k, v in both_alive.items()
            if sum(x.strength(generate.NOW) for x in v) >= motives.LIVE}
    assert live and len(live) < len(both_alive)
    assert {k for k in edges if k in both_alive} == live


# --- version 3: the plant (issue #138, phase 3) ---------------------------------


def _plant(history, seed: int, target: int, knock: float):
    """One history at a given shop-knock rate: (the `Upkeep`, the world)."""
    import upkeep

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(upkeep, "SHOP_KNOCK", knock)
        h = history.History(seed, target)
        return h.upkeep, h.run()


@pytest.fixture(scope="session")
def calm(history):
    """Seeds 1 to 4 with no knocks: SimSilo's baseline, which never runs short."""
    return [_plant(history, seed, 300, 0.0) for seed in (1, 2, 3, 4)]


@pytest.fixture(scope="session")
def knocked(history):
    """A silo whose shops are knocked twice as often as the default, at a
    seed where that ran some stores dry and not others: 25 failures for want
    of a part, 21 of them refused, 4 filled late."""
    return _plant(history, 3, 300, 0.04)


def test_v3_switching_the_plant_off_changes_no_birth(history, lived):
    """The plant reads the staff, the crews and the Quartermaster, and
    writes only reports and its own ledgers."""
    import upkeep

    without = history.simulate(SEED, PEOPLE, plant=False)
    assert _fingerprint(lived) == _fingerprint(without)
    assert {e.kind for e in without.events} & set(upkeep.KINDS) == set()
    assert without.upkeep is None
    assert {e.kind for e in lived.events} >= {upkeep.PUMP_FAILURE, upkeep.GENERATOR_TRIP}


def test_v3_the_same_seed_keeps_the_same_plant(history):
    once, _ = _plant(history, 2, 300, 0.05)
    again, _ = _plant(history, 2, 300, 0.05)
    assert once.part_rows == again.part_rows
    assert once.asset_rows == again.asset_rows
    assert once.failures == again.failures
    assert once.requisitions == again.requisitions


def test_v3_no_part_is_used_from_an_empty_store(knocked):
    """Each year's stock is last year's, plus what the shop made, less what
    was used, and never below nothing; the founding store is a year's use."""
    plant, _ = knocked
    held = dict(plant.demand)
    wrong = []
    for year, part, _, made, used, stock in plant.part_rows:
        if used > held[part] + made + 1e-9 or stock < 0 \
                or stock != pytest.approx(held[part] + made - used, abs=1e-6):
            wrong.append((year, part, held[part], made, used, stock))
        held[part] = stock
    assert wrong == []
    assert any(used < need for _, _, need, _, used, _ in plant.part_rows)


def test_v3_without_knocks_every_part_ends_each_year_at_ninety_days(calm):
    """SimSilo's baseline holds every line at 80 to 90 days of demand
    (`design.md:966-969`), and so does ours with no knocks."""
    days = {round(stock / need * 365, 6) for plant, _ in calm
            for _, _, need, _, _, stock in plant.part_rows}
    assert min(days) >= 80
    assert max(days) <= 90


def test_v3_without_knocks_the_plant_stays_in_good_order(calm):
    for plant, _ in calm:
        conditions = [c for _, _, c in plant.asset_rows]
        assert sum(conditions) / len(conditions) >= 0.95
        assert not any(f.short for f in plant.failures)
        assert plant.requisitions == []


def test_v3_failures_follow_each_units_share_of_the_hours(calm):
    """With every unit in good order, a class fails in proportion to its
    upkeep hours: a chi-squared over the 24 classes and seeds 1 to 4, under
    the 0.1% critical value for 23 degrees of freedom."""
    from collections import Counter

    import economy

    expected: Counter = Counter()
    seen: Counter = Counter()
    for plant, _ in calm:
        for i, unit in enumerate(economy.UNITS):
            expected[unit.asset.name] += plant.weight[i]
        seen.update(economy.UNITS[f.unit].asset.name for f in plant.failures)
    total = sum(seen.values())
    scale = total / sum(expected.values())
    chi2 = sum((seen[k] - e * scale) ** 2 / (e * scale) for k, e in expected.items())
    assert len(expected) == 24
    assert min(expected.values()) * scale >= 5
    assert chi2 < 49.73


def test_v3_a_unit_taken_down_reports_nothing_after(calm, knocked):
    """The authored Generator Three log has Generator One taken down in year
    206; no report of it may come later, and it uses no parts after."""
    import economy

    for plant, world in [*calm, knocked]:
        late = [world.events[f.event].title for f in plant.failures
                if economy.UNITS[f.unit].title == "Generator One"
                and world.events[f.event].year >= 206]
        assert late == []
        assert max(y for y, i, _ in plant.asset_rows if economy.UNITS[i].title
                   == "Generator One") == 205
    assert economy.OUT_OF_SERVICE == {"Generator One": 206}


def test_v3_every_plant_report_concerns_a_unit_on_the_card(silo_v3):
    """A plant report has one `concerned` edge, to an asset article whose
    title is in the report's cause; a `short_of` edge goes to a part."""
    import upkeep

    _, schema, db = silo_v3
    kinds = ", ".join("?" * len(upkeep.KINDS))
    reports = db.execute(f"SELECT title, cause FROM event WHERE source = ? AND kind IN ({kinds})",
                         (schema.SOURCE, *upkeep.KINDS)).fetchall()
    concerned = dict(db.execute(
        "SELECT e.subject, e.object FROM edge e JOIN entity_type t "
        "ON t.source = e.source AND t.entity = e.object AND t.kind = 'asset' "
        "WHERE e.source = ? AND e.relation = 'concerned'", (schema.SOURCE,)).fetchall())
    assert len(reports) > 100
    assert {title for title, _ in reports} == set(concerned)
    assert all(cause.startswith(concerned[title] + ", ") for title, cause in reports)
    stray = db.execute(
        "SELECT COUNT(*) FROM edge e WHERE e.source = ? AND e.relation = 'short_of' "
        "AND NOT EXISTS (SELECT 1 FROM entity_type t WHERE t.source = e.source "
        "AND t.entity = e.object AND t.kind = 'part')", (schema.SOURCE,)).fetchone()[0]
    assert stray == 0


def test_v3_a_failure_for_want_of_a_part_has_a_requisition_and_a_short_ledger(knocked):
    """Fair play: the part a report blames was short in the store that year,
    and the requisition for it names the same report."""
    import economy

    plant, world = knocked
    short = [f for f in plant.failures if f.short]
    ledger = {(year, part): (need, used) for year, part, need, _, used, _ in plant.part_rows}
    asked = {r.event: r for r in plant.requisitions}
    assert len(short) >= 10
    assert set(asked) == {f.event for f in short}
    for f in short:
        e, r = world.events[f.event], asked[f.event]
        need, used = ledger[e.year, f.part]
        assert used < need
        assert (r.year, r.unit, r.part) == (e.year, f.unit, f.part)
        assert f.part in dict(economy.UNITS[f.unit].asset.parts_bill)
        assert e.cause.endswith(f"for want of {economy.PART_TITLES[f.part].lower()}")


def test_v3_a_refusal_comes_from_that_years_quartermaster_and_an_empty_store(knocked):
    """The Quartermaster who refused was in office that year - the holder
    whose service ended soonest after it - and the store held less than one
    of the part when the year began."""
    import upkeep

    plant, world = knocked
    people = world.people
    never = 10**6
    ended = sorted((min(never if p.died is None else p.died,
                        never if p.retired is None else p.retired), p.index)
                   for p in people if p.job == upkeep.QUARTERMASTER)
    opening = {(year + 1, part): stock for year, part, *_, stock in plant.part_rows}
    opening.update({(1, part): need for part, need in plant.demand.items()})
    # One Quartermaster at a time: a term starts where the last one ended.
    starts = [0, *(end for end, _ in ended)]
    terms = [(start, end, i) for start, (end, i) in zip(starts, ended, strict=False)]
    refused = [r for r in plant.requisitions if r.outcome == upkeep.REFUSED]
    late = [r for r in plant.requisitions if r.outcome == upkeep.FILLED_LATE]
    assert len(refused) >= 10
    assert late
    for r in refused:
        assert [i for start, end, i in terms if start <= r.year < end] == [r.decided_by]
        assert opening[r.year, r.part] < 1
        assert (r.decided_by, "refused") in world.events[r.event].roles
    assert all(opening[r.year, r.part] >= 1 for r in late)


def test_v3_a_machine_shop_knocked_to_nothing_mends_itself_again(history):
    """The Machine Shop makes the bolts that mend it. Without a floor on its
    tools it sat at condition 0 for good, its bolts short for want of its
    own capacity; with one it is back to 0.9 within 30 years."""
    import economy
    import upkeep

    shop = next(i for i, u in enumerate(economy.UNITS) if u.asset.name == "machine_shop")
    year = upkeep.Upkeep.year

    def knocked_in_year_50(self, y):
        if y == 50:
            self.condition[shop] = 0.0
        year(self, y)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(upkeep, "SHOP_KNOCK", 0.0)
        patch.setattr(upkeep.Upkeep, "year", knocked_in_year_50)
        plant = history.History(1, 300)
        plant.run()
    condition = {y: c for y, i, c in plant.upkeep.asset_rows if i == shop}
    assert condition[50] < 0.1
    assert max(condition[y] for y in range(51, 81)) >= 0.9


def test_v3_no_store_stays_short_for_long_at_the_default_knock_rate(history):
    """Measured over seeds 1 to 4 at 300 people and the default knock rate:
    the longest run of short years for one part is 6. A bound of 8 holds
    that with two years to spare, and fails if a shop can no longer mend."""
    import upkeep

    longest = 0
    for seed in (1, 2, 3, 4):
        plant, _ = _plant(history, seed, 300, upkeep.SHOP_KNOCK)
        run: dict[str, int] = {}
        for _, part, need, _, used, _ in plant.part_rows:
            run[part] = run.get(part, 0) + 1 if used < need - 1e-9 else 0
            longest = max(longest, run[part])
    assert longest <= 8
