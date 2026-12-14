#!/usr/bin/env python3
"""
A murder nobody wrote, from the silo, provably fair.

    python data/silo/cases.py --seed 7              # the case sheet
    python data/silo/cases.py --seed 7 -o CASE.bin  # the whole silo, with it in
    python data/silo/cases.py --seeds 100           # the baseline

A Golden Age puzzle is a victim, a closed circle, motive, opportunity, and
one lie. The corpus already holds every part, so this picks rather than
invents:

    victim        a death this year the archive calls natural causes
    the circle    spouse, household, neighbours, colleagues on the same
                  shift, a committee - the views, living only
    motive        one a relation: the flat, the room, the water, the
                  promotion, the vote
    opportunity   the duty list for the night; whoever was on it has an
                  alibi
    the lie       the killer is on the duty list, and a gate log says
                  where they really were

The clues are documents: things with a sentence on them, placed across the
silo so that finding them is the game, each with a rule that marks it
found. Nothing about the death is put in the archive, because the archive
is the Voice and the Voice says natural causes - that is the premise, and
`LOOKUP` will say it to your face.

## The proof, which is the point

A case ships only if the clues eliminate every suspect but one. `Case.
survivors` reads the clues the way a player would - a name on the duty
list is an alibi unless the gate log breaks it, a household's note is an
alibi - and `generate` refuses a case where two survive, naming them. Then
`libplan` finds a walkthrough on the actual world, so every clue is
reachable before the deadline, and the deadline is set from it. No Golden
Age author could run either check.

## Two lie shapes

The duty list is the first: the killer is on it, and the gate log says
where they really were. The second turns on presence (`libpresence`): the
killer tells the deputy they were home asleep at the hour of death, and
either their own shift had them at work - their department's rota says so
- or, off shift, the gate log does (a case of the second shape places both, so the
documents do not say which). Every innocent's alibi has to agree
with their shift: the night shift was on post, the rest were home. The
shape is the seed's parity, the way SimSilo decides night work by
`id % 100` - no draw, so adding it moved no odd seed's case, seed 7's
included - and a circle the second shape cannot alibi honestly (somebody
off shift with no home to have been in) falls back to the first.

## What version one is not

Documents from templates with holes, not prose anybody would call
writing. And the circle is small - three
to eight - so "accuse the spouse" is right about one time in six, which
`--seeds` measures and prints beside everything else, because a generator
that made the spouse guilty half the time would be a generator of one
story.
"""

from __future__ import annotations

import argparse
import sqlite3
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import buildworld
import schema

import buildif
import libplan
import libpresence
import libworld
from libworld import Rule, Thing, World

if TYPE_CHECKING:  # pragma: no cover - typing only
    import buildwikibin

DB_PATH = Path(__file__).resolve().parent.parent / "silo.db"

#: Fewer suspects than this is not a circle; more than this is a crowd the
#: parser could not name (a clue a suspect, and one word each).
MIN_CIRCLE, MAX_CIRCLE = 3, 8

#: What each kind of suspect wanted. The relation is the motive, and every
#: suspect has one, so the puzzle turns on opportunity - which is version
#: one, and the thing to widen next.
MOTIVES: dict[str, str] = {
    "spouse": "stood to keep the flat, which a widow keeps and a divorcee "
              "does not",
    "housemate": "had been refused the second room, twice, in writing",
    "neighbour": "had the water dispute, the one the ring still talks about",
    "colleague": "was next in line for the post the deceased was not going "
                 "to leave",
    "committee": "lost the vote the deceased carried, and said so",
}

#: How a clue got into the world. `roster` and `note` are alibis; `log` breaks
#: one; `notice` and `file` are the premise and the motives.
NOTICE, FILE, ROSTER, LOG, NOTE = "notice", "file", "roster", "log", "note"
#: The presence shape's two: what the killer told the deputy, and the rota
#: that says where their shift had them.
STATEMENT, ROTA = "statement", "rota"

#: Where each kind of document lies. A department name, or `RING` for the
#: ring of the flat the document is about. A rota lies in the department
#: whose rota it is.
RING = "\x00ring"
PLACES: dict[str, str] = {NOTICE: "Cafeteria", FILE: "Judicial",
                          ROSTER: "Sheriff's Office", LOG: "IT", NOTE: RING,
                          STATEMENT: "Sheriff's Office"}

#: The lie shapes, chosen by `seed % len(SHAPES)`: a claim to have been home
#: broken by a shift, and the duty list broken by the gate log. That order,
#: so the odd seeds - 7, the one on the card, among them - keep the case
#: they always had.
ON_DUTY, AT_HOME = "duty list", "home"
SHAPES = (AT_HOME, ON_DUTY)

#: The shapes whose worlds may name a suspect passed on the stair
#: (`World.sightings`). A sighting comes from the suspect's real shift, so
#: a shape opts in only when every document's claim has been held to that
#: shift by `_check_schedule` - otherwise the stair can put the killer on
#: the stair at 14:00 while the duty list has them on post all night, and
#: an innocent's note says home when the stair says otherwise. The duty-
#: list shape draws its roster and notes without that check, and the home
#: shape's claims cover only the hour of death, not the hours a journey
#: sees; so none opts in yet.
SIGHTED: frozenset[str] = frozenset()

#: The shapes whose worlds say the bell (`World.bells`, `libtime`): one line
#: on the turn a shift changes, and a fuller one the first time. Every shape
#: opts in: a changeover falls every 32 turns, so `case7.txt` (132 turns)
#: hears four of them, and that transcript was regenerated for it.
BELLED: frozenset[str] = frozenset(SHAPES)

#: The hour the gate log puts the killer on the stair, which is the hour of
#: death the presence shape holds every alibi against.
HOUR_OF_DEATH = 3

#: Words the documents are written with that the casebook repeats, so a
#: notebook line and its document are the same string and cannot drift:
#: what the death notice found, and the gate log's entry either side of
#: the name in it.
FOUND = "found at 0500, natural causes per Judicial. The door was not forced"
GATE_TIME = "0310"
GATE_SAW = "through, down. No return logged before 0600"

#: What the killer says when the door opens, by what gave them away.
GIVEAWAY = {LOG: "The gate log. I thought nobody read the gate log.",
            ROTA: "The rota. I said I was home, and the rota had me on shift."}

#: Where an alibi can put somebody. Strings, never None, so that "no claim"
#: and "home" cannot be mistaken for each other.
POST, HOME = "post", "home"

#: The night shift, which the duty list covers hour by hour.
NIGHT = libworld.on_duty(HOUR_OF_DEATH)
NIGHT_HOURS: tuple[int, ...] = tuple(
    (libworld.SHIFT_STARTS[NIGHT] + i) % 24 for i in range(libworld.SHIFT_HOURS))


@dataclass(frozen=True)
class Claim:
    """What an alibi says: somebody was `where` for every one of `hours`.
    The hours are the document's own - the duty list covers the night
    shift, a note and a statement only the hour of death - and
    `_check_schedule` holds each of them against `libpresence`."""

    where: str
    hours: tuple[int, ...]

#: The deadline, in turns, as a multiple of the walkthrough the planner
#: found. Three is generous; one would be a speedrun.
SLACK = 3

def deadline_for(commands: int) -> int:
    """Turns before the file closes. The clock is two bytes, so a silo
    crossed twice still fits three times over; the first version of this
    had a byte and had to give a long case no deadline at all."""
    return min(65535, SLACK * commands)


class Unfair(ValueError):
    """A case the generator will not ship, and why."""


#: The live motive edges a version 3 card carries, from `motives.py`. A case
#: reads the `grudge` and `debt` tables instead, which hold every one ever.
GRUDGE, OWES = "bears_grudge_against", "owes"

#: Motive-holders a version 3 circle needs, so a motive narrows the circle
#: and the alibis decide it.
MIN_MOTIVES = 2


@dataclass(frozen=True)
class Suspect:
    name: str
    how: str                 # a key of MOTIVES
    flat: str | None         # `2 600 A`, or None if unhoused
    floor: int | None
    #: `shift_is` and `works_in`, which the presence shape reads.
    shift: str | None = None
    department: str | None = None
    #: Version 3: the event behind any grudge or debt ever held between the
    #: suspect and the victim, either way round, in the file's neutral
    #: words; None for none. Version 1's motive is `MOTIVES[how]`, which
    #: everybody has.
    motive: str | None = None
    #: The title of the event `motive` cites, which is an article.
    cause: str | None = None
    #: Version 3: how they answer at the door, one of `MANNERS`, picked by
    #: `manner_of` from their temper, piety and curiosity; None for the
    #: plain register every version 1 suspect has.
    manner: str | None = None

    @property
    def shift_number(self) -> int | None:
        """The shift as `C_SHIFT` numbers it, or None."""
        if self.shift in libpresence.SHIFTS:
            return libpresence.SHIFTS.index(self.shift)
        return None


@dataclass
class Clue:
    kind: str
    word: str                # the thing's name, one word
    text: str
    subject: str | None      # what CONSULT and ASK hold up
    place: str               # a department, or a ring key `Ring N`
    #: Who this clue alibis, if anyone, and who it accuses.
    alibis: str | None = None
    accuses: str | None = None
    #: What an alibi of the presence shape claims, hour by hour. None is
    #: no claim held to the schedule - the duty-list shape's, which puts a
    #: name on the list whatever their shift.
    claim: Claim | None = None
    #: What the casebook repeats of this document: the words the writer
    #: put into `text`, from the same values, so the two cannot disagree.
    quote: str = ""


@dataclass
class Case:
    seed: int
    victim: str
    victim_flat: str
    victim_floor: int
    department: str
    shift: str
    day: int
    circle: list[Suspect]
    killer: str
    clues: list[Clue] = field(default_factory=list)
    walkthrough: list[str] = field(default_factory=list)
    #: Turns before the file closes.
    deadline: int = 0
    #: Which lie, one of `SHAPES`, and the document that breaks it.
    shape: str = ON_DUTY
    breaker: str = LOG
    #: The word of the document that breaks it, the thing a player shows.
    breaker_word: str = "log"
    #: Where the other documents are kept, as the Judicial file says it
    #: (`signposts`); written once the clues are.
    signposts: list[str] = field(default_factory=list)

    def survivors(self) -> set[str]:
        """Who the clues do not eliminate. Read the way a player reads them:
        the duty list is an alibi unless the gate log breaks it, and a
        household's note is an alibi. The killer had better be alone here."""
        alibied = {c.alibis for c in self.clues if c.alibis is not None}
        broken = {c.accuses for c in self.clues if c.accuses is not None}
        return {s.name for s in self.circle} - (alibied - broken)

    def sheet(self) -> str:
        lines = [f"seed {self.seed}: the death of {self.victim}, "
                 f"{self.department} ({self.shift}), {self.victim_flat}",
                 f"  recorded as natural causes on the {ordinal(self.day)}; it was not.",
                 f"  the circle ({len(self.circle)}):"]
        ledger = any(s.motive for s in self.circle)
        for s in self.circle:
            mark = "  <- the killer" if s.name == self.killer else ""
            why = (s.motive or "no motive on file") if ledger else MOTIVES[s.how]
            lines.append(f"    {s.name:28} {s.how:10} {why}{mark}")
        documents = [c for c in self.clues if c.text]
        lines.append(f"  the clues ({len(documents)}):")
        lines.extend(f"    {c.word:8} in {c.place:20} {c.text}" for c in documents)
        lines.append(f"  the lie: {self.shape}, broken by the {self.breaker}")
        lines.append(f"  survivors after every clue: "
                     f"{', '.join(sorted(self.survivors()))}")
        lines.append(f"  walkthrough: {len(self.walkthrough)} commands, "
                     f"deadline turn {self.deadline}")
        return "\n".join(lines)


# --- reading the corpus ---------------------------------------------------------


def _victims(db: sqlite3.Connection) -> list[tuple[str, int, str, str, str]]:
    """Deaths in the latest year, natural causes, housed: (name, died,
    address, department, shift), by name."""
    latest = db.execute(
        "SELECT MAX(died) FROM person WHERE source = ?", (schema.SOURCE,)
    ).fetchone()[0]
    if latest is None:
        raise Unfair("nobody in this corpus has died")
    rows = db.execute(
        "SELECT name, died, address, department, shift FROM person "
        "WHERE source = ? AND died = ? AND fate = 'Natural causes' "
        "AND address IS NOT NULL AND department IS NOT NULL "
        "ORDER BY name", (schema.SOURCE, latest)).fetchall()
    if not rows:
        raise Unfair(f"no natural death in year {latest} to make a murder of")
    return rows


def _alive(db: sqlite3.Connection, name: str) -> bool:
    """Alive, and old enough to be accused.

    A trade is the test of age. Under `--demography 1` everybody has one, so
    this is only "alive" there and every case it made is unchanged; under 2 a
    child has none, and a neighbour's four-year-old stops turning up as the
    killer - which, over 100 seeds, it did eight times.

    Under 3 a retiree keeps the trade on the record, so is admitted here: a
    retired spouse or neighbour is as able to poison a cup as anybody. Only
    the colleague tier leaves them out, in `_circle`.
    """
    row = db.execute("SELECT died, occupation FROM person WHERE source = ? "
                     "AND name = ?", (schema.SOURCE, name)).fetchone()
    return row is not None and row[0] is None and row[1] is not None


def _flat(db: sqlite3.Connection, name: str) -> tuple[str, int] | None:
    row = db.execute(
        "SELECT a.address, a.floor FROM residence r JOIN apartment a "
        "ON a.source = r.source AND a.floor = r.floor AND a.bearing = r.bearing "
        "AND a.ring = r.ring WHERE r.source = ? AND r.person = ? "
        "AND r.until IS NULL", (schema.SOURCE, name)).fetchone()
    return None if row is None else (row[0], row[1])


def _has_ledger(db: sqlite3.Connection) -> bool:
    """Whether this is a version 3 corpus with grudges and debts in it."""
    try:
        return bool(db.execute("SELECT EXISTS (SELECT 1 FROM grudge) "
                          "OR EXISTS (SELECT 1 FROM debt)").fetchone()[0] == 1)
    except sqlite3.OperationalError:     # a file from before the tables
        return False


def _motives(db: sqlite3.Connection, victim: str) -> dict[str, tuple[str, str]]:
    """Person -> (the event cited, the file's words) for their motive against
    ``victim``: any grudge or debt ever
    held between the two, either way round, faded and repaid included.

    It is said from the latest event behind any of them - latest year, then
    latest event, the rule `motives.Ledger._citable` uses to make those
    events articles - in words that are the same whoever held what, so
    nothing in the file says which motive is still live or whose it was.
    """
    latest: dict[str, tuple[int, int]] = {}
    for other, year, cause in db.execute(
            "SELECT CASE WHEN holder = :v THEN target ELSE holder END, year, cause "
            "FROM grudge WHERE source = :s AND (holder = :v OR target = :v) "
            "UNION ALL "
            "SELECT CASE WHEN debtor = :v THEN creditor ELSE debtor END, year, cause "
            "FROM debt WHERE source = :s AND (debtor = :v OR creditor = :v)",
            {"s": schema.SOURCE, "v": victim}):
        latest[other] = max(latest.get(other, (year, cause)), (year, cause))
    out: dict[str, tuple[str, str]] = {}
    for other, (_, cause) in sorted(latest.items()):
        title, what = db.execute("SELECT title, cause FROM event WHERE source = ? "
                                 "AND id = ?", (schema.SOURCE, cause)).fetchone()
        out[other] = (title, f"named with the deceased in the {title}, over {what}")
    return out


def _circle(db: sqlite3.Connection, rng: Random, victim: str,
            department: str, shift: str,
            motives: dict[str, tuple[str, str]] | None = None) -> list[Suspect]:
    """The living who were close, each once, nearest kind first. Within a
    kind, anybody with a motive against the victim comes first."""
    found: dict[str, str] = {}
    motives = motives or {}

    def add(names: list[str], how: str, limit: int) -> None:
        picked = [n for n in names if n != victim and n not in found
                  and _alive(db, n)]
        rng.shuffle(picked)
        picked.sort(key=lambda n: n not in motives)   # stable: v1 is unmoved
        found.update((name, how) for name in picked[:limit])

    add([r for (r,) in db.execute(
        "SELECT object FROM edge WHERE source = ? AND subject = ? "
        "AND relation = 'spouse_of'", (schema.SOURCE, victim))], "spouse", 1)
    add([r for (r,) in db.execute(
        "SELECT housemate FROM housemate WHERE source = ? AND person = ?",
        (schema.SOURCE, victim))], "housemate", 2)
    add([r for (r,) in db.execute(
        "SELECT neighbour FROM neighbour WHERE source = ? AND person = ?",
        (schema.SOURCE, victim))], "neighbour", 2)
    # Not the retired, who keep a department and shift on the record but
    # have not worked one since; only version 3 retires anybody.
    add([r for (r,) in db.execute(
        "SELECT name FROM person p WHERE source = ? AND department = ? "
        "AND shift = ? AND died IS NULL AND NOT EXISTS (SELECT 1 FROM fact f "
        "WHERE f.source = p.source AND f.subject = p.name "
        "AND f.property = 'retired') ORDER BY name",
        (schema.SOURCE, department, shift))], "colleague", 2)
    add([r for (r,) in db.execute(
        "SELECT committee_mate FROM committee_mate WHERE source = ? "
        "AND person = ?", (schema.SOURCE, victim))], "committee", 1)

    suspects = [_suspect(db, name, how, motives.get(name)) for name, how in found.items()]
    suspects.sort(key=lambda s: s.name)
    return suspects[:MAX_CIRCLE]


def _suspect(db: sqlite3.Connection, name: str, how: str,
             motive: tuple[str, str] | None = None) -> Suspect:
    flat = _flat(db, name)
    shift, department = db.execute(
        "SELECT shift, department FROM person WHERE source = ? AND name = ?",
        (schema.SOURCE, name)).fetchone() or (None, None)
    cause, why = motive if motive is not None else (None, None)
    manner = manner_of(_traits(db, name))
    if flat is None:
        return Suspect(name, how, None, None, shift, department, why, cause, manner)
    return Suspect(name, how, flat[0], flat[1], shift, department, why, cause, manner)


def _traits(db: sqlite3.Connection, name: str) -> tuple[int, int, int] | None:
    """Temper, piety and curiosity, as levels of 0 to 3, from a version 3
    corpus; None from any other, or for somebody it has no row for."""
    try:
        row = db.execute("SELECT temper, piety, curiosity FROM trait WHERE source = ? "
                         "AND person = ?", (schema.SOURCE, name)).fetchone()
    except sqlite3.OperationalError:     # a corpus from before the table
        return None
    return None if row is None else (row[0], row[1], row[2])


#: How somebody answers at the door, by the trait that is strongest in them.
CURT, FORMAL, RAMBLING = "curt", "formal", "rambling"
MANNERS = (CURT, FORMAL, RAMBLING)
#: A trait's level (`motives.level`, 0 to 3) from which it decides a manner.
MANNER_FROM = 2


def manner_of(traits: tuple[int, int, int] | None) -> str | None:
    """Temper makes somebody curt, piety formal and curiosity rambling: the
    strongest of the three at `MANNER_FROM` or above, the first of them on a
    tie, and the plain register below it or with no traits on record. A
    rule, so the manner of anybody can be worked out from the corpus."""
    if traits is None or max(traits) < MANNER_FROM:
        return None
    return MANNERS[traits.index(max(traits))]


# --- making the case --------------------------------------------------------------


def generate(db: sqlite3.Connection, seed: int) -> Case:
    """A case from this corpus and this seed, or `Unfair` with the reason.

    The same corpus and seed give the same case, because a mystery two
    builds disagreed about would be two mysteries.
    """
    rng = Random(seed)
    victims = _victims(db)
    rng.shuffle(victims)
    # Under a ledger the order stays the shuffle: a victim is any of this
    # year's natural deaths whose circle holds `MIN_MOTIVES` motives.
    ledger = _has_ledger(db)
    for name, _died, address, department, shift in victims:
        motives = _motives(db, name) if ledger else {}
        circle = _circle(db, rng, name, department, shift, motives)
        if len(circle) < MIN_CIRCLE:
            continue
        # Accused at their own door, so the door has to mean them: a flat
        # two suspects share names one of them, and an accusation at it
        # could not say which was meant.
        housed = [s for s in circle if s.flat is not None
                  and _door_names(circle).get(s.flat) == s.name]
        if ledger:
            # The motive narrows the circle and the alibis decide it: two
            # or more had a reason, somebody had none, and the killer is any
            # one of those with a reason, never the likelier of them.
            held = [s for s in circle if s.motive]
            if len(held) < MIN_MOTIVES or len(held) == len(circle):
                continue
            housed = [s for s in housed if s.motive]
            # Every name in the file must be one the killer could be. A
            # motive-holder sharing a door was never the killer, and a live
            # grudge is rarer among them (2 of 24 against 53 of 225), so
            # naming them made the live holders the likelier killers: 32
            # cases against 24.3 by chance, over 100 seeds.
            if len(housed) < len(held):
                continue
        if not housed:
            continue
        killer = rng.choice(housed)
        floor = int(address.split()[0])
        case = Case(seed=seed, victim=name, victim_flat=address,
                    victim_floor=floor, department=department, shift=shift,
                    day=rng.randint(2, 28), circle=circle, killer=killer.name)
        # No draw decides the shape, so a seed the first shape made is
        # made the same way it always was.
        if SHAPES[seed % len(SHAPES)] == AT_HOME and _alibied_by_shift(case):
            _write_presence_clues(rng, case)
            _check_schedule(case)
        else:
            _write_clues(rng, case)
        survivors = case.survivors()
        if survivors != {killer.name}:
            raise Unfair(f"the clues leave {', '.join(sorted(survivors))} "
                         f"standing; a case needs one")
        _sign(case)
        return case
    if ledger:
        raise Unfair(f"no death this year has a circle of {MIN_CIRCLE} with "
                     f"{MIN_MOTIVES} motives in it and somebody without one")
    raise Unfair(f"no death this year has a circle of {MIN_CIRCLE}")


def _door_names(circle: list[Suspect]) -> dict[str, str | None]:
    """Flat -> the one suspect its door names, or None where several
    suspects share it. A household is one door and one subject on it, so
    two suspects under one roof - housemates, two Gordons at `78 600 A` -
    leave a door that cannot be the accusation of either: the generator
    does not make either of them the killer, and the door keeps the
    household's own first-named tenant rather than naming one at random.
    """
    names: dict[str, str | None] = {}
    for s in circle:
        if s.flat is not None:
            names[s.flat] = None if s.flat in names else s.name
    return names


def _ledger(case: Case) -> bool:
    """A version 3 case: somebody's motive is an event, not their relation."""
    return any(s.motive for s in case.circle)


def motive_of(case: Case, s: Suspect) -> str | None:
    """What the Judicial file says `s` had against the victim, or None if
    it does not name them: version 1 gives everybody their relation's
    motive, version 3 names only those with a grudge or a debt. The file
    is written with this and the casebook repeats it."""
    return s.motive if _ledger(case) else MOTIVES[s.how]


def short_of(case: Case, s: Suspect) -> str | None:
    """The few words of the motive the Judicial file gives `s`, or None if it
    does not name them. The casebook's `SUSPECTS` words, and what a player
    asks about: `the post`, `the water dispute`."""
    if motive_of(case, s) is None:
        return None
    return s.cause if _ledger(case) and s.cause else MOTIVE_SHORT[s.how]


#: Every word `ASK <person> ABOUT <word>` takes for a motive, and how an answer
#: says it. One list for every case, whatever its file names: a case whose file
#: does not name a motive answers its word as a person the file does not tie to
#: it, so asking tells the player nothing of the circle before - or after - the
#: file is read. Version 1's `MOTIVE_SHORT` words come first, then the kinds of
#: event a version 3 file cites (`motives.KINDS` and the sending a kinsman's
#: grudge cites).
MOTIVE_TOPICS: tuple[tuple[str, str], ...] = (
    ("FLAT", "the flat"), ("SECOND", "the second room"),
    ("WATER", "the water dispute"), ("POST", "the post"), ("VOTE", "the vote"),
    ("THEFT", "a theft"), ("DISPUTE", "a dispute"), ("RATION", "a ration loan"),
    ("APPOINTMENT", "an appointment"), ("SENDING", "a sending to clean"))

#: The words alone, in `World.interview_words` order.
TOPIC_WORDS: list[str] = [word for word, _ in MOTIVE_TOPICS]


def motive_word(short: str | None) -> str | None:
    """The word a motive is asked about by: the first word of its few words
    that is not noise (`the post` is `POST`, `Dispute in Year 12 (2)` is
    `DISPUTE`), or None for no motive. Two motives with one word are one
    question: whoever the file ties to either is tied to it."""
    if short is None:
        return None
    word = next((w.upper() for w in short.split(" ")
                 if w and w.upper() not in libworld.NOISE_WORDS), "")
    return word[:libworld.MAX_WORD_LEN]


def _write_premise(case: Case) -> None:
    """The death notice and the Judicial file, which every shape has."""
    victim = case.victim
    case.clues.append(Clue(
        NOTICE, "notice",
        f"Death notice, {ordinal(case.day)}. {victim}, {case.department}, {case.shift}, "
        f"of {case.victim_flat}: {FOUND}.", victim, PLACES[NOTICE], quote=FOUND))

    # Version 3 names everybody with a motive, by name, in one form of
    # words, so the file narrows the circle and singles out nobody;
    # everybody had a motive in version 1, and its file is unchanged.
    circle = sorted(case.circle, key=lambda s: s.name)
    sep = ", " if _ledger(case) else " "
    quarrels = "; ".join(f"{s.name}{sep}{motive}" for s in circle
                         if (motive := motive_of(case, s)) is not None)
    case.clues.append(Clue(
        FILE, "file",
        f"Judicial file on {victim}, persons of interest: {quarrels}.",
        victim, PLACES[FILE]))


def _at_the_hour(s: Suspect) -> str | None:
    """Where the rota put `s` at the hour of death: `POST`, `HOME`, or
    None for anywhere else. The writer's guide; `_check_schedule` does not
    use it."""
    found = libpresence.scheduled(s.shift_number, HOUR_OF_DEATH)
    if found == libpresence.WORK:
        return POST
    return HOME if found is None else None


def _alibied_by_shift(case: Case) -> bool:
    """Whether every innocent has an alibi their own shift agrees with:
    on post if it was their shift, at home if it was not - which needs a
    home. The killer needs one too, to claim to have been in it."""
    return all(s.flat is not None or (
        s.name != case.killer and _at_the_hour(s) == POST)
        for s in case.circle)


def _write_presence_clues(rng: Random, case: Case) -> None:
    """The second shape. The killer told the deputy they were home asleep;
    the night shift was on the duty list and everybody else was home, by a
    neighbour's note - each alibi the one their shift allows. What breaks
    the killer's is their own department's rota, if the hour was their
    shift, and the gate log if it was not. The log and a rota for every
    department of the circle are placed either way."""
    killer = next(s for s in case.circle if s.name == case.killer)
    night = libworld.on_duty(HOUR_OF_DEATH)
    hours = _span(NIGHT_HOURS)
    case.shape = AT_HOME
    _write_premise(case)

    said = f"home asleep at {HOUR_OF_DEATH:02d}00"
    case.clues.append(Clue(
        STATEMENT, "statement",
        f"Statement to the deputy, the {ordinal(case.day + 1)}. {killer.name} of "
        f"{killer.flat} says they were {said} on the night of "
        f"the {ordinal(case.day)} and heard nothing.",
        killer.name, PLACES[STATEMENT], alibis=killer.name,
        claim=Claim(HOME, (HOUR_OF_DEATH,)), quote=said))

    innocents = [s for s in case.circle if s.name != killer.name]
    on_duty = [s.name for s in innocents if _at_the_hour(s) == POST]
    rng.shuffle(on_duty)
    if on_duty:
        case.clues.append(_roster(case, on_duty))
        case.clues.extend(Clue(ROSTER, "duty", "", None, PLACES[ROSTER],
                               alibis=n, claim=Claim(POST, NIGHT_HOURS))
                          for n in on_duty)

    noted = [s for s in innocents if _at_the_hour(s) == HOME]
    seen_home = "home at three in the morning"
    for index, s in enumerate(noted):
        assert s.flat is not None and s.floor is not None
        case.clues.append(Clue(
            NOTE, f"note{index + 1}",
            f"A note in a neighbour's hand: {s.name} of {s.flat} was {seen_home} "
            f"on the {ordinal(case.day + 1)} - the light was on "
            f"and the door shut. Signed, the household next along.",
            s.name, f"Ring {s.floor}", alibis=s.name,
            claim=Claim(HOME, (HOUR_OF_DEATH,)), quote=seen_home))

    # The gate log is placed whoever the killer is, and so is a rota for every
    # department the circle works in, the killer's among them: a rota only for
    # the killer's would name their department, and with it who they are.
    # Each lists who of the circle its department had on shift at the hour.
    on_post = _at_the_hour(killer) == POST
    # Who a rota contradicts is worked out, not written down: everyone it
    # puts on shift who claims to have been home.
    home = {c.alibis for c in case.clues
            if c.claim is not None and c.claim.where == HOME}
    on_shift = f"On shift {hours}"
    departments = sorted({s.department for s in case.circle if s.department})
    for number, department in enumerate(departments, start=1):
        rostered = sorted(s.name for s in case.circle
                          if s.department == department and _at_the_hour(s) == POST)
        breaks = on_post and department == killer.department
        caught = [n for n in rostered if n in home]
        if caught != ([killer.name] if breaks else []):
            raise Unfair(f"the {department} rota contradicts {caught}, "
                         f"{'not the killer alone' if breaks else 'an innocent'}")
        if breaks:
            case.breaker_word = f"rota{number}"
        case.clues.append(Clue(
            ROTA, f"rota{number}",
            f"Rota, {department}, {libpresence.SHIFTS[night]}, week "
            f"of the {ordinal(case.day)}. {on_shift}: "
            f"{', '.join(rostered) or 'none of the persons of interest'}.",
            killer.name if breaks else None, department,
            accuses=killer.name if breaks else None, quote=on_shift))
    case.breaker = ROTA if on_post else LOG
    case.clues.append(_gate_log(case, killer.name))


#: Where the file says each kind of alibi or breaking document is kept: what
#: it is, and a place. The place is the one every case has (the Sheriff's
#: Office, IT) or a kind of place, and never the actual ring or department: a
#: ring with a note on it is where an innocent lives and the killer's
#: departments are where rotas lie, so naming either would point at
#: somebody. "Any" is for a document a case may have none of.
KEPT: dict[str, tuple[str, str]] = {
    ROSTER: ("Any duty list", f"at the {PLACES[ROSTER]}"),
    STATEMENT: ("The deputy's statement", f"at the {PLACES[STATEMENT]}"),
    NOTE: ("Any neighbour's note", "on the ring of the household it concerns"),
    LOG: ("The gate log", f"at {PLACES[LOG]}"),
    ROTA: ("Any department's rota", "at that department"),
}

#: The kinds each shape signposts, in every case of it whoever the killer is:
#: the second shape places both the rota and the gate log, so neither one is
#: a sign of who was on the night post.
SIGNED = {ON_DUTY: (ROSTER, NOTE, LOG),
          AT_HOME: (ROSTER, STATEMENT, NOTE, LOG, ROTA)}

SHERIFF = PLACES[ROSTER]

#: What the casebook calls a signpost, before it.
SIGNPOST_LABEL = "Records"


def ordinal(n: int) -> str:
    """`1st`, `2nd`, `3rd`, `4th`, `11th`, `12th`, `13th`, `21st`."""
    if n % 100 in (11, 12, 13):
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def signposts(shape: str, day: int, place: str | None = None) -> list[str]:
    """The sentences that tell the player where the documents that decide
    the case are kept, in the order of `KEPT` and in the same words; with
    `place`, only those kept there. A function of the shape and the day and
    of nothing else: not the killer, their shift or their department. Never
    what a document says."""
    return [f"{what} for the night of the {ordinal(day)} is kept {where}"
            for kind, (what, where) in KEPT.items()
            if kind in SIGNED[shape] and place in (None, PLACES.get(kind))]


def _sign(case: Case) -> None:
    """Put the signposts in the Judicial file, which the death notice already
    points the player at, and in the case. The death notice, which is where
    the player starts, also says where the Sheriff's Office keeps its own."""
    case.signposts = signposts(case.shape, case.day)
    file = next(c for c in case.clues if c.kind == FILE)
    file.text += "".join(f" {line}." for line in case.signposts)
    notice = next(c for c in case.clues if c.kind == NOTICE)
    notice.text += "".join(f" {line}." for line in signposts(
        case.shape, case.day, SHERIFF))


def _roster(case: Case, on_duty: list[str]) -> Clue:
    """The duty list, the same in both shapes: the night shift's hours."""
    posted = f"on post from {_span(NIGHT_HOURS)}"
    return Clue(ROSTER, "roster",
                f"Duty list, night of the {ordinal(case.day)}, all departments. Logged "
                f"{posted}: {', '.join(on_duty)}. Signed by the dispatcher.",
                None, PLACES[ROSTER], quote=posted)


def _gate_log(case: Case, killer: str) -> Clue:
    """The gate log's one entry, the killer going down past the victim's
    level. The casebook's line is the level and the entry without the name."""
    return Clue(LOG, "log",
                f"Stair gate log, Level {case.victim_floor}, night of the "
                f"{ordinal(case.day)}. {GATE_TIME}: {killer}, {GATE_SAW}.",
                killer, PLACES[LOG], accuses=killer,
                quote=f"Level {case.victim_floor}, {GATE_TIME}, {GATE_SAW}")


def schedule_says(shift: int | None, hour: int) -> str | None:
    """Where `libpresence` puts somebody on `shift` at `hour`, as a claim
    would say it: `POST`, `HOME`, or None when it cannot say - the
    Cafeteria, or an hour errands are run and a hash decides."""
    found = libpresence.scheduled(shift, hour)
    if found == libpresence.WORK:
        return POST
    if found is not None or libpresence.away_mask(hour) & libpresence.ERRANDS:
        return None
    return HOME


def contradicted(case: Case, clue: Clue) -> list[int]:
    """The hours of `clue`'s claim its person's shift does not bear out."""
    assert clue.claim is not None and clue.alibis is not None
    s = next(s for s in case.circle if s.name == clue.alibis)
    return [h for h in clue.claim.hours
            if schedule_says(s.shift_number, h) != clue.claim.where]


def _check_schedule(case: Case) -> None:
    """The presence shape's half of the proof. Every innocent's alibi is
    where `libpresence` puts them for every hour it claims, and the
    killer's is not - by their shift, or by the gate log. `survivors` then
    reads the clues as before; this is what makes them true to the corpus.
    Read off `libpresence` directly, not the writer's `_at_the_hour`, so
    the writer cannot pass its own exam."""
    logged = {c.accuses for c in case.clues if c.kind == LOG}
    for clue in case.clues:
        if clue.alibis is None:
            continue
        if clue.claim is None:
            raise Unfair(f"{clue.alibis}'s alibi claims nothing the schedule "
                         f"can be held to")
        wrong = contradicted(case, clue)
        if clue.alibis == case.killer:
            if not wrong and clue.alibis not in logged:
                raise Unfair(f"{clue.alibis}'s lie is true to their shift "
                             f"and nothing else breaks it")
        elif wrong:
            raise Unfair(f"{clue.alibis}'s alibi is not where their shift "
                         f"had them at {wrong[0]:02d}00")


def _write_clues(rng: Random, case: Case) -> None:
    """The documents. Every innocent gets one alibi - the duty list or a
    neighbour's note, by the seed - and the killer gets the lie and the
    log that breaks it. `survivors` is what checks this did what it says."""
    circle = case.circle
    killer = next(s for s in circle if s.name == case.killer)
    _write_premise(case)

    on_duty = [killer.name]
    noted: list[Suspect] = []
    for s in circle:
        if s.name == killer.name:
            continue
        if s.flat is not None and rng.random() < 0.5:
            noted.append(s)
        else:
            on_duty.append(s.name)
    rng.shuffle(on_duty)
    case.clues.append(_roster(case, on_duty))
    # One thing carries the whole list. These rows are how `survivors` reads
    # it, one alibi a name, and they have no text so nothing emits them.
    case.clues.extend(Clue(ROSTER, "duty", "", None, PLACES[ROSTER], alibis=n)
                      for n in on_duty)

    case.clues.append(_gate_log(case, killer.name))

    home = "home all night"
    for index, s in enumerate(noted):
        assert s.flat is not None and s.floor is not None
        case.clues.append(Clue(
            NOTE, f"note{index + 1}",
            f"A note in a neighbour's hand: {s.name} of {s.flat} was {home} "
            f"on the {ordinal(case.day)}. The light was on and the door shut. "
            f"Signed, the household next along.",
            s.name, f"Ring {s.floor}", alibis=s.name, quote=home))


# --- the world -------------------------------------------------------------------


def build_world(db: sqlite3.Connection, case: Case) -> World:
    """The whole silo with the case in it, planned, with the deadline set.

    Raises `Unfair` if the planner cannot reach every clue and the
    accusation, because a clue nobody can reach is the author cheating.
    """
    world = buildworld.build(db, buildworld.ALL, seeded=False)
    rooms = {room.name: i for i, room in enumerate(world.rooms)}

    # Every suspect alone behind a door answers at it, so that the door is
    # who is accused - the first-named tenant otherwise, which is also what
    # a door two suspects share keeps (see `_door_names`).
    subjects = _door_names(case.circle)
    for door in world.doors:
        title = _door_flat(world, door)
        if title is not None and subjects.get(title) is not None:
            door.subject = subjects[title]

    # The goal is met in order, so the clues go into it by how far down the
    # stair they lie: the planner collecting them in file order walked the
    # silo four times on the first real case, and a walkthrough that long
    # is a deadline nobody can be given.
    depth = _depths(world)
    emitted = sorted(
        (c for c in case.clues if c.text),
        key=lambda c: depth.get(rooms.get(_room_for(rooms, c.place), -1), 0))
    flags_from = world.flags - len(emitted) - 2
    if flags_from < 0:
        raise Unfair(f"{len(emitted)} clues want more flags than the world "
                     f"reserves")
    world.won, world.lost = world.flags - 2, world.flags - 1
    found: list[int] = []
    for index, clue in enumerate(emitted):
        key = _room_for(rooms, clue.place)
        if key not in rooms:
            raise Unfair(f"{clue.word} belongs in {clue.place}, which is not a "
                         f"room")
        world.things.append(Thing(clue.word, clue.text, rooms[key],
                                  subject=clue.subject))
        thing = len(world.things) - 1
        flag = flags_from + index
        found.append(flag)
        world.rules.append(Rule(when=[(libworld.C_HAVE, thing)],
                                then=[(libworld.A_SET, flag, 0)]))

    world.names = _names(world, case, emitted, found)
    world.casebook, world.known_by = casebook(case, world.names, emitted, found)
    things = {thing.name: index for index, thing in enumerate(world.things)}
    world.interview = interview(case, world.names, emitted, found,
                                [things[c.word] for c in emitted], flags_from)
    world.interview_words = list(TOPIC_WORDS)
    world.roles = _roles(case, rooms, emitted, found)
    _check_interview(case, world)
    world.sightings = case.shape in SIGHTED
    world.bells = case.shape in BELLED
    world.ring_lesson = world.bells and bool(world.doors)
    world.culprit = case.killer
    world.win_text = (f"There is a long silence at the door of {case.killer}. "
                      f"Then: '{GIVEAWAY[case.breaker]}' The deputy is "
                      f"already on the stair.")
    world.lose_text = ("The door of the accused stays shut, and the deputy "
                       "looks at his boots. One accusation is what the Pact "
                       "allows, and it was the wrong one.")
    world.goal = [(libworld.C_FLAG, f) for f in found] + [
        (libworld.C_FLAG, world.won), (libworld.C_NFLAG, world.lost)]
    world.messages.append(
        f"The {ordinal(case.day + 3)}. Judicial closes the file on {case.victim}: "
        f"natural causes, as recorded. Whatever you found stays found, and "
        f"unheard.")
    world.check()

    walkthrough = libplan.plan(world)
    if walkthrough is None:
        raise Unfair("the planner cannot reach the clues and the accusation: "
                     + libplan.explain(world))
    case.walkthrough = walkthrough
    case.deadline = deadline_for(len(walkthrough))
    world.rules.append(Rule(
        when=[(libworld.C_TURN, case.deadline)],
        then=[(libworld.A_PRINT, len(world.messages) - 1, 0),
              (libworld.A_SET, world.lost, 0)]))
    world.check()
    if libplan.plan(world) is None:
        raise Unfair("the deadline cut the walkthrough: "
                     + libplan.explain(world))
    return world


#: Places by what they are for: the word, and the department. The archive is
#: Judicial, where the file is; the deputy sits in the Sheriff's Office with
#: the duty list; the quartermaster is Supply.
ROLE_PLACES: dict[str, str] = {
    "ARCHIVE": PLACES[FILE], "ARCHIVIST": PLACES[FILE],
    "QUARTERMASTER": "Supply", "DEPUTY": PLACES[ROSTER]}
#: The stair gate, whose log is kept at `PLACES[LOG]`: that, until the log is
#: held, and then the landing the log names.
GATE = "GATE"


def _roles(case: Case, rooms: dict[str, int], emitted: list[Clue],
           found: list[int]) -> list[libworld.Role]:
    """The words `GO TO` takes besides a room's name. Every role is a place
    the notice or the file already names, or a department, and the same
    ones whoever the killer is: nothing here depends on a document's
    content but the level the gate log names, which the death notice gives
    as the victim's floor."""
    out = [libworld.Role(word, rooms[place])
           for word, place in ROLE_PLACES.items() if place in rooms]
    log = next((f for c, f in zip(emitted, found, strict=True) if c.kind == LOG), None)
    landing = rooms.get(f"Level {case.victim_floor}")
    if PLACES[LOG] in rooms and log is not None and landing is not None:
        out.append(libworld.Role(GATE, rooms[PLACES[LOG]], log, landing))
    return out


def _names(world: World, case: Case, emitted: list[Clue],
           found: list[int]) -> list[libworld.Name]:
    """The victim and the circle, by name: each with the door of their flat
    and the found-flags of the documents that name them - so `knock morris`
    works once a document saying Morris has been picked up, and `accuse
    lisa morris` at her door is `accuse 1000a`. Nothing per person is
    stored that the overlay did not already hold.

    The living carry their shift and workplace too, which is what
    `libtravel` reads to say a suspect was passed on the stair - image,
    from the corpus at build time, so a journey reads no card. The dead
    are passed by nobody."""
    doors = {_door_flat(world, door): index
             for index, door in enumerate(world.doors)}
    rooms = {room.name: index for index, room in enumerate(world.rooms)}
    living = [(s.name, s.flat, s.shift_number,
               rooms.get(s.department) if s.department else None)
              for s in case.circle]
    return [libworld.Name(
        title, door=doors.get(flat) if flat is not None else None,
        flags=tuple(flag for clue, flag in zip(emitted, found, strict=True)
                    if title in clue.text),
        shift=shift, work=work)
        for title, flat, shift, work in [
            (case.victim, case.victim_flat, None, None), *living]]


#: What each document is called in the casebook, before what it says.
LABELS = {NOTICE: "Death notice", FILE: "Judicial file", ROSTER: "Duty list",
          LOG: "Gate log", NOTE: "A neighbour's note",
          STATEMENT: "Their own statement", ROTA: "Rota"}

#: A motive in a few words for `SUSPECTS`, each a piece of its `MOTIVES`
#: sentence - `casebook` refuses one that is not.
MOTIVE_SHORT: dict[str, str] = {
    "spouse": "the flat", "housemate": "the second room",
    "neighbour": "the water dispute", "colleague": "the post",
    "committee": "the vote"}


def _span(hours: tuple[int, ...]) -> str:
    """`2200 to 0600`: a run of hours as the documents write it."""
    return f"{hours[0]:02d}00 to {(hours[-1] + 1) % 24:02d}00"


def _line(clue: Clue) -> str:
    """A document's casebook line: what it is called, and its `quote`."""
    label = f"{LABELS[ROTA]}, {clue.place}" if clue.kind == ROTA else LABELS[clue.kind]
    return f"{label}: {clue.quote}"


def casebook(case: Case, names: list[libworld.Name], emitted: list[Clue],
             found: list[int]) -> tuple[list[libworld.Note], int]:
    """`NOTES` and `SUSPECTS` for this case, and the flag that makes the
    circle known: the Judicial file's.

    Derived from the clue table: each person's motive, each alibi, and each
    record that names them - the gate log, a rota - shown by the flag the
    document sets when picked up, in words the document itself was written
    with (`Clue.quote`). Every person's lines are the same kinds in the
    same shape, the killer's as much as anybody's: the notebook puts down
    what the documents say and never which of them disagree.
    """
    flag = {clue.word: f for clue, f in zip(emitted, found, strict=True)}
    papers = {c.kind: c for c in emitted}
    known = flag[papers[FILE].word]
    # The document behind every alibi: the duty list's rows, one a name,
    # carry no text, and are the list's.
    alibi = {c.alibis: c if c.text else papers[c.kind]
             for c in case.clues if c.alibis is not None}

    def records(person: str) -> list[Clue]:
        return [c for c in emitted if (c.kind == LOG and c.accuses == person)
                or (c.kind == ROTA and person in c.text)]

    notice = papers[NOTICE]
    notes = [libworld.Note(0, _line(notice), flag[notice.word])]
    # Where the rest are kept, which the file says: under the victim, who is
    # nobody's alibi, once the file is read.
    notes.extend(libworld.Note(0, f"{SIGNPOST_LABEL}: {line}", known)
                 for line in case.signposts)
    for index, s in enumerate(case.circle, start=1):
        assert names[index].title == s.name
        # Only those the file names, in the file's words; in version 3 the
        # few words are the event it cites, which is in them.
        motive = motive_of(case, s)
        if motive is not None:
            short = short_of(case, s)
            assert short is not None
            if short not in motive:
                raise Unfair(f"the motive {short!r} is not in {motive!r}")
            notes.append(libworld.Note(index, f"{LABELS[FILE]}: {motive}", known,
                                       libworld.MOTIVE, short))
        if s.name in alibi:
            said = alibi[s.name]
            notes.append(libworld.Note(index, _line(said), flag[said.word],
                                       libworld.ALIBI))
        notes.extend(libworld.Note(index, _line(c), flag[c.word])
                     for c in records(s.name))
    return notes, known


#: What a suspect was to the victim, as they say it at the door. The
#: relation is the corpus's and the testimony's, and every suspect has one.
RELATION: dict[str, str] = {
    "spouse": "We were married.", "housemate": "We shared a flat.",
    "neighbour": "We were neighbours.", "colleague": "We worked the same shift.",
    "committee": "We sat on the same committee."}

#: Where a claim is written, as the person who made it says so.
WRITTEN = {ROSTER: "It is on the duty list.", NOTE: "It is on a neighbour's note.",
           STATEMENT: "It is in my statement to the deputy."}

#: What somebody says when a document that names them is held up at their
#: door, by its kind: one form of words a kind, filled with their name and
#: the document's own `quote`, so the killer shown the gate log says what
#: anybody named in a gate log would. None of it admits anything; the
#: confession is the accusation's (`GIVEAWAY`).
SHOWN_LINES: dict[str, str] = {
    FILE: "{name} reads their own line in the Judicial file and hands it back. "
          "'Judicial writes down every quarrel in the silo. A quarrel is not a "
          "death.'",
    ROSTER: "{name} finds their own name on the duty list. '{Quote}. The "
            "dispatcher signed it, not me.'",
    LOG: "{name} reads the entry twice. '{Quote}. A gate log says who went "
         "through a gate. It does not say why.'",
    NOTE: "{name} reads the note. '{Quote}. Ask the household next along; they "
          "wrote it.'",
    STATEMENT: "{name} reads the statement. '{Quote}. That is what I told the "
               "deputy, and I have not changed it.'",
    ROTA: "{name} finds their own name on the rota. '{Quote}. That is where the "
          "rota put the shift.'",
}


#: How a manner is heard: a sentence after whatever is said, never a word
#: of what is said. Version 1 suspects have none.
MANNER_LINES: dict[str, str] = {
    CURT: "They do not open the door any wider than that.",
    FORMAL: "They choose every word of it with care.",
    RAMBLING: "They go on a while after that, about nothing much.",
}


def _framed(text: str, manner: str | None) -> str:
    """An answer said in a manner: the same words, and the manner's line."""
    return text if manner is None else f"{text} {MANNER_LINES[manner]}"


def _night(name: str) -> str:
    """Where somebody was, before the player holds the document that says."""
    return (f"'Where I was that night is written down,' says {name}. 'Find it, "
            f"and you will not need me to tell you.'")


#: What the victim's name says when asked about the night: they are not there
#: to ask, and who is, is the household.
DEAD = "{name} is dead; ask their household."


def _motive_line(s: Suspect, phrase: str, theirs: bool) -> str:
    """`s` asked about one motive, once the file is read: in one form of
    words for everybody the file ties to it, with their relation to the
    victim, and in another for everybody it does not - which is also what
    any motive the file does not name at all gets. Nothing here is not on
    the page: the file says who had which motive and the relation is what
    every suspect already says at the door."""
    topic = phrase[:1].upper() + phrase[1:]
    if theirs:
        return (f"'{topic}? It is in the Judicial file against my name. "
                f"{RELATION[s.how]}' says {s.name}.")
    return f"'{topic}? That is not in the Judicial file against my name.' says {s.name}."


def interview(case: Case, names: list[libworld.Name], emitted: list[Clue],
              found: list[int], things: list[int],
              flags_from: int) -> list[libworld.Answer]:
    """What each suspect with a door says at it (`libinterview`).

    - **The night**: their claim in their alibi document's own words
      (`Clue.quote`), once that document is held; before it, one deflection,
      the same for everybody. In the presence shape the killer's claim is
      their own statement, which nobody else made - said aloud before the
      statement was found, its words would single them out.
    - **The victim**: what they were to them (`RELATION`).
    - **A motive** (`MOTIVE_TOPICS`, the same words in every case): once the
      file is held, one form of words for whoever the file ties to it and
      another for whoever it does not - and for everybody, if the file names
      nobody to it; before, the same shrug for everybody. So no word is
      known to be absent before the file is read, or after.
    - **The victim's own name**, asked about the night: they are dead, and
      the household is the one to ask (`DEAD`).
    - **A document shown** that names them: its kind's `SHOWN_LINES`, and a
      flag of its own, taken from below `flags_from`, that the goal and the
      planner can read. A document that does not name them is `NOT_MINE`.

    On a version 3 corpus each is said in the suspect's manner
    (`manner_of`): the same words, and the manner's sentence after them.
    """
    flag = {clue.word: f for clue, f in zip(emitted, found, strict=True)}
    papers = {c.kind: c for c in emitted}
    alibi = {c.alibis: c if c.text else papers[c.kind]
             for c in case.clues if c.alibis is not None}
    answers: list[libworld.Answer] = []
    shown = flags_from
    if names[0].door is not None:
        answers.append(libworld.Answer(0, libworld.NIGHT, DEAD.format(name=case.victim)))
    known = flag[papers[FILE].word]
    for index, s in enumerate(case.circle, start=1):
        assert names[index].title == s.name
        if names[index].door is None:
            continue                 # nowhere to be asked
        said = alibi[s.name]
        answers += [
            libworld.Answer(index, libworld.NIGHT, _framed(
                f"'I was {said.quote},' says {s.name}. '{WRITTEN[said.kind]}'",
                s.manner), gate=flag[said.word]),
            libworld.Answer(index, libworld.NIGHT, _framed(_night(s.name), s.manner)),
            libworld.Answer(index, libworld.ABOUT, _framed(
                f"'{case.victim}? {RELATION[s.how]}' says {s.name}.", s.manner))]
        for k, (word, phrase) in enumerate(MOTIVE_TOPICS):
            answers += [
                libworld.Answer(index, libworld.TOPIC + k, _framed(
                    _motive_line(s, phrase, motive_word(short_of(case, s)) == word),
                    s.manner), gate=known),
                libworld.Answer(index, libworld.TOPIC + k,
                                _framed(libworld.SHRUG, s.manner))]
        for clue, thing in zip(emitted, things, strict=True):
            if clue.kind in SHOWN_LINES and s.name in clue.text:
                shown -= 1
                answers.append(libworld.Answer(
                    index, libworld.SHOWN, _framed(_shown(clue, s.name), s.manner),
                    thing=thing, sets=shown))
    if shown < 0:
        raise Unfair(f"{flags_from - shown} answers want more flags than the "
                     f"world reserves")
    return answers


def _shown(clue: Clue, name: str) -> str:
    """A document of `clue`'s kind held up to `name`, who it names."""
    quote = clue.quote[:1].upper() + clue.quote[1:]
    return SHOWN_LINES[clue.kind].format(name=name, Quote=quote)


def _check_interview(case: Case, world: World) -> None:
    """The proof's half for the interview: nothing said at a door picks out
    the killer. For every question, the killer's answer with names and the
    documents' quotes masked is the answer an innocent gives to the same
    question about a document of the same kind - so a reply is fixed by
    the documents the player holds and whether they name the person asked,
    never by guilt - and every claim is said only once the document
    it quotes has been held, and by no other's flag."""
    titles = [n.title for n in world.names]
    quotes = sorted({c.quote for c in case.clues if c.quote}, key=len, reverse=True)
    kind_of = {thing.name: c.kind for thing in world.things
               for c in case.clues if c.word == thing.name}
    # The document whose flag gates an answer: picking it up sets it.
    word_of = {rule.then[0][1]: world.things[rule.when[0][1]].name for rule in world.rules
               if rule.when[0][0] == libworld.C_HAVE and rule.then[0][0] == libworld.A_SET}
    held_by = {flag: kind_of.get(word, "") for flag, word in word_of.items()}

    def mask(text: str) -> str:
        for title in titles:
            text = text.replace(title, "NAME")
        for quote in quotes:
            text = text.replace(quote, "QUOTE").replace(
                quote[:1].upper() + quote[1:], "QUOTE")
        for relation in RELATION.values():
            text = text.replace(relation, "RELATION")
        for line in MANNER_LINES.values():
            text = text.replace(f" {line}", "")
        return text

    # A motive is asked about by a word, and a person's answer is fixed by
    # whether the file ties them to it - the file's words, not the killer.
    topics = {libworld.TOPIC + k: word for k, word in enumerate(TOPIC_WORDS)}
    suspect = {s.name: s for s in case.circle}
    if world.interview_words != TOPIC_WORDS:
        raise Unfair(f"the words a motive is asked by are {world.interview_words}, "
                     f"not the same in every case")
    for s in case.circle:
        short = short_of(case, s)
        if short is not None and motive_word(short) not in TOPIC_WORDS:
            raise Unfair(f"{s.name}'s motive {short!r} has no word to ask it by, "
                         f"so the file would name them to a player who cannot ask")
    # A topic word that is a person's name or a door's mark is answered as the
    # topic, never as the person: the case is refused rather than ambiguous.
    marks = {d.name.upper() for d in world.doors}
    spoken = {w[:libworld.MAX_WORD_LEN].upper() for n in world.names
              for w in libworld.name_words(n.title)}
    things = {t.name.upper() for t in world.things}
    for word in TOPIC_WORDS:
        if word in marks or word in spoken or word in things:
            raise Unfair(f"the motive word {word!r} is also a name, a door or a document")
    shapes: dict[tuple[int, str, str, bool], set[str]] = {}
    for a in world.interview:
        if a.who == 0:               # the victim is nobody's alibi, and answers
            if a.text != DEAD.format(name=case.victim) or a.ask != libworld.NIGHT:
                raise Unfair(f"the victim says {a.text!r}")
            continue
        shown = kind_of[world.things[a.thing].name] if a.ask == libworld.SHOWN else ""
        gate = held_by.get(a.gate, "?") if a.gate != libworld.NONE else ""
        theirs = (a.ask in topics
                  and motive_word(short_of(case, suspect[titles[a.who]])) == topics[a.ask])
        if a.ask in topics and a.gate not in (libworld.NONE, world.known_by):
            raise Unfair(f"{titles[a.who]} answers a motive once a document is "
                         f"held that is not the Judicial file")
        shapes.setdefault((a.ask, shown, gate, theirs), set()).add(mask(a.text))
        claims = any(q in a.text for q in quotes)
        if a.ask == libworld.NIGHT and claims != (a.gate != libworld.NONE):
            raise Unfair(f"{titles[a.who]} says their claim "
                         + ("before its document is held" if claims
                            else "in words no document has"))
        if claims and a.ask == libworld.NIGHT:
            quoted = {c.word for c in case.clues if c.quote and c.quote in a.text}
            if word_of.get(a.gate) not in quoted:
                raise Unfair(f"{titles[a.who]} says their claim once a document "
                             f"is held that does not hold it: {sorted(quoted)}")
    for key, said in shapes.items():
        if len(said) > 1:
            raise Unfair(f"the answers to {key} are not one form of words, so "
                         f"one could pick out the killer: {sorted(said)}")


def _room_for(rooms: dict[str, int], place: str) -> str:
    """A department name as it is, or `Ring N` as the ring room's name."""
    return place if place in rooms else f"Level {place.split()[1]}, the ring"


def _depths(world: World) -> dict[int, int]:
    """Every room's distance from the start, which on a silo is how far down
    the stair it is."""
    depth = {world.start: 0}
    queue = [world.start]
    while queue:
        here = queue.pop(0)
        for target in world.rooms[here].exits.values():
            if target not in depth:
                depth[target] = depth[here] + 1
                queue.append(target)
    return depth


def _door_flat(world: World, door: libworld.Door) -> str | None:
    """`600A` on `Level 2, the ring` -> `2 600 A`, the apartment's address."""
    name = world.rooms[door.room].name
    if not name.endswith(", the ring"):
        return None
    floor = name.split()[1].rstrip(",")
    bearing, ring = door.name[:-1], door.name[-1]
    return f"{floor} {bearing} {ring}"


# --- the case on the card ---------------------------------------------------------


def world_for_seed(seed: int, db_path: Path = DB_PATH) -> World:
    """The whole silo with the case for `seed` in it, from the shipped
    database. `tools/transcript.py` names a case this way, and a machine
    without the database - CI - gets `FileNotFoundError` rather than a
    world that is not the one on the card."""
    if not db_path.exists():
        raise FileNotFoundError(f"no database at {db_path}; "
                                f"python data/silo/generate.py")
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return build_world(db, generate(db, seed))
    finally:
        db.close()


def card_spec(stem: Path, model: Path | None) -> buildwikibin.OracleSpec:
    """The oracle spec for a card already on disk, read back off its files
    the way the build wrote them - graph, names, relations, and the
    classifier if there is one. What `buildwikisearch.build_graph` returns,
    reconstructed, so a case can be put on a card that was built without
    one."""
    import buildwikibin
    import libgraphcard
    import libinfer
    import libnames

    graph = libgraphcard.CardGraph(stem.with_suffix(".GRF"))
    names = libnames.CardNames(stem.with_suffix(".NAM"))
    try:
        return buildwikibin.OracleSpec(
            graph_name=stem.with_suffix(".GRF").name.upper(),
            forward_at=graph.forward_at, num_edges=graph.num_edges,
            types_at=graph._types_at - 8 * len(graph.type_names),
            num_types=len(graph.type_names), num_docs=graph.num_docs,
            digest=graph.digest, paths=graph.paths,
            model=(libinfer.load_for_build(str(model), report_io=False)
                   if model is not None and model.exists() else None),
            names_name=stem.with_suffix(".NAM").name.upper(),
            num_names=names.count, relations=graph.relations)
    finally:
        graph.close()
        names.close()


def merged(stem: Path, world: World, model: Path | None) -> bytes:
    """The oracle binary carrying `world`, over the card at `stem`."""
    import buildwikibin
    import libcompose

    spec = card_spec(stem, model)
    with stem.with_suffix(".DAT").open("rb") as dat:
        compose = libcompose.read_trailer(dat)    # whatever the card was built to say
    return buildwikibin.build(
        spec.num_docs, stem.with_suffix(".IDX").name.upper(),
        stem.with_suffix(".DAT").name.upper(), oracle=spec, world=world,
        compose=compose).build()


def play(binary: bytes, files: dict[str, bytes], commands: list[str],
         win_text: str) -> tuple[int, int, bool]:
    """The walkthrough through the emulator: (instructions, card bytes,
    whether it won). The last command quits, so the run ends."""
    from libhost import AgonHost

    quit_word = "!" if files else "quit"
    host = AgonHost(stdin=[*commands, quit_word], files=files)
    out = host.run(binary, max_cycles=2_000_000_000)
    won = " ".join(win_text.split()) in " ".join(out.split())
    return host.cpu.instructions, host.io_bytes, won


def card_files(stem: Path) -> dict[str, bytes]:
    return {stem.with_suffix(s).name.upper(): stem.with_suffix(s).read_bytes()
            for s in (".IDX", ".DAT", ".GRF", ".NAM")
            if stem.with_suffix(s).exists()}


# --- the baseline ----------------------------------------------------------------


def baseline(db: sqlite3.Connection, seeds: int) -> str:
    """Over `seeds` cases: how often the spouse did it, how big a circle is,
    how long a walkthrough is. The first is the number that would make this
    a generator of one story."""
    spouse = made = refused = 0
    sizes: list[int] = []
    for seed in range(seeds):
        try:
            case = generate(db, seed)
        except Unfair:
            refused += 1
            continue
        made += 1
        sizes.append(len(case.circle))
        killer = next(s for s in case.circle if s.name == case.killer)
        spouse += killer.how == "spouse"
    if not made:
        return f"{refused} of {seeds} seeds refused, none made"
    return (f"{made} cases from {seeds} seeds ({refused} refused)\n"
            f"  circle {statistics.mean(sizes):.1f} suspects, "
            f"{min(sizes)} to {max(sizes)}\n"
            f"  the spouse did it {spouse / made:.0%} of the time - "
            f"a guess, against 1 in {statistics.mean(sizes):.0f}")


def motive_report(db: sqlite3.Connection, seeds: int) -> str:
    """Over `seeds` cases: does the event log give anybody a motive?

    Issue #126's question, as a count: suspects in the circle who were
    named in an event with the victim. The rest says why the answer is what
    it is - how old the victims are, whether they are in the log at all,
    how long ago, and whether the suspects are. Only version 3 has a log;
    the others report none.
    """
    has_log = db.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' "
                         "AND name = 'participant'").fetchone()[0]
    if not has_log or not db.execute("SELECT COUNT(*) FROM participant").fetchone()[0]:
        return "no event log in this corpus (only --demography 3 has one)"
    rows: list[tuple[int, int, int, int | None, float, int, str]] = []
    #: (motive-holders, live holders, killer is live, killer the only live)
    held: list[tuple[int, int, bool, bool]] = []
    for seed in range(seeds):
        try:
            case = generate(db, seed)
        except Unfair:
            continue
        names = {s.name for s in case.circle}
        # A live edge is what a door says aloud ("I have not forgiven
        # them"), so it is the tell to measure: uniform would put the
        # killer among the live as often as live / holders.
        live = names & {n for (n,) in db.execute(
            "SELECT subject FROM edge WHERE source = ? AND object = ? "
            "AND relation IN (?, ?)", (schema.SOURCE, case.victim, GRUDGE, OWES))}
        holders = sum(s.motive is not None for s in case.circle)
        held.append((holders, len(live), case.killer in live, live == {case.killer}))
        shared = {p for (p,) in db.execute(
            "SELECT DISTINCT b.person FROM participant a JOIN participant b "
            "ON b.source = a.source AND b.event = a.event AND b.person <> a.person "
            "WHERE a.source = ? AND a.person = ?", (schema.SOURCE, case.victim))}
        events, last = db.execute(
            "SELECT COUNT(*), MAX(e.year) FROM participant x JOIN event e "
            "ON e.source = x.source AND e.id = x.event WHERE x.source = ? "
            "AND x.person = ?", (schema.SOURCE, case.victim)).fetchone()
        born, died = db.execute("SELECT born, died FROM person WHERE source = ? "
                                "AND name = ?", (schema.SOURCE, case.victim)).fetchone()
        named = sum(db.execute("SELECT COUNT(*) FROM participant WHERE source = ? "
                               "AND person = ?", (schema.SOURCE, n)).fetchone()[0] > 0
                    for n in names)
        rows.append((len(names & shared), int(case.killer in shared), events,
                     None if last is None else died - last, died - born, named,
                     case.victim))
    if not rows:
        return f"0 cases from {seeds} seeds"
    gaps = [r[3] for r in rows if r[3] is not None]
    lines = ""
    if any(h[0] for h in held):
        spread = sorted(Counter(h[0] for h in held).items())
        lone = [h for h in held if h[1] == 1]
        lines = (
            f"  motive-holders in the circle: "
            f"{', '.join(f'{k}: {n}' for k, n in spread)} "
            f"(mean {statistics.mean(h[0] for h in held):.2f}); the file names "
            f"exactly 2 in {sum(h[0] == 2 for h in held)}\n"
            f"  live grudge or debt holders: {statistics.mean(h[1] for h in held):.2f} "
            f"a case; the killer is one in {sum(h[2] for h in held)} cases, "
            f"against {sum(h[1] / h[0] for h in held if h[0]):.1f} if the live "
            f"were no likelier\n"
            f"  one live holder in {len(lone)} cases, the killer in "
            f"{sum(h[3] for h in lone)}, against "
            f"{sum(1 / h[0] for h in lone if h[0]):.1f} by chance\n")
    return (f"{len(rows)} cases from {seeds} seeds\n" + lines +
            f"  suspects named in an event with the victim: "
            f"{statistics.mean(r[0] for r in rows):.2f} a case, in "
            f"{sum(r[0] > 0 for r in rows)} cases; the killer {sum(r[1] for r in rows)} "
            f"times\n"
            f"  victims {statistics.mean(r[4] for r in rows):.1f} years old on "
            f"average; {sum(r[2] > 0 for r in rows)} named in any event, the "
            f"latest a median {statistics.median(gaps) if gaps else 0:.0f} years "
            f"before the death\n"
            f"  suspects named in any event: "
            f"{statistics.mean(r[5] for r in rows):.2f} a case\n"
            f"  {len({r[6] for r in rows})} different victims")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--db", type=Path, default=DB_PATH)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=0,
                    help="run this many seeds and print the baseline instead")
    ap.add_argument("--motive-report", action="store_true",
                    help="with --seeds: count the suspects who were named in "
                         "an event with the victim (version 3 corpora)")
    ap.add_argument("-o", "--out", type=Path, help="write the eZ80 binary")
    ap.add_argument("--card", type=Path,
                    help="a card stem such as dist/SILO: carry the case on "
                         "the oracle binary over it rather than standalone")
    ap.add_argument("--model", type=Path, default=None,
                    help="the card's classifier; default beside --card")
    ap.add_argument("--play", action="store_true",
                    help="run the walkthrough in the emulator and say what "
                         "it cost")
    args = ap.parse_args()

    db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    try:
        if args.seeds:
            print(motive_report(db, args.seeds) if args.motive_report
                  else baseline(db, args.seeds))
            return 0
        try:
            case = generate(db, args.seed)
            world = build_world(db, case)
        except Unfair as why:
            print(f"refused: {why}", file=sys.stderr)
            return 1
    finally:
        db.close()

    print(case.sheet())
    print("  " + " / ".join(case.walkthrough))
    files: dict[str, bytes] = {}
    if args.card:
        model = args.model or args.card.parent / (
            f"{args.card.name.lower()}-relations.npz")
        image = merged(args.card, world, model)
        files = card_files(args.card)
        print(f"  on the card at {args.card}: {len(image):,} bytes, "
              f"{'with' if model.exists() else 'without'} the classifier")
    else:
        image = buildif.build(world).build()
        print(f"  standalone: {len(image):,} bytes, {len(world.rooms)} rooms, "
              f"{len(world.doors)} doors")
    if args.out:
        args.out.write_bytes(image)
        print(f"  wrote {args.out}")
    if args.play:
        instructions, io_bytes, won = play(image, files, case.walkthrough,
                                           world.win_text)
        print(f"  played: {len(case.walkthrough)} commands, "
              f"{instructions:,} instructions, {io_bytes:,} card bytes, "
              f"{'won' if won else 'DID NOT WIN'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
