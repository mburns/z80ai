"""Years that happen: version 3 of the silo, lived a year at a time.

    python data/silo/generate.py --demography 3      # --people is the living

Versions 1 and 2 draw a pedigree and then decide where everybody lived.
Version 3 founds a silo in year 0 and runs it to `NOW`, one year at a time:
deaths, careers, committee seats, pairing, the Birth Lottery, moves and
incidents, in that order, each reading the state the one before left. What it
adds to the corpus is what happened: a residence history (`tenancy`), an event
log (`event`, `participant`) and the edges that let the walk reach its
notable events. See
README.md, "Years that happen".

``--people`` means something different here. Versions 1 and 2 make that many
people over the whole archive; version 3 aims the Lottery at that many
*living*, the way the silo's own rule does, and the archive holds everybody
who lived since - nearly four times as many.

## Streams

Every subsystem draws from its own `Random`, seeded ``seed * STRIDE + i`` with
``i`` its place in `STREAMS`. Python's `hash` of a tuple is salted per process,
so it cannot seed anything reproducible; a stride can. Adding a subsystem at
the end of `STREAMS` therefore shifts none of the others, and switching
incidents off changes no birth, which `tests/test_silo.py` checks.

Incidents are kept out of the state on purpose. A death at work or a cleaning
is drawn by the death stream, which knows the trade loadings; the incident
stream only writes the report and picks who is named in it. If incidents
killed people, turning them off would change the Lottery's tickets.

## Parameters

Parameters after SimSilo's `data/silo.toml` and `people.rs` (MIT, Copyright (c)
2026 Michael Burns and Simsilo contributors): the hazard of death and its
infant term, the longevity trait, the occupational injury rates and their
fatal shares, the weekly pairing chance, the kinship limit, the Lottery's
ticket rule and caps, miscarriage and stillbirth, apprenticeship at 14,
the weekly transfer chance and retirement at 65. The department sizes come
from SimSilo's measured workers, and the job titles, their weights and the
home levels from its `roles.toml` and `levels.toml`, by way of `economy.py`.
The plant - its units, wear, upkeep hours, parts bills, shops and parts
stock - is its `assets.toml` and `parts.toml`, run a year at a time by
`upkeep.py`, and a plant in good order fails about once a year, its
storyteller's rate.
"""

from __future__ import annotations

import math
import sqlite3
from collections import deque
from dataclasses import dataclass
from itertools import accumulate
from random import Random

import economy
import generate as g
import motives
import schema
import upkeep
from generate import NOW, SHIFTS, Cohort, Event, Person, World

#: Version 3's departments: SimSilo's titles and level plan; see `economy`.
DEPARTMENTS = g.departments(3)

Home = tuple[int, int, str]

#: One `Random` per subsystem. Append, never insert: a stream's seed is its
#: position.
STREAMS: tuple[str, ...] = ("founding", "names", "death", "careers", "committees",
                            "pairing", "births", "moves", "incidents", "school",
                            "traits", "motives", "plant")
STRIDE = 1_000

# --- death --------------------------------------------------------------------

#: Yearly hazard ``(MAKEHAM + a * exp(b * age)) * (1.5 - longevity)``: a mode
#: near 85 at the mean longevity of 0.5. Under one year it is ``INFANT *
#: (1.5 - longevity)``, and nobody lives past `OLDEST`: a person is never
#: older than 100, in the year they die or at the present.
MAKEHAM = 0.0002
GOMPERTZ = (3e-5, 0.095)
INFANT = 0.01
OLDEST = 100
#: The trait is inherited as the mid-parent value pulled halfway back to the
#: mean, plus noise, and clipped to [0, 1].
LONGEVITY_SD = 0.15

#: Injuries per worker-year, and the share of them that kill. The fatal part,
#: rate times share, is the trade loading on the hazard of death: Mining
#: 0.15 x 2% = +0.003 a year, the three machinery trades 0.05 x 1% = +0.0005,
#: carrying in Supply and Recycling 0.04 x 0.2% = +0.00008, burns in the
#: Cafeteria 0.02 x 0.2% = +0.00004, and the fields 0.03 x 0.1% = +0.00003.
#: All SimSilo's, from its machinery, mine, carrying, burns and fields types.
INJURY_RATE: dict[str, float] = {
    "Mining": 0.15, "Mechanical": 0.05, "Electrical": 0.05, "Chemical": 0.05,
    "Cafeteria": 0.02, "Supply": 0.04, "Farms": 0.03, "Recycling": 0.04,
}
FATAL_SHARE: dict[str, float] = {
    "Mining": 0.02, "Mechanical": 0.01, "Electrical": 0.01, "Chemical": 0.01,
    "Supply": 0.002, "Recycling": 0.002, "Cafeteria": 0.002, "Farms": 0.001,
}
#: Yearly chance an adult is sent to clean. Not SimSilo's: about one
#: cleaning every two or three years at 10,000 living.
CLEANING = 5e-5

#: How a death is recorded under version 3. The first two are version 1's
#: `FATES`, so a cleaning reads the same in every version.
NATURAL, CLEANED, AT_WORK, INFANCY = g.FATES[1], g.FATES[0], "Killed at work", "Died in infancy"
FATES: tuple[str, ...] = (CLEANED, NATURAL, AT_WORK, INFANCY)

# --- pairing and births -------------------------------------------------------

#: A 3% chance a week of meeting somebody, as a yearly chance.
PAIR_RATE = 1 - (1 - 0.03) ** 52
PAIRING_AGE = (18, 45)
#: Candidates looked at per pairing, before proximity weights them. A
#: sample rather than the whole pool, so a year costs the same at any size.
SAMPLE = 24
#: Refused at or above this coefficient of relationship - twice the
#: coancestry, as SimSilo's `kinship` is - counting ancestors up to
#: `KIN_DEPTH` generations back. Siblings are 1/2, first cousins 1/8, and
#: first cousins once removed and half first cousins 1/16: all refused.
#: Second cousins, 1/32, are not.
KINSHIP_LIMIT = 0.05
KIN_DEPTH = 4
#: Proximity weights: how people meet.
SAME_CREW, SAME_CLASS, SAME_COMMITTEE, SAME_BAND = 3.0, 2.0, 2.0, 2.0
#: Levels per residential band, for `SAME_BAND`.
BAND = 12

#: The Lottery: tickets are last year's deaths plus a quarter of the gap to
#: the target, capped, and drawn among partnered women of `TICKET_AGE`.
#: SimSilo's cap of 260 a year is for its own 10,000, so it scales with the
#: target here: an absolute 260 topped a 20,000 silo out near 15,700.
TICKET_AGE = (20, 40)
GAP_SHARE = 0.25
TICKET_CAP = 260 / 10_000
TICKET_SHARE = 0.04
TICKET_RATE = 1.5 / 80
#: Conception within the ticket's year (ours, 90%), then no miscarriage
#: (12%) and no stillbirth (2%), collapsed to one draw.
BIRTH_SUCCESS = 0.9 * (1 - 0.12) * (1 - 0.02)
#: How far below the target the present may fall before version 3 refuses.
SHORTFALL = 0.15
#: The smallest target that kept its living at every seed from 1 to 10. Below
#: it the cap of 1.5 x target / 80 tickets, in whole tickets, is fewer births
#: than the deaths: at 100, one ticket a year against 1.3 deaths, and the
#: line dies out. At 150 every seed did, and at 200 one in ten.
MIN_PEOPLE = 250

# --- careers ------------------------------------------------------------------

APPRENTICE = 14
RETIREMENT = 65
#: Nobody younger is accused, blamed, or named as doing anything: a child
#: may be a resident in a fire report and nothing else.
RESPONSIBLE = g.WORKING_AGE
#: A 2% chance a week of moving from an overstaffed department to a short
#: one, as a yearly chance.
TRANSFER = 1 - (1 - 0.02) ** 52
COMING_OF_AGE = 18
#: A widow or widower with no child at home moves out with this chance.
WIDOW_MOVES = 0.5

#: Share of the working staff by department, planned: these are the
#: weights, and every department is hired to within 0.02 points of them at
#: 10,000 (README.md, "Jobs and levels, after SimSilo"). The figures they
#: come from are SimSilo's measured workers (`simsilo.MEASURED_WORKERS`,
#: 3,786 of them, as percentages), except supply's 6.6, which is the 250
#: its `roles.toml` plans, since SimSilo measures supply inside processing.
#: Mapped onto the fourteen departments the card and the classifier
#: already know (`economy.MEASURED_GROUPS`):
#:
#:   Farms 24: farms 24.5 + animals 2.1, less what Mining takes.
#:   Mechanical 12 + Electrical 8 + Water Treatment 3.5: maintenance 19.9,
#:   with the pump and plumbing shops counted as Water Treatment.
#:   Supply 12: porters 6.5 + supply 6.6, less the recycler.
#:   Nursery 10: education 10.6.
#:   Cafeteria 7: kitchens 8.1 and food processing, less processing's
#:   chemistry, which is Chemical's.
#:   Recycling 6: sanitation 6.4 and the recycler.
#:   IT 5 + Judicial 3: admin 11.9.
#:   Medical 3.5 and Sheriff 1, as SimSilo has them.
#:   Mining 3, not SimSilo's 0.8: 0.8% of 600 people is four miners and no
#:   crew, and the mine is where `Shaft Foreman`, the Mine Depth Review
#:   Board and the rockfalls live. Version 2 had 12, which made the
#:   deadliest trade the third largest.
#:   Chemical 2: processing's chemistry - the still, soap, rendering, tannery.
DEPARTMENT_WEIGHTS: dict[str, float] = {
    "Farms": 24, "Mechanical": 12, "Supply": 12, "Nursery": 10, "Electrical": 8,
    "Cafeteria": 7, "Recycling": 6, "IT": 5, "Water Treatment": 3.5,
    "Medical": 3.5, "Mining": 3, "Judicial": 3, "Chemical": 2,
    "Sheriff's Office": 1,
}
#: Department -> (its ordinary titles, their cumulative weights), for the
#: draw at hiring; see `economy.TITLE_WEIGHTS_V3`.
TITLE_DRAW: dict[str, tuple[list[str], list[float]]] = {
    dept: (jobs, list(accumulate(economy.TITLE_WEIGHTS_V3.get(j, 1.0) for j in jobs)))
    for dept in DEPARTMENTS for jobs in [g._ordinary_jobs(dept, 3)]}
TITLE_DEPARTMENT: dict[str, str] = {
    title: dept for dept, (_, jobs) in DEPARTMENTS.items() for title in jobs
    if title in g.TITLE_CAPS}

# --- incidents ----------------------------------------------------------------

#: Event kinds, which are also article titles. "Cleaning" is already a fate,
#: so the event is the sending.
INJURY, ACCIDENT, SENDING, TRANSFERRED = "Injury", "Fatal accident", "Sending to clean", "Transfer"
#: The storyteller: one notable incident every third year, of these kinds.
#: Thefts and disputes were here too; they are people's doing, so
#: `motives.Ledger` draws them from traits and who meets whom. Pump failures
#: were here as well, at the same rate as each of these; the plant's ledger
#: (`upkeep.py`) writes them now, with a cause, so the rate is what it was
#: for the two kinds left.
STORY: dict[str, float] = {"Rockfall": 2, "Fire": 2}
STORY_RATE = 1 / 3
CAUSES: dict[str, tuple[str, ...]] = {
    "Mining": ("loose rock", "a drill", "a haulage cart"),
    "Mechanical": ("a machine", "a burn", "a fall"),
    "Electrical": ("a shock", "a burn", "a fall"),
    "Chemical": ("a spill", "fumes", "a burn"),
    "Cafeteria": ("a burn", "a knife"),
    "Supply": ("a fall on the stairs", "a dropped load"),
    "Farms": ("a tool", "a fall from the racks"),
    "Recycling": ("a dropped load", "a fall on the stairs", "a sharp edge"),
    "Rockfall": ("a ceiling gave way", "a blasting error"),
    "Fire": ("old wiring", "a stove", "solvent"),
    SENDING: ("asked to clean", "sentenced"),
}
#: The most people named in one report, for the incidents that take a crew
#: or a corridor.
WITNESSES = 3
CORRIDOR = 8
EVENT_KINDS: tuple[str, ...] = (INJURY, ACCIDENT, SENDING, TRANSFERRED, *STORY,
                                *motives.KINDS, *upkeep.KINDS)
#: The kinds that always become articles and edges. Every event is in the
#: `event` and `participant` tables; an injury is most of them and nobody's
#: motive, and as an article it cost an FTS row, edges and two lead sentences
#: apiece. A theft, a dispute, a loan or an appointment is an article only
#: when it is the cause of a grudge or a debt the card carries.
NOTABLE: frozenset[str] = frozenset(EVENT_KINDS) - {INJURY} - set(motives.KINDS)
#: Roles a child may hold. Every other role is somebody doing something.
PASSIVE: frozenset[str] = frozenset({"resident"})


def stream(seed: int, name: str) -> Random:
    """The `Random` for one subsystem; see "Streams" above."""
    return Random(seed * STRIDE + STREAMS.index(name))


def hazard(age: int, longevity: float) -> float:
    """The yearly hazard of a natural death, before any trade loading."""
    if age < 1:
        return INFANT * (1.5 - longevity)
    return (MAKEHAM + GOMPERTZ[0] * math.exp(GOMPERTZ[1] * age)) * (1.5 - longevity)


def survival() -> list[float]:
    """The share alive at each age at the mean longevity: the stable age
    distribution the founders are drawn from."""
    alive, out = 1.0, []
    for age in range(OLDEST):
        out.append(alive)
        alive *= 1.0 - hazard(age, 0.5)
    return out


class Kinship:
    """Wright's coefficient of relationship, by the path method.

    For every ancestor two people share within `KIN_DEPTH` generations, each
    pair of lines of descent from it - one to each person - that meet at
    that ancestor and nowhere else adds one half to the power of the
    generations on both lines. A line through a parent who is itself shared
    is not counted again at the grandparent, which is how siblings come out
    at 1/2 rather than 3/4. The ancestor's own inbreeding is left out; with
    first cousins refused there is almost none to leave.
    """

    def __init__(self, people: list[Person]) -> None:
        self.people = people
        self.lines: dict[int, list[tuple[int, ...]]] = {}

    def _lines(self, p: Person) -> list[tuple[int, ...]]:
        """Every line upward from ``p``: ``(p, parent, grandparent, ...)``,
        up to `KIN_DEPTH` generations, ``(p,)`` included."""
        found = self.lines.get(p.index)
        if found is None:
            found = [(p.index,)]
            for i in (p.father, p.mother):
                if i is not None:
                    found += [(p.index, *line) for line in self._lines(self.people[i])
                              if len(line) < KIN_DEPTH + 1]
            self.lines[p.index] = found
        return found

    def relationship(self, a: Person, b: Person) -> float:
        theirs: dict[int, list[tuple[int, ...]]] = {}
        for line in self._lines(b):
            theirs.setdefault(line[-1], []).append(line)
        total = 0.0
        for mine in self._lines(a):
            for other in theirs.get(mine[-1], ()):
                if len(set(mine) & set(other)) == 1:
                    total += 0.5 ** (len(mine) + len(other) - 2)
        return total


def _clip(x: float) -> float:
    return min(1.0, max(0.0, x))


@dataclass
class _Seat:
    """One committee seat: who holds it, since when, and where in their
    `seats` list the record is, so it can be closed."""

    holder: Person | None = None
    ends: int = 0
    slot: int = 0


class _Flats:
    """Who lives where, now. A flat emptied this year is let from next year,
    so a tenancy that ends in y never overlaps one that begins in y."""

    def __init__(self, rng: Random) -> None:
        self.rng = rng
        self.floors: list[int] = []
        self.vacant: deque[Home] = deque()
        self.released: list[Home] = []
        self.occupants: dict[Home, set[int]] = {}

    def _open_floor(self) -> None:
        remaining = [n for n in range(1, g.LEVELS + 1) if n not in self.floors]
        if not remaining:
            raise RuntimeError("the silo is full; lower --people")
        floor = self.rng.choice(remaining)
        self.floors.append(floor)
        fresh = [(floor, b * schema.BEARING_STEP, ring)
                 for b in range(schema.BEARINGS) for ring in schema.RINGS]
        self.rng.shuffle(fresh)
        self.vacant.extend(fresh)

    def take(self) -> Home:
        if not self.vacant:
            self._open_floor()
        home = self.vacant.popleft()
        self.occupants[home] = set()
        return home

    def settle(self) -> None:
        """The year's emptied flats go on the list, longest-empty first."""
        self.vacant.extend(h for h in self.released if not self.occupants.get(h))
        self.released.clear()

    def every(self) -> list[Home]:
        return sorted((floor, b * schema.BEARING_STEP, ring) for floor in self.floors
                      for b in range(schema.BEARINGS) for ring in schema.RINGS)


class History:
    """The silo, from its founding to the present.

    `run` is the whole of it; each `_year_*` method is one subsystem and
    draws only from its own stream.
    """

    def __init__(self, seed: int, target: int, incidents: bool = True,
                 plant: bool = True) -> None:
        self.target = target
        self.incidents = incidents
        #: The plant writes reports too, so it runs only with the incidents.
        self.plant = plant and incidents
        self.rng = {name: stream(seed, name) for name in STREAMS}
        self.names = g.Names(seed)
        self.flats = _Flats(self.rng["moves"])
        self.people: list[Person] = []
        self.alive: dict[int, Person] = {}
        self.born_in: dict[int, list[Person]] = {}
        self.staff: dict[str, set[int]] = {d: set() for d in DEPARTMENTS}
        self.apprentice: dict[int, str] = {}
        self.holders: dict[str, list[int]] = {t: [] for t in g.TITLE_CAPS}
        self.crews: dict[str, set[int]] = {}
        self.crew_names: dict[tuple[str, str], list[str]] = {}
        self.cohorts: dict[str, Cohort] = {}
        self.crew_since: dict[int, int] = {}
        self.seats: dict[str, list[_Seat]] = {}
        self.events: list[Event] = []
        self.titles: dict[tuple[str, int], int] = {}
        self.kin = Kinship(self.people)
        self.census: list[tuple[int, int, int, int]] = []
        self.deaths_last = 0
        #: Founding only: a founding mother's index -> her household's.
        self.couple_of: dict[int, int] = {}
        self.had: set[tuple[int, int]] = set()
        #: Possessions, grudges and debts; it runs only with the incidents.
        self.ledger = motives.Ledger(self)
        #: The units, parts and shops (`upkeep.py`).
        self.upkeep = upkeep.Upkeep(self)

    # --- people -------------------------------------------------------------

    def _person(self, rng: Random, male: bool, surname: str, generation: int,
                born: int, parents: tuple[Person, Person] | None = None) -> Person:
        p = self.names.person(self.rng["names"], len(self.people), male, surname,
                              generation, born)
        p.traits = (motives.inherited_traits(self.rng["traits"], *parents) if parents
                    else motives.founder_traits(self.rng["traits"]))
        self.people.append(p)
        self.alive[p.index] = p
        self.born_in.setdefault(born, []).append(p)
        return p

    def _working(self, p: Person) -> bool:
        return bool(p.job) and p.retired is None

    def _spouse(self, p: Person) -> Person | None:
        """The living spouse, if any: the last one, since nobody remarries
        before being widowed."""
        if p.spouses and p.spouses[-1] in self.alive:
            return self.people[p.spouses[-1]]
        return None

    def _event(self, year: int, kind: str, place: str, cause: str,
               roles: list[tuple[Person, str]]) -> int:
        """Write a report; its index in `events`."""
        young = [(p.name, role) for p, role in roles
                 if role not in PASSIVE and year - p.born < RESPONSIBLE]
        if young:
            raise ValueError(f"a {kind} in year {year} names children: {young}")
        n = self.titles.get((kind, year), 0) + 1
        self.titles[kind, year] = n
        title = f"{kind} in Year {year}" + (f" ({n})" if n > 1 else "")
        event = Event(len(self.events), title, year, kind, place, cause,
                      [(p.index, role) for p, role in roles])
        self.events.append(event)
        for p, role in roles:
            p.events.append((event.index, role))
        return event.index

    # --- housing ------------------------------------------------------------

    def _move(self, p: Person, home: Home, year: int) -> None:
        if p.home is not None:
            self._leave(p, year)
            if p.tenancies and p.tenancies[-1][1] == year:
                p.tenancies.pop()
        p.tenancies.append((home, year, None))
        p.home, p.moved = home, year
        self.flats.occupants.setdefault(home, set()).add(p.index)

    def _leave(self, p: Person, year: int) -> None:
        if p.home is None or not p.tenancies:
            return
        home, since, _ = p.tenancies[-1]
        p.tenancies[-1] = (home, since, year)
        here = self.flats.occupants.get(home, set())
        here.discard(p.index)
        if not here:
            self.flats.released.append(home)

    def _minors_with(self, p: Person, year: int) -> list[Person]:
        if p.home is None:
            return []
        return [self.people[i] for i in sorted(self.flats.occupants.get(p.home, ()))
                if i in p.children and year - self.people[i].born < COMING_OF_AGE]

    # --- founding -----------------------------------------------------------

    def found(self) -> None:
        """Year 0: as many people as the target, aged by the survival curve.

        The adults pair off as version 1's cohorts do, and each child is given
        to a founding couple who could have had it - mother 20-40 and father
        18-55 at the birth, married by then, one child a year. A child no
        couple fits is a founder too, fostered by a household.
        """
        rng = self.rng["founding"]
        ages = rng.choices(range(OLDEST), weights=survival(), k=self.target)
        adults: list[Person] = []
        young: list[tuple[int, bool, float]] = []
        for age in ages:
            male, trait = rng.random() < 0.5, _clip(rng.gauss(0.5, LONGEVITY_SD))
            if age >= COMING_OF_AGE:
                p = self._person(rng, male, self.names.surname(), 0, -age)
                p.longevity = trait
                adults.append(p)
            else:
                young.append((age, male, trait))
        couples = g._pairs(rng, adults, self.people)
        for man, woman in couples:
            wed = min(0, max(man.born, woman.born) + rng.randint(18, 26))
            for a, b in ((man, woman), (woman, man)):
                a.spouses.append(b.index)
                a.wed.append(wed)
        by_mother: dict[int, list[tuple[Person, Person]]] = {}
        for man, woman in couples:
            by_mother.setdefault(woman.born, []).append((man, woman))
        households: list[list[Person]] = [[m, w] for m, w in couples]
        self.couple_of = {w.index: i for i, (_, w) in enumerate(couples)}
        paired = {p.index for c in couples for p in c}
        households += [[p] for p in adults if p.index not in paired]
        for age, male, trait in sorted(young):
            self._found_child(rng, -age, male, trait, by_mother, households)
        for household in households:
            home = self.flats.take()
            for p in household:
                self._move(p, home, 0)
                p.birth_level = home[0]
        careers = self.rng["careers"]
        for p in sorted(self.alive.values(), key=lambda q: q.index):
            age = -p.born
            if age >= g.WORKING_AGE:
                self._hire(careers, p, 0, self._short(careers))
                if age >= RETIREMENT:
                    self._retire(p, p.born + RETIREMENT)
            elif age >= APPRENTICE:
                self.apprentice[p.index] = self._short(careers)
        self._appoint(careers, 0)
        if self.incidents:
            self.ledger.found()

    def _found_child(self, rng: Random, born: int, male: bool, trait: float,
                     by_mother: dict[int, list[tuple[Person, Person]]],
                     households: list[list[Person]]) -> None:
        fits = [(m, w) for y in range(born - TICKET_AGE[1], born - TICKET_AGE[0] + 1)
                for m, w in by_mother.get(y, ())
                if 18 <= born - m.born <= g.FATHER_FERTILE[1] and born >= w.wed[0]
                and len(w.children) < g.MAX_CHILDREN and (w.index, born) not in self.had]
        if not fits:
            child = self._person(rng, male, self.names.surname(), 0, born)
            child.longevity = trait
            rng.choice(households).append(child)
            return
        father, mother = rng.choice(fits)
        child = self._person(rng, male, father.surname, father.generation + 1, born,
                             (father, mother))
        child.longevity = trait
        child.father, child.mother = father.index, mother.index
        father.children.append(child.index)
        mother.children.append(child.index)
        self.had.add((mother.index, born))
        # Couples are the first households, in the order `by_mother` saw them.
        households[self.couple_of[mother.index]].append(child)

    # --- one year -----------------------------------------------------------

    def run(self) -> World:
        self.found()
        self.census.append((0, len(self.alive), 0, 0))
        for year in range(1, NOW):
            births_before = len(self.people)
            deaths = self._year_deaths(year)
            self._year_careers(year)
            self._year_committees(year)
            self._year_pairing(year)
            self._year_births(year)
            self._year_moves(year, deaths)
            if self.incidents:
                self._year_incidents(year, deaths)
                if self.plant:
                    self.upkeep.year(year)
                self.ledger.year(year, [p for p, _, _ in deaths])
            self.flats.settle()
            self.deaths_last = len(deaths)
            self.census.append((year, len(self.alive), len(self.people) - births_before,
                                len(deaths)))
        return self._world()

    def _year_deaths(self, year: int) -> list[tuple[Person, str, str]]:
        """One uniform per living person, read against the hazards in turn:
        natural, then the trade's fatal injuries, then a cleaning.

        The age is the one completed when the year began, so last year's
        births face the infant hazard - deaths run before births in a year.
        """
        rng = self.rng["death"]
        dead: list[tuple[Person, str]] = []
        for p in list(self.alive.values()):
            age = year - p.born - 1
            u = rng.random()
            natural = hazard(age, p.longevity)
            work = (INJURY_RATE.get(p.department, 0.0) * FATAL_SHARE.get(p.department, 0.0)
                    if self._working(p) else 0.0)
            clean = CLEANING if age >= COMING_OF_AGE else 0.0
            # `age` is completed years; `year - p.born` is the age reached
            # this year, and nobody reaches 101.
            if year - p.born >= OLDEST or u < natural:
                dead.append((p, INFANCY if age < 1 else NATURAL))
            elif u < natural + work:
                dead.append((p, AT_WORK))
            elif u < natural + work + clean:
                dead.append((p, CLEANED))
        out = []
        for p, cause in dead:
            out.append((p, cause, p.crew))
            self._die(p, year, cause)
        return out

    def _die(self, p: Person, year: int, cause: str) -> None:
        p.died, p.fate = year, cause
        del self.alive[p.index]
        self._leave(p, year)
        self._off_work(p)
        for seats in self.seats.values():
            for seat in seats:
                if seat.holder is p:
                    self._unseat(seat, year)

    def _off_work(self, p: Person) -> None:
        """Out of the staff count, the crew and any capped title, keeping the
        job and department as the record of what they did."""
        if p.department:
            self.staff[p.department].discard(p.index)
        self.apprentice.pop(p.index, None)
        if p.crew:
            self.crews[p.crew].discard(p.index)
            p.crew = ""
        if p.job in self.holders and p.index in self.holders[p.job]:
            self.holders[p.job].remove(p.index)

    # --- careers ------------------------------------------------------------

    def _deficit(self) -> dict[str, float]:
        working = sum(len(s) for s in self.staff.values()) + 1
        total = sum(DEPARTMENT_WEIGHTS.values())
        return {d: working * w / total - len(self.staff[d])
                for d, w in DEPARTMENT_WEIGHTS.items()}

    def _short(self, rng: Random) -> str:
        """A department drawn by how short it is against its weight, or by
        weight alone when none is short."""
        deficit = self._deficit()
        short = {d: x for d, x in deficit.items() if x > 0}
        pool = short or DEPARTMENT_WEIGHTS
        return rng.choices(list(pool), weights=list(pool.values()))[0]

    def _hire(self, rng: Random, p: Person, year: int, dept: str) -> None:
        jobs, weights = TITLE_DRAW[dept]
        p.department, p.job = dept, rng.choices(jobs, cum_weights=weights)[0]
        p.shift = rng.choice(SHIFTS)
        self.staff[dept].add(p.index)
        self._join_crew(p, year)

    def _join_crew(self, p: Person, year: int) -> None:
        names = self.crew_names.setdefault((p.department, p.shift), [])
        name = next((n for n in names if len(self.crews[n]) < g.CREW_SIZE), None)
        if name is None:
            name = f"{p.department} {p.shift.split()[0]} Crew {len(names) + 1}"
            names.append(name)
            self.crews[name] = set()
            self.cohorts[name] = Cohort(name, "crew", year, DEPARTMENTS[p.department][0])
        self.crews[name].add(p.index)
        p.crew = name
        self.crew_since[p.index] = year

    def _retire(self, p: Person, year: int) -> None:
        self._off_work(p)
        p.retired = year

    def _year_careers(self, year: int) -> None:
        rng = self.rng["careers"]
        for p in self._aged(year, RETIREMENT):
            if self._working(p):
                self._retire(p, year)
        for p in self._aged(year, APPRENTICE):
            trades = [q.department for q in self._parents(p) if q.department]
            self.apprentice[p.index] = (rng.choice(trades)
                                        if trades and rng.random() < g.INHERITS_TRADE
                                        else self._short(rng))
        for p in self._aged(year, g.WORKING_AGE):
            dept = self.apprentice.pop(p.index, "")
            if not dept or self._deficit()[dept] <= 0:
                dept = self._short(rng)
            self._hire(rng, p, year, dept)
        self._transfers(rng, year)
        self._appoint(rng, year)

    def _aged(self, year: int, age: int) -> list[Person]:
        return [p for p in self.born_in.get(year - age, ()) if p.index in self.alive]

    def _parents(self, p: Person) -> list[Person]:
        return [self.people[i] for i in (p.father, p.mother) if i is not None]

    def _transfers(self, rng: Random, year: int) -> None:
        """Each surplus worker in an overstaffed department moves, with the
        yearly `TRANSFER` chance, to the department shortest of staff."""
        deficit = self._deficit()
        for dept in sorted(deficit, key=lambda d: (deficit[d], d)):
            surplus = int(-deficit[dept])
            if surplus < 1:
                continue
            movable = sorted(i for i in self.staff[dept]
                             if self.people[i].job not in self.holders)
            n = sum(rng.random() < TRANSFER for _ in range(surplus))
            for i in rng.sample(movable, min(n, len(movable))):
                now = self._deficit()
                to = max(sorted(now), key=lambda d: now[d])
                if now[to] < 1:
                    break
                p = self.people[i]
                self._off_work(p)
                self._event(year, TRANSFERRED, dept, f"to {to}", [(p, "transferred")])
                self._hire(rng, p, year, to)

    def _appoint(self, rng: Random, year: int) -> None:
        """Capped titles by succession, as version 2's `_appoint`, but in the
        year: a vacancy is filled from the department's working staff of
        appointable age, and a holder serves until death or retirement."""
        for title, cap in g.TITLE_CAPS.items():
            held = self.holders[title]
            dept = TITLE_DEPARTMENT[title]
            while len(held) < cap:
                pool = sorted(i for i in self.staff[dept]
                              if self.people[i].job not in self.holders
                              and g.APPOINTED[0] <= year - self.people[i].born
                              <= g.APPOINTED[1])
                if not pool:
                    break
                holder = rng.choice(pool)
                self.people[holder].job = title
                held.append(holder)
                # The eldest left in the pool was next in line, and knows it.
                others = [i for i in pool if i != holder]
                if self.incidents and year and others:
                    passed = min(others, key=lambda i: (self.people[i].born, i))
                    self.ledger.appointed.append((year, title, dept, holder, passed))

    # --- committees ---------------------------------------------------------

    def _year_committees(self, year: int) -> None:
        """Seats with terms, as version 1's `_committees`, filled in the year
        from the living: nobody sits on one committee twice."""
        rng = self.rng["committees"]
        if not self.seats:
            for name in g.COMMITTEES:
                formed = rng.randint(5, 40)
                self.cohorts[name] = Cohort(name, "committee", formed, None)
                self.seats[name] = [_Seat(ends=formed)
                                    for _ in range(rng.randint(*g.COMMITTEE_SEATS))]
        living = list(self.alive.values())
        for name, seats in self.seats.items():
            if self.cohorts[name].formed > year:
                continue
            for seat in seats:
                if seat.holder is not None and seat.ends <= year:
                    self._unseat(seat, year)
                if seat.holder is None and seat.ends <= year:
                    self._seat(rng, name, seat, living, year)

    def _seat(self, rng: Random, name: str, seat: _Seat, living: list[Person],
              year: int) -> None:
        for _ in range(20 if living else 0):
            p = rng.choice(living)
            if year - p.born >= 25 and all(s[0] != name for s in p.seats):
                seat.holder, seat.ends, seat.slot = p, year + rng.randint(*g.TERM), len(p.seats)
                p.seats.append((name, year, None))
                return

    def _unseat(self, seat: _Seat, year: int) -> None:
        p = seat.holder
        if p is None:
            return
        name, joined, _ = p.seats[seat.slot]
        p.seats[seat.slot] = (name, joined, year)
        seat.holder = None
        seat.ends = year

    # --- pairing ------------------------------------------------------------

    def _closeness(self, a: Person, b: Person) -> float:
        weight = 1.0
        if a.crew and a.crew == b.crew:
            weight += SAME_CREW
        if a.born == b.born:
            weight += SAME_CLASS
        if {s[0] for s in a.seats if s[2] is None} & {s[0] for s in b.seats if s[2] is None}:
            weight += SAME_COMMITTEE
        if a.home and b.home and a.home[0] // BAND == b.home[0] // BAND:
            weight += SAME_BAND
        return weight / (1 + abs(a.born - b.born) / 4)

    def _year_pairing(self, year: int) -> None:
        """Singles of `PAIRING_AGE`, the widowed included, meet at
        `PAIR_RATE`, choose among a sample weighted by proximity, and refuse
        kin. Every couple takes a new flat, with any children at home."""
        rng = self.rng["pairing"]
        men: list[Person] = []
        women: list[Person] = []
        for age in range(PAIRING_AGE[0], PAIRING_AGE[1] + 1):
            for p in self._aged(year, age):
                if self._spouse(p) is None:
                    (men if p.male else women).append(p)
        rng.shuffle(women)
        taken: set[int] = set()
        for woman in women:
            if not men or rng.random() >= PAIR_RATE:
                continue
            pool = [m for m in rng.sample(men, min(SAMPLE, len(men)))
                    if m.index not in taken and abs(m.born - woman.born) <= g.REMARRY_BAND]
            weights = [self._closeness(woman, m) for m in pool]
            while pool:
                man = rng.choices(pool, weights=weights)[0]
                at = pool.index(man)
                del pool[at], weights[at]
                if self.kin.relationship(man, woman) < KINSHIP_LIMIT:
                    taken.add(man.index)
                    self._marry(man, woman, year)
                    break

    def _marry(self, man: Person, woman: Person, year: int) -> None:
        for a, b in ((man, woman), (woman, man)):
            a.spouses.append(b.index)
            a.wed.append(year)
        household = [man, woman, *self._minors_with(man, year),
                     *self._minors_with(woman, year)]
        home = self.flats.take()
        for i in dict.fromkeys(p.index for p in household):
            self._move(self.people[i], home, year)

    # --- births -------------------------------------------------------------

    def _year_births(self, year: int) -> None:
        """The Birth Lottery Board's tickets, drawn by lot."""
        rng = self.rng["births"]
        living = len(self.alive)
        tickets = self.deaths_last + GAP_SHARE * (self.target - living)
        cap = min(TICKET_CAP * self.target, TICKET_SHARE * living,
                  TICKET_RATE * self.target)
        n = max(0, min(round(tickets), int(cap)))
        eligible = []
        for age in range(TICKET_AGE[0], TICKET_AGE[1] + 1):
            for p in self._aged(year, age):
                husband = None if p.male else self._spouse(p)
                if (husband is not None and len(p.children) < g.MAX_CHILDREN
                        and g.FATHER_FERTILE[0] <= year - husband.born
                        <= g.FATHER_FERTILE[1]):
                    eligible.append((p, husband))
        for mother, father in rng.sample(eligible, min(n, len(eligible))):
            if rng.random() >= BIRTH_SUCCESS:
                continue
            child = self._person(rng, rng.random() < 0.5, father.surname,
                                 father.generation + 1, year, (father, mother))
            child.longevity = _clip(0.5 + (father.longevity + mother.longevity - 1) / 4
                                    + rng.gauss(0, LONGEVITY_SD))
            child.father, child.mother = father.index, mother.index
            father.children.append(child.index)
            mother.children.append(child.index)
            if mother.home is not None:
                self._move(child, mother.home, year)
                child.birth_level = mother.home[0]

    # --- moves --------------------------------------------------------------

    def _year_moves(self, year: int, deaths: list[tuple[Person, str, str]]) -> None:
        """Coming of age, widowhood, and the orphaned."""
        rng = self.rng["moves"]
        for p in self._aged(year, COMING_OF_AGE):
            parents = {q.index for q in self._parents(p)}
            here = self.flats.occupants.get(p.home, set()) if p.home else set()
            if self._spouse(p) is None and parents & here:
                self._move(p, self.flats.take(), year)
        for dead, _, _ in deaths:
            for i in dead.spouses:
                survivor = self.people[i]
                if (survivor.index in self.alive and survivor.home == dead.home
                        and not self._minors_with(survivor, year)
                        and rng.random() < WIDOW_MOVES):
                    self._move(survivor, self.flats.take(), year)
            for i in dead.children:
                self._rehouse(self.people[i], year)

    def _rehouse(self, child: Person, year: int) -> None:
        """A child left with no adult at home goes to an adult relative."""
        if child.index not in self.alive or year - child.born >= COMING_OF_AGE:
            return
        here = self.flats.occupants.get(child.home, set()) if child.home else set()
        if any(year - self.people[i].born >= COMING_OF_AGE for i in here):
            return
        kin = [self.people[i] for parent in self._parents(child)
               for i in (parent.children + [j for j in (parent.father, parent.mother)
                                            if j is not None])]
        adult = next((k for k in kin if k.index in self.alive
                      and year - k.born >= COMING_OF_AGE and k.home), None)
        if adult is not None and adult.home is not None:
            self._move(child, adult.home, year)

    # --- incidents ----------------------------------------------------------

    def _year_incidents(self, year: int, deaths: list[tuple[Person, str, str]]) -> None:
        """Writes reports and changes nothing else; see "Streams"."""
        rng = self.rng["incidents"]
        for dept, rate in INJURY_RATE.items():
            hurt = rate * (1 - FATAL_SHARE.get(dept, 0.0))
            for i in sorted(self.staff[dept]):
                if rng.random() < hurt:
                    p = self.people[i]
                    self._event(year, INJURY, dept, rng.choice(CAUSES[dept]),
                                [(p, "injured"), *self._crewmates(rng, p.crew, p, 1)])
        for p, cause, crew in deaths:
            if cause == AT_WORK:
                self._event(year, ACCIDENT, p.department, rng.choice(CAUSES[p.department]),
                            [(p, "killed"), *self._crewmates(rng, crew, p, WITNESSES)])
            elif cause == CLEANED:
                officers = [(self.people[i], t.lower()) for t in ("Sheriff", "Judge")
                            for i in self.holders[t]]
                named = {p.index} | {q.index for q, _ in officers}
                self.ledger.sent(self._event(
                    year, SENDING, g.level(1), rng.choice(CAUSES[SENDING]),
                    [(p, "cleaned"), *officers, *self.ledger.blamed(p, year, named)]))
        for _ in range(_poisson(rng, STORY_RATE)):
            kind = rng.choices(list(STORY), weights=list(STORY.values()))[0]
            self._story(rng, year, kind)

    def _crewmates(self, rng: Random, crew: str, p: Person, k: int,
                   ) -> list[tuple[Person, str]]:
        mates = sorted(self.crews.get(crew, set()) - {p.index})
        return [(self.people[i], "witness") for i in rng.sample(mates, min(k, len(mates)))]

    def _story(self, rng: Random, year: int, kind: str) -> None:
        """One notable incident, with the people it touched drawn from the
        graph: a crew or a corridor."""
        cause = rng.choice(CAUSES[kind])
        if kind == "Rockfall":
            dept = "Mining"
            crews = sorted(n for n in self.crews
                           if self.crews[n] and n.startswith(dept))
            if crews:
                crew = rng.choice(crews)
                self._event(year, kind, dept, cause,
                            [(self.people[i], "crew") for i in sorted(self.crews[crew])])
            return
        living = sorted(i for i in self.alive if year - self.people[i].born >= COMING_OF_AGE)
        if not living:
            return
        p = self.people[rng.choice(living)]
        if kind == "Fire" and p.home is not None:
            floor = p.home[0]
            corridor = sorted(i for h, here in self.flats.occupants.items()
                              if h[0] == floor for i in here if i in self.alive)
            named = rng.sample(corridor, min(CORRIDOR, len(corridor)))
            self._event(year, kind, g.level(floor), cause,
                        [(self.people[i], "resident") for i in sorted(named)])

    # --- the present --------------------------------------------------------

    def _world(self) -> World:
        living = len(self.alive)
        if abs(living - self.target) > self.target * SHORTFALL:
            why = (f"too few to keep the Lottery going; ask for at least {MIN_PEOPLE}"
                   if self.target < MIN_PEOPLE * 2 else
                   "the Lottery could not hold it there")
            raise SystemExit(
                f"version 3 has {living} living of the {self.target} asked for - "
                f"{why}, or use --demography 1")
        world = World(self.people, demography=3)
        world.dwellings = self.flats.every()
        world.events = self.events
        world.census = self.census
        world.crew_joined = self.crew_since
        self.ledger.settle(NOW)
        world.ledger = self.ledger
        if self.plant:
            self.upkeep.settle()
            world.upkeep = self.upkeep
        crews = {n: c for n, c in self.cohorts.items()
                 if c.kind != "crew" or self.crews.get(n)}
        world.cohorts.update(crews)
        world.cohorts.update(g._school(self.rng["school"], world))
        return world


def _poisson(rng: Random, mean: float) -> int:
    """A Poisson draw by inversion, for the storyteller's count."""
    k, term = 0, math.exp(-mean)
    total, u = term, rng.random()
    while u > total:
        k += 1
        term *= mean / k
        total += term
    return k


def simulate(seed: int, target: int, incidents: bool = True, plant: bool = True) -> World:
    """Version 3: found the silo and run it to the present."""
    return History(seed, target, incidents, plant).run()


# --- writing ------------------------------------------------------------------
#
# What `generate.write` adds under version 3. Every edge here ends on an
# article - a notable event, a year, or a place that is already one - because
# an edge to a title with no article is dropped from the card without a word.
#
# Only the `NOTABLE` kinds, and the causes of live grudges and debts, become
# articles. The title already says the kind and the year ("Rockfall in Year
# 132"), so the event's only edge out is `event_at`; a hub edge to the kind or
# the year would be the title again.

Article = tuple[str, str, str]
Edge = tuple[str, str, str, str]


def years(world: World) -> set[int]:
    """The years version 3's edges point at, beyond births, deaths and moves."""
    return {p.retired for p in world.people if p.retired is not None}


def articled(world: World, e: Event) -> bool:
    """Whether an event is an article: a `NOTABLE` kind, or the cause of a
    grudge or a debt the card carries."""
    return e.kind in NOTABLE or (world.ledger is not None and e.index in world.ledger.causes)


def _notable(world: World, p: Person) -> list[tuple[Event, str]]:
    return [(world.events[i], role) for i, role in p.events
            if articled(world, world.events[i])]


def lead(world: World, p: Person) -> list[str]:
    """The sentences `generate._lead` adds, so the prose names every relation
    `person_edges` yields."""
    who = "He" if p.male else "She"
    out = [f"{who} retired in year {p.retired}."] if p.retired is not None else []
    out += [f"{who} is named in the report of the {e.title} as {role}."
            for e, role in _notable(world, p)]
    return out + motives.lead(world, p)


def person_edges(world: World, p: Person) -> list[tuple[str, str]]:
    out = [("retired_in_year", g.year(p.retired))] if p.retired is not None else []
    out += [("took_part_in", e.title) for e, _ in _notable(world, p)]
    return out + motives.person_edges(world, p)


def corpus(world: World) -> tuple[list[Article], list[Edge], list[Article]]:
    """Articles, edges and entity types for the notable events."""
    source = schema.SOURCE
    articles: list[Article] = []
    edges: list[Edge] = []
    types: list[Article] = []
    for e in world.events:
        if not articled(world, e):
            continue
        named = ", ".join(f"{world.people[i].name} ({role})" for i, role in e.roles)
        articles.append((source, e.title, f"The {e.title} happened at {e.place}: "
                                          f"{e.cause}. Named in the report: {named}."))
        types.append((source, "event", e.title))
        edges.append((source, e.title, "event_at", e.place))
    more, kinds = motives.corpus(world)
    plant, links, typed = upkeep.corpus(world)
    return articles + more + plant, edges + links, types + kinds + typed


def store(db: sqlite3.Connection, world: World) -> None:
    """The residence history and the event log, in their own tables."""
    source = schema.SOURCE
    db.executemany(
        "INSERT INTO tenancy (source, person, floor, bearing, ring, since, until) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(source, p.name, *home, since, until)
         for p in world.people for home, since, until in p.tenancies])
    db.executemany(
        "INSERT INTO event (source, id, title, year, kind, place, cause) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(source, e.index, e.title, e.year, e.kind, e.place, e.cause)
         for e in world.events])
    db.executemany(
        "INSERT INTO participant (source, event, person, role) VALUES (?, ?, ?, ?)",
        [(source, e.index, world.people[i].name, role)
         for e in world.events for i, role in e.roles])
    motives.store(db, world)
    upkeep.store(db, world)
