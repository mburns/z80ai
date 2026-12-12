"""The plant: SimSilo's assets, parts and shops, kept a year at a time.

Version 3 only, and lived inside `history.History`. Issue #138, phase 3.

The units are `economy.UNITS`: Generators One to Three, the sump and lift
pumps, the chillers, air handlers, treatment trains and digesters, the five
shops and a dozen singletons, each kept by a department. Every year:

1. **Hours.** A department is staffed at ``s = min(1, staff x hours a
   worker-year / demand)``, where the demand is its units' upkeep hours scaled
   from SimSilo's 10,000 to the target. A department that runs at all is
   almost always at 1.
2. **Parts.** Each part's yearly demand ``D`` is its units' bills. A shop
   makes up to the year's use plus a 90-day stock, and no more than 1.25 D x
   (0.5 + 0.5 c_shop) x s. The share of the year's use the store meets is
   ``f = min(1, (stock + made) / D)``; that much is used, and the rest stays.
3. **Condition.** ``effort = s x min f over the bill x (0.5 + 0.5 c_shop)``,
   and ``c += wear x (2 effort - 1)``, clamped to [0, 1]: a unit holds its
   condition on half of everything and loses it below that.
4. **Knocks.** Each shop loses half its condition with a yearly chance of
   `SHOP_KNOCK`: a fire, a cracked bed, a seized grinder.
5. **Failures.** A unit fails with a yearly chance of ``BASE x its share of
   the hours x (1 + 4 (1 - c))``, about one failure a year across the plant
   in good order. The cause is the part on its bill the store was shortest
   of, if any was short, and otherwise a worn part.
6. **Requisitions.** A failure for want of a part is a requisition: the crew
   asks, the living Quartermaster decides. It is refused when the store held
   less than one at the start of the year, and filled late otherwise.

So every "for want of" in a report has a `part_ledger` row that year with
``used < demand``, and every refusal one whose stock was empty.

## Streams

Everything here draws from the `plant` stream, and reads the staff, the crews
and the office holders without changing them. A silo with the plant switched
off has exactly the same people, which `tests/test_silo.py` checks.

## Parameters

After SimSilo (MIT, Copyright (c) 2026 Michael Burns and SimSilo
contributors), taken per year rather than per day: the units, their wear,
hours and parts bills, the shops that mend them and make each part
(`assets.toml`, `parts.toml`); the condition rule and its repair gain
(`assets.rs:516-532`); a 90-day parts stock (`materials.parts_stock_days`);
the working week (`labor.shift_hours` x `labor.days_per_week`); and one
incident a year at full calm (`storyteller.incidents_per_year`). Ours, not
SimSilo's: the 1.25 ceiling on a shop's output, the knock, and how a falling
condition raises the chance of a failure. SimSilo has no discrete failures;
its plant only loses condition. With no knocks its stores never run short,
and neither do ours, so `SHOP_KNOCK` is the one constant that makes a
shortage, and it is not tuned.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING

import generate as g
import schema
import simsilo
from economy import ASSET_DEPARTMENT, OUT_OF_SERVICE, PART_TITLES, PARTS, SHOPS, UNIT_TITLES, UNITS

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterable

    from generate import Person, World
    from history import History

#: A worker's hours a year: SimSilo's 8-hour shift, five days a week.
WORK_YEAR = simsilo.SILO.shift_hours * simsilo.SILO.days_per_week / 7 * 365
#: SimSilo's plant is for 10,000; a department's demand scales with the target.
SIMSILO_PEOPLE = 10_000
#: The stock a shop makes to, as a share of a year's use: 90 days.
STOCK = simsilo.SILO.parts_stock_days / 365
#: The most a shop in good order makes in a year, as a share of the year's use.
CAPACITY = 1.25
#: The least the Machine Shop's tools can be worth. It makes the bolts that
#: mend it, and a shop at condition 0 has tools of 0.5 and so makes only
#: CAPACITY x 0.5 = 0.625 of a year's bolts; its effort then stays under the
#: half it needs to climb, and it sits at 0 for good. A floor of 1.05 / CAPACITY
#: (0.84) lets it make a full year's bolts, with 5% to spare. SimSilo's own
#: 0.2 floor on condition (`materials.hand_work`) is not enough: it gives
#: tools of 0.6.
MACHINE_SHOP_FLOOR = 1.05 / CAPACITY
#: Failures a year across the plant in good order.
BASE = simsilo.SILO.incidents_per_year
#: How much more often a unit at condition 0 fails than one at 1, less one.
FRAILTY = 4.0
#: A shop's yearly chance of a knock, and the condition it loses.
SHOP_KNOCK = 0.02
KNOCK = 0.5
KNOCK_CAUSES: tuple[str, ...] = ("fire", "a cracked bed", "the grinder seized")
#: The most crew named in one report, as `history.WITNESSES`.
WITNESSES = 3

GENERATOR_TRIP, PUMP_FAILURE = "Generator trip", "Pump failure"
CHILLER_FAILURE, AIR_FAILURE = "Chiller failure", "Air handler failure"
TREATMENT_FAILURE, BREAKDOWN, SHOP_ACCIDENT = "Treatment failure", "Breakdown", "Shop accident"
#: Event kinds, in the order `history.EVENT_KINDS` lists them.
KINDS: tuple[str, ...] = (GENERATOR_TRIP, PUMP_FAILURE, CHILLER_FAILURE, AIR_FAILURE,
                          TREATMENT_FAILURE, BREAKDOWN, SHOP_ACCIDENT)
#: SimSilo asset class -> the kind its failure is reported as; anything
#: else is a `BREAKDOWN`.
KIND: dict[str, str] = {
    "generator": GENERATOR_TRIP, "backup_generator": GENERATOR_TRIP,
    "sump_pumps": PUMP_FAILURE, "water_lift": PUMP_FAILURE, "chillers": CHILLER_FAILURE,
    "ventilation": AIR_FAILURE, "water_treatment": TREATMENT_FAILURE,
    "sewage_digesters": TREATMENT_FAILURE,
}
QUARTERMASTER = "Quartermaster"
REFUSED, FILLED_LATE = "refused", "filled late"

KEPT_BY, MAINTAINS, MADE_IN, CONCERNED, SHORT_OF = (
    "kept_by", "maintains", "made_in", "concerned", "short_of")
RELATIONS: tuple[str, ...] = (KEPT_BY, MAINTAINS, MADE_IN, CONCERNED, SHORT_OF)

_PART = {p.name: p for p in PARTS}
_SHOP_UNIT = {UNITS[i].asset.name: i for i in range(len(UNITS)) if UNITS[i].asset.name in SHOPS}


@dataclass(frozen=True)
class Failure:
    """A report the plant wrote: a failure, or a knock to a shop (no part)."""

    event: int
    unit: int
    part: str | None
    short: bool


@dataclass(frozen=True)
class Requisition:
    year: int
    unit: int
    part: str
    qty: int
    requested_by: int | None
    decided_by: int | None
    outcome: str
    event: int


class Upkeep:
    """The plant, for one `History`."""

    def __init__(self, h: History) -> None:
        self.h = h
        self.rng = h.rng["plant"]
        self.condition = [1.0] * len(UNITS)
        #: A year's use with every unit in service.
        self.demand = self._demand(range(len(UNITS)))
        #: The founding store: about a year of use, as SimSilo's founding
        #: parts are (`stores.toml`).
        self.stock = dict(self.demand)
        self.hours: dict[str, float] = {}
        for u in UNITS:
            self.hours[u.department] = self.hours.get(u.department, 0.0) + u.asset.hours * u.share
        total = sum(self.hours.values())
        self.weight = [u.asset.hours * u.share / total for u in UNITS]
        #: A unit's place among its department's units, for the crew rule.
        self.rank = [sum(v.department == u.department for v in UNITS[:i])
                     for i, u in enumerate(UNITS)]
        self.part_rows: list[tuple[int, str, float, float, float, float]] = []
        self.asset_rows: list[tuple[int, int, float]] = []
        self.failures: list[Failure] = []
        self.requisitions: list[Requisition] = []
        #: Filled by `settle`: unit -> the crew that keeps it now.
        self.crew_now: dict[int, str] = {}

    # --- one year ---------------------------------------------------------------

    def year(self, year: int) -> None:
        running = [i for i, u in enumerate(UNITS) if OUT_OF_SERVICE.get(u.title, g.NOW) > year]
        demand = self._demand(running)
        staffed = {d: self._staffed(d) for d in self.hours}
        tools = {s: 0.5 + 0.5 * self.condition[_SHOP_UNIT[s]] for s in SHOPS}
        tools["machine_shop"] = max(tools["machine_shop"], MACHINE_SHOP_FLOOR)
        opening = dict(self.stock)
        supply: dict[str, float] = {}
        for p in PARTS:
            need, held = demand[p.name], self.stock[p.name]
            ceiling = CAPACITY * need * tools[p.shop] * staffed[ASSET_DEPARTMENT[p.shop]]
            made = max(0.0, min(need * (1 + STOCK) - held, ceiling))
            used = min(need, held + made)
            supply[p.name] = used / need if need else 1.0
            self.stock[p.name] = held + made - used
            self.part_rows.append((year, p.name, need, made, used, self.stock[p.name]))
        for i in running:
            u = UNITS[i]
            got = min(supply[name] for name, _ in u.asset.parts_bill)
            effort = staffed[u.department] * got * tools[u.asset.repaired_by]
            self.condition[i] = _clip(self.condition[i]
                                      + u.asset.wear * (u.asset.repair_gain * effort - 1))
        for shop in SHOPS:
            if self.rng.random() < SHOP_KNOCK:
                self._knock(year, _SHOP_UNIT[shop])
        for i in running:
            c = self.condition[i]
            if self.rng.random() < BASE * self.weight[i] * (1 + FRAILTY * (1 - c)):
                self._fail(year, i, supply, opening)
        self.asset_rows += [(year, i, self.condition[i]) for i in running]

    @staticmethod
    def _demand(units: Iterable[int]) -> dict[str, float]:
        """A year's use of each part by these units."""
        out = dict.fromkeys(_PART, 0.0)
        for i in units:
            for name, n in UNITS[i].asset.parts_bill:
                out[name] += n * UNITS[i].share
        return out

    def _staffed(self, dept: str) -> float:
        need = self.hours[dept] * self.h.target / SIMSILO_PEOPLE
        return min(1.0, len(self.h.staff[dept]) * WORK_YEAR / need) if need else 1.0

    def quartermaster(self) -> Person | None:
        held = self.h.holders.get(QUARTERMASTER, [])
        return self.h.people[held[0]] if held else None

    def _crew(self, i: int, but: Person | None) -> tuple[str, list[int]]:
        """The crew that keeps unit ``i`` this year, and its members bar
        ``but``: the one at the unit's place among its department's units,
        modulo the department's crews, sorted by name."""
        h, dept = self.h, UNITS[i].department
        names = sorted(n for (d, _), ns in h.crew_names.items() if d == dept
                       for n in ns if h.crews.get(n))
        if not names:
            return "", []
        name = names[self.rank[i] % len(names)]
        return name, sorted(h.crews[name] - ({but.index} if but else set()))

    def _named(self, i: int, but: Person | None) -> list[Person]:
        _, crew = self._crew(i, but)
        return [self.h.people[j] for j in self.rng.sample(crew, min(WITNESSES, len(crew)))]

    def _knock(self, year: int, i: int) -> None:
        u = UNITS[i]
        self.condition[i] = max(0.0, self.condition[i] - KNOCK)
        named = self._named(i, None)
        e = self.h._event(year, SHOP_ACCIDENT, g.level(u.level),
                          f"{u.title}, {self.rng.choice(KNOCK_CAUSES)}",
                          [(p, "crew") for p in named])
        self.failures.append(Failure(e, i, None, False))

    def _fail(self, year: int, i: int, supply: dict[str, float],
              opening: dict[str, float]) -> None:
        u = UNITS[i]
        bill = u.asset.parts_bill
        short = min(((supply[name], k) for k, (name, _) in enumerate(bill)
                     if supply[name] < 1.0), default=None)
        qm = self.quartermaster()
        named = self._named(i, qm)
        roles = [(p, "crew") for p in named]
        if short is None:
            part = self.rng.choices([name for name, _ in bill],
                                    weights=[n * _PART[name].hours for name, n in bill])[0]
            cause = f"{u.title}, worn {PART_TITLES[part].lower()}"
        else:
            part = bill[short[1]][0]
            cause = f"{u.title}, for want of {PART_TITLES[part].lower()}"
            refused = opening[part] < 1.0
            if refused and qm is not None:
                roles.append((qm, "refused"))
        e = self.h._event(year, KIND.get(u.asset.name, BREAKDOWN), g.level(u.level), cause, roles)
        self.failures.append(Failure(e, i, part, short is not None))
        if short is not None:
            qty = max(1, math.ceil(bill[short[1]][1] * u.share * (1 - short[0])))
            self.requisitions.append(Requisition(
                year, i, part, qty, named[0].index if named else None,
                qm.index if qm else None, REFUSED if refused else FILLED_LATE, e))

    # --- the present ------------------------------------------------------------

    def settle(self) -> None:
        """Which crew keeps each unit now; nobody keeps one taken down."""
        for i in range(len(UNITS)):
            name, _ = self._crew(i, None)
            if name and UNITS[i].title not in OUT_OF_SERVICE:
                self.crew_now[i] = name


def _clip(x: float) -> float:
    return min(1.0, max(0.0, x))


# --- writing ----------------------------------------------------------------------
#
# Every edge ends on an article: a level, a department, a present crew, a
# unit, a part, or a notable event.

Article = tuple[str, str, str]
Edge = tuple[str, str, str, str]


def _class(asset: str) -> str:
    """A class's units, for a part's lead: "the sump pumps", "the Pump Shop"."""
    titles = UNIT_TITLES[asset]
    return f"the {titles[0]}" if len(titles) == 1 else f"the {titles[0].rsplit(' ', 1)[0].lower()}s"


def corpus(world: World) -> tuple[list[Article], list[Edge], list[Article]]:
    """The units, the parts, and the edges from each plant report to its
    unit and to the part it was short of."""
    plant = world.upkeep
    if plant is None:
        return [], [], []
    source = schema.SOURCE
    articles: list[Article] = []
    edges: list[Edge] = []
    types: list[Article] = []
    reports: dict[int, list[Failure]] = {}
    for f in plant.failures:
        reports.setdefault(f.unit, []).append(f)
    for i, u in enumerate(UNITS):
        crew = plant.crew_now.get(i, "")
        lead = f"{u.title} is on {g.level(u.level)} and is kept by {u.department}."
        if u.title in OUT_OF_SERVICE:
            lead += f" It was taken down in year {OUT_OF_SERVICE[u.title]}."
        if crew:
            lead += f" {crew} maintains it."
            edges.append((source, crew, MAINTAINS, u.title))
        mine = reports.get(i, [])
        if mine:
            last = world.events[mine[-1].event].year
            lead += f" It is in {len(mine)} reports, the last in year {last}."
        articles.append((source, u.title, lead))
        types.append((source, "asset", u.title))
        edges += [(source, u.title, "located_in", g.level(u.level)),
                  (source, u.title, KEPT_BY, u.department)]
    for p in PARTS:
        title, dept = PART_TITLES[p.name], ASSET_DEPARTMENT[p.shop]
        users = sorted(((n * u.share, u.asset.name) for u in UNITS
                        for name, n in u.asset.parts_bill if name == p.name), reverse=True)
        uses = ", ".join(f"{_class(a)} {n:.3g}{' each' * (len(UNIT_TITLES[a]) > 1)}"
                         for n, a in dict.fromkeys(users))
        articles.append((source, title, f"{title} are made in {dept}, at the "
                                        f"{UNIT_TITLES[p.shop][0]}. A year's use: {uses}."))
        types.append((source, "part", title))
        edges.append((source, title, MADE_IN, dept))
    for f in plant.failures:
        e = world.events[f.event].title
        edges.append((source, e, CONCERNED, UNITS[f.unit].title))
        if f.short and f.part is not None:
            edges.append((source, e, SHORT_OF, PART_TITLES[f.part]))
    return articles, edges, types


def store(db: sqlite3.Connection, world: World) -> None:
    """The units, the parts, both ledgers and the requisitions."""
    plant = world.upkeep
    if plant is None:
        return
    source = schema.SOURCE
    name = [p.name for p in world.people]
    db.executemany(
        "INSERT INTO asset (source, title, class, department, level, repaired_by) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [(source, u.title, u.asset.name, u.department, u.level,
          UNIT_TITLES[u.asset.repaired_by][0]) for u in UNITS])
    db.executemany(
        "INSERT INTO part (source, title, name, shop, department, difficulty) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [(source, PART_TITLES[p.name], p.name, UNIT_TITLES[p.shop][0],
          ASSET_DEPARTMENT[p.shop], p.difficulty) for p in PARTS])
    db.executemany(
        "INSERT INTO asset_ledger (source, year, asset, condition) VALUES (?, ?, ?, ?)",
        [(source, y, UNITS[i].title, round(c, 4)) for y, i, c in plant.asset_rows])
    db.executemany(
        "INSERT INTO part_ledger (source, year, part, demand, made, used, stock) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(source, y, PART_TITLES[p], *(round(x, 3) for x in row))
         for y, p, *row in plant.part_rows])
    db.executemany(
        "INSERT INTO requisition (source, year, asset, part, qty, requested_by, "
        "decided_by, outcome, event) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(source, r.year, UNITS[r.unit].title, PART_TITLES[r.part], r.qty,
          None if r.requested_by is None else name[r.requested_by],
          None if r.decided_by is None else name[r.decided_by], r.outcome, r.event)
         for r in plant.requisitions])
