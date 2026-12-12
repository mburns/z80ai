"""What people keep: traits, possessions, grudges, debts and secrets.

Version 3 only, and lived inside `history.History`. Issue #127.

A Christie plot runs on what people keep. Version 3's event log said what
happened to whom, and a murder case could find no motive in it: a victim's
events were decades old and shared with nobody still alive. This module adds
the things that last, formed only between people who actually meet - a crew,
the flats either side and across the corridor, a committee, a household:

- **Traits.** Thrift, temper, piety and curiosity, each a number in [0, 1]
  written out as a level of 0 to 3. A founder draws each from N(0.5, 0.15);
  a child gets the mean of its parents plus N(0, 0.08), clipped to [0.05,
  0.95], which is SimSilo's `Genome::inherit`. They decide who does what:
  temper makes a dispute likelier, thrift makes a loan less likely and its
  repayment more, the two together make a thief, and piety and curiosity
  decide whether a forbidden thing an heir is left gets handed in.
- **Possessions.** A short canon of things worth keeping (`ITEMS`), dealt to
  founders. An item passes at its holder's death to the living spouse, then
  the eldest living child, and otherwise goes to the store, which issues it
  again the next year. A forbidden thing nobody inherits is found by
  somebody the dead knew, and the heir or the finder may hand it in to be
  destroyed. A theft nobody is caught for passes the thing to the thief.
  Every holding is a row with the year it began and ended.
- **Grudges.** Held by one person against another, with a year, a weight and
  the event that caused it. They fade by half every `HALF_LIFE` years.
- **Debts.** A ration loan between people who meet. Outstanding until it is
  repaid or one of them dies.
- **Secrets.** A fact in the graph and a record that says otherwise:
  `plant.py`'s shape, but lived rather than planted. A thief holding what
  the theft report says was taken; an heir holding a forbidden book the
  Judicial register says was handed in; an heir drawing rations on a dead
  parent's card. They are data for now (the `secret` table); no case reads
  them yet.

## Streams

Traits are drawn from the `traits` stream as each person is made, and
everything else from the `motives` stream, once a year after the incidents.
Nothing here changes who is born, dies, marries, works or moves, so a silo
with incidents switched off still has exactly the same people.

## Parameters

After SimSilo (MIT, Copyright (c) 2026 Michael Burns and SimSilo
contributors), adapted to a yearly tick:

- Traits: `people.rs` `Genome::draw` and `Genome::inherit`.
- Crime: 0.005 a week at full discontent, times discontent squared, only for
  adults whose mood is below 0.3; caught half the time (`silo.toml`
  `crime_per_adult_week`, `catch_rate`). We have no mood, so discontent is
  the mean of temper and the want of thrift, raised by `GRUDGE_DISCONTENT`
  times the grudges the person holds, as SimSilo's grudges raise
  discontent. The third caught offence is not a cleaning here: a cleaning is
  drawn by the death stream, and an incident that killed people would move
  the Lottery.
- Grudges: a weight of 1.0 for kin cleaned and 0.3 for the cells
  (`design.md`). SimSilo's thief blames the Sheriff for the cells; ours
  blames whoever reported the theft. SimSilo fades grudges at 2% a week,
  which is two thirds a year: a motive would be gone before a case could
  find it. Ours halve every `HALF_LIFE` years. The other weights - robbed
  0.6, a quarrel 0.5, passed over 0.4 - are ours.
- Heirlooms pass to kin when the keeper dies (`recreation.toml`). They do not
  wear out here.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from random import Random
from typing import TYPE_CHECKING

import generate as g
import schema

if TYPE_CHECKING:  # pragma: no cover - typing only
    from generate import Person, World
    from history import History

# --- traits ---------------------------------------------------------------------

TRAITS: tuple[str, ...] = ("thrift", "temper", "piety", "curiosity")
THRIFT, TEMPER, PIETY, CURIOSITY = range(len(TRAITS))
TRAIT_SD, TRAIT_NOISE, TRAIT_RANGE = 0.15, 0.08, (0.05, 0.95)
#: Written out as 0 to `LEVELS` - 1, two bits apiece.
LEVELS = 4


def _clamp(x: float) -> float:
    return min(TRAIT_RANGE[1], max(TRAIT_RANGE[0], x))


def founder_traits(rng: Random) -> tuple[float, ...]:
    return tuple(_clamp(rng.gauss(0.5, TRAIT_SD)) for _ in TRAITS)


def inherited_traits(rng: Random, father: Person, mother: Person) -> tuple[float, ...]:
    return tuple(_clamp((a + b) / 2 + rng.gauss(0, TRAIT_NOISE))
                 for a, b in zip(father.traits, mother.traits, strict=True))


def level(x: float) -> int:
    return min(LEVELS - 1, int(x * LEVELS))


# --- possessions ----------------------------------------------------------------

#: Kind -> (what it is, how many per 10,000 living), dealt to founders.
ITEMS: dict[str, tuple[str, int]] = {
    "Watch": ("a watch from before, still wound", 100),
    "Book": ("a book from before, which the Pact forbids", 60),
    "Ration card": ("a ration card in a name other than its holder's", 80),
    "Store key": ("a key to one of the stores", 14),
    "Relic": ("a relic from before, which the Pact forbids", 40),
}
#: Handed in to Judicial when the holder dies, unless the heir keeps it.
FORBIDDEN = frozenset({"Book", "Relic"})
#: The chance an heir keeps a forbidden thing, times (curiosity + 1 - piety),
#: which is 1 at the mean. A ration card is kept and drawn on at 1 - piety.
KEEP = 0.8

# --- incidents between people ------------------------------------------------------

THEFT, DISPUTE, LOAN, APPOINTMENT = "Theft", "Dispute", "Ration loan", "Appointment"
KINDS: tuple[str, ...] = (THEFT, DISPUTE, LOAN, APPOINTMENT)
#: SimSilo's crime rate: per adult-week at full discontent, for moods below
#: `UNREST`, so discontent above 1 - `UNREST`.
CRIME_WEEK, UNREST, CATCH = 0.005, 0.3, 0.5
#: How much the grudges a person holds add to discontent, at full strength.
GRUDGE_DISCONTENT = 0.15
#: A theft goes for somebody holding an item this many times as often, and
#: takes the item rather than rations this share of the time.
ITEM_PULL, ITEM_SHARE = 3.0, 0.5
LOOT: tuple[str, ...] = ("rations", "chits", "tools", "a ring")
#: Yearly chance of a dispute at the mean temper, scaled by (temper / 0.5)^2.
DISPUTE_RATE = 0.015
DISPUTE_CAUSES: tuple[str, ...] = ("water rations", "a flat", "noise through the wall",
                                   "a marriage", "a borrowed tool")
#: Yearly chance of borrowing at the mean thrift, scaled by ((1 - thrift) /
#: 0.5)^2; repaid each year at `REPAY` + `REPAY_THRIFT` x thrift.
LOAN_RATE, REPAY, REPAY_THRIFT = 0.02, 0.15, 0.5
LOANS: tuple[str, ...] = ("a week's rations", "a month's rations", "chits")

# --- grudges ----------------------------------------------------------------------

CLEANED_KIN, CELLS = 1.0, 0.3            # SimSilo's
ROBBED, QUARREL, PASSED_OVER = 0.6, 0.5, 0.4
HALF_LIFE = 10.0
#: A grudge is live while its pair's summed strength is at least this. A
#: grudge of 1.0 stays live for 20 years, a quarrel for 10, the cells for 2.
LIVE = 0.25
#: Edges go to a target who is alive or died this recently: the victims a
#: case can choose are this year's dead.
RECENT = 5

GRUDGE, OWES, OWNS = "bears_grudge_against", "owes", "owns"
RELATIONS: tuple[str, ...] = (GRUDGE, OWES, OWNS)


@dataclass
class Holding:
    person: int
    since: int
    until: int | None
    how: str


@dataclass
class Item:
    index: int
    kind: str
    title: str
    owner: int | None = None
    hands: list[Holding] = field(default_factory=list)


@dataclass(frozen=True)
class Grudge:
    holder: int
    target: int
    year: int
    cause: int             # an index into `World.events`
    weight: float

    def strength(self, at: int) -> float:
        return self.weight * math.pow(0.5, (at - self.year) / HALF_LIFE)


@dataclass
class Debt:
    debtor: int
    creditor: int
    year: int
    cause: int
    settled: int | None = None
    how: str = ""


@dataclass(frozen=True)
class Secret:
    """A fact in the graph and a record that contradicts it."""

    person: int
    kind: str              # stolen, kept or drawn
    item: int
    year: int
    cause: int | None      # the theft, for a stolen thing


#: (holder, relation, target index or item title, the event behind it).
Edge = tuple[int, str, int | str, int | None]


class Ledger:
    """Everything this module keeps, for one `History`."""

    def __init__(self, h: History) -> None:
        self.h = h
        self.rng = h.rng["motives"]
        self.items: list[Item] = []
        self.held: dict[int, list[int]] = {}
        self.grudges: list[Grudge] = []
        self.holding: dict[int, list[Grudge]] = {}
        self.debts: list[Debt] = []
        self.open: list[Debt] = []
        self.accuser: dict[int, int] = {}
        self.secrets: list[Secret] = []
        #: Items gone to the store this year, issued again next year. A
        #: forbidden thing handed in is destroyed instead.
        self.stored: list[int] = []
        #: (year, title, department, appointed, passed over), from
        #: `History._appoint`.
        self.appointed: list[tuple[int, str, str, int, int]] = []
        #: Filled by `settle`.
        self.edges: list[Edge] = []
        self.causes: set[int] = set()
        self.by_holder: dict[int, list[Edge]] = {}
        self.kept: list[Secret] = []

    # --- the founding ---------------------------------------------------------------

    def found(self) -> None:
        """Deal the canon out to founding adults."""
        h, rng = self.h, self.rng
        adults = sorted(i for i, p in h.alive.items() if -p.born >= g.WORKING_AGE)
        for kind, (_, per) in ITEMS.items():
            for n in range(max(1, round(per * h.target / 10_000))):
                item = Item(len(self.items), kind, f"{kind} No. {n + 1}")
                self.items.append(item)
                self._pass(item, h.people[rng.choice(adults)], 0, "founding")

    # --- one year ---------------------------------------------------------------------

    def year(self, year: int, deaths: list[Person]) -> None:
        """After the incidents: bequests, debts settled, the passed-over, and
        each adult's one draw for a theft, a dispute or a loan."""
        if self.stored:
            adults = [p for p in self.h.alive.values() if year - p.born >= g.WORKING_AGE]
            for index in self.stored:
                self._pass(self.items[index], self.rng.choice(adults), year, "issued")
            self.stored.clear()
        for p in deaths:
            self._bequeath(p, year)
        self._settle(year, {p.index for p in deaths})
        for when, title, dept, holder, passed in self.appointed:
            e = self.h._event(when, APPOINTMENT, dept, title,
                              [(self.h.people[holder], "appointed"),
                               (self.h.people[passed], "passed over")])
            self._grudge(passed, holder, when, e, PASSED_OVER)
        self.appointed.clear()
        rng = self.rng
        for p in list(self.h.alive.values()):
            if year - p.born < g.WORKING_AGE:
                continue
            t = p.traits
            unrest = (t[TEMPER] + 1 - t[THRIFT]) / 2
            if unrest + GRUDGE_DISCONTENT > 1 - UNREST:
                unrest += GRUDGE_DISCONTENT * min(1.0, self._held(p.index, year))
            crime = (1 - (1 - CRIME_WEEK * unrest * unrest) ** 52
                     if unrest > 1 - UNREST else 0.0)
            dispute = DISPUTE_RATE * (t[TEMPER] / 0.5) ** 2
            loan = LOAN_RATE * ((1 - t[THRIFT]) / 0.5) ** 2
            u = rng.random()
            if u < crime:
                self._theft(p, year)
            elif u < crime + dispute:
                self._dispute(p, year)
            elif u < crime + dispute + loan:
                self._borrow(p, year)

    def _held(self, person: int, year: int) -> float:
        return sum(x.strength(year) for x in self.holding.get(person, ()))

    def met(self, p: Person, year: int) -> list[int]:
        """The living adults ``p`` sees: crew, household, the flats either
        side and across the corridor, and anybody on a committee with them."""
        h = self.h
        out: set[int] = set(h.crews.get(p.crew, ())) if p.crew else set()
        if p.home is not None:
            floor, bearing, ring = p.home
            at = schema.RINGS.index(ring)
            homes = [p.home, (floor, (bearing + schema.BEARING_STEP) % schema.CLOCK, ring),
                     (floor, (bearing - schema.BEARING_STEP) % schema.CLOCK, ring)]
            homes += [(floor, bearing, schema.RINGS[r]) for r in (at - 1, at + 1)
                      if 0 <= r < len(schema.RINGS)]
            for home in homes:
                out |= h.flats.occupants.get(home, set())
        for name, _, until in p.seats:
            if until is None:
                out |= {s.holder.index for s in h.seats[name] if s.holder is not None}
        out.discard(p.index)
        return sorted(i for i in out if i in h.alive
                      and year - h.people[i].born >= g.WORKING_AGE)

    def _theft(self, thief: Person, year: int) -> None:
        h, rng = self.h, self.rng
        near = self.met(thief, year)
        if not near:
            return
        victim = h.people[rng.choices(
            near, weights=[1 + ITEM_PULL * bool(self.held.get(i)) for i in near])[0]]
        mine = self.held.get(victim.index, [])
        item = self.items[rng.choice(mine)] if mine and rng.random() < ITEM_SHARE else None
        cause = item.title if item else rng.choice(LOOT)
        place = schema.address(*victim.home) if victim.home else g.level(1)
        if rng.random() < CATCH:
            # SimSilo's thief blames the Sheriff for the cells. Here it is the
            # one who reported them: a Sheriff named in every theft report
            # had a hundred of them in the lead, past what the device reads.
            e = h._event(year, THEFT, place, cause, [(victim, "victim"), (thief, "accused")])
            self._grudge(victim.index, thief.index, year, e, ROBBED)
            self._grudge(thief.index, victim.index, year, e, CELLS)
            self.accuser[thief.index] = victim.index
        else:
            e = h._event(year, THEFT, place, cause, [(victim, "victim")])
            if item is not None:
                self._pass(item, thief, year, "stolen")
                self.secrets.append(Secret(thief.index, "stolen", item.index, year, e))

    def _dispute(self, p: Person, year: int) -> None:
        h, rng = self.h, self.rng
        near = self.met(p, year)
        if not near:
            return
        other = h.people[rng.choices(
            near, weights=[h.people[i].traits[TEMPER] ** 2 for i in near])[0]]
        place = schema.address(*p.home) if p.home else g.level(1)
        e = h._event(year, DISPUTE, place, rng.choice(DISPUTE_CAUSES),
                     [(p, "party"), (other, "party")])
        self._grudge(p.index, other.index, year, e, QUARREL)
        self._grudge(other.index, p.index, year, e, QUARREL)

    def _borrow(self, p: Person, year: int) -> None:
        h, rng = self.h, self.rng
        owed = {d.creditor for d in self.open if d.debtor == p.index}
        near = [i for i in self.met(p, year) if i not in owed]
        if not near:
            return
        lender = h.people[rng.choices(
            near, weights=[h.people[i].traits[THRIFT] ** 2 for i in near])[0]]
        place = schema.address(*lender.home) if lender.home else g.level(1)
        e = h._event(year, LOAN, place, rng.choice(LOANS),
                     [(lender, "lender"), (p, "borrower")])
        debt = Debt(p.index, lender.index, year, e)
        self.debts.append(debt)
        self.open.append(debt)

    def _settle(self, year: int, dead: set[int]) -> None:
        """Debts end with a death, or are repaid at the debtor's thrift."""
        still: list[Debt] = []
        for d in self.open:
            if d.creditor in dead or d.debtor in dead:
                d.settled = year
                d.how = "creditor died" if d.creditor in dead else "debtor died"
            elif self.rng.random() < REPAY + REPAY_THRIFT * self.h.people[d.debtor].traits[THRIFT]:
                d.settled, d.how = year, "repaid"
            else:
                still.append(d)
        self.open = still

    def _grudge(self, holder: int, target: int, year: int, cause: int,
                weight: float) -> None:
        x = Grudge(holder, target, year, cause, weight)
        self.grudges.append(x)
        self.holding.setdefault(holder, []).append(x)

    # --- cleanings --------------------------------------------------------------------

    def blamed(self, cleaned: Person, year: int, named: set[int],
               ) -> list[tuple[Person, str]]:
        """Who else a cleaning's report names: whoever last accused the
        cleaned of anything, if alive, and the adult kin, who will blame
        them - or the Sheriff, with nobody else to blame."""
        h = self.h
        out: list[tuple[Person, str]] = []
        accuser = self.accuser.get(cleaned.index)
        if accuser is not None and accuser in h.alive and accuser not in named:
            out.append((h.people[accuser], "accuser"))
            named = named | {accuser}
        kin = [cleaned.spouses[-1]] if cleaned.spouses else []
        kin += [i for i in (cleaned.father, cleaned.mother) if i is not None]
        kin += cleaned.children
        out += [(h.people[i], "kin") for i in dict.fromkeys(kin)
                if i in h.alive and i not in named
                and year - h.people[i].born >= g.WORKING_AGE]
        return out

    def sent(self, event: int) -> None:
        """The kin of the cleaned bear a grudge against the accuser, or else
        against the Sheriff."""
        e = self.h.events[event]
        blame = next((i for i, role in e.roles if role == "accuser"),
                     next((i for i, role in e.roles if role == "sheriff"), None))
        if blame is None:
            return
        for i, role in e.roles:
            if role == "kin":
                self._grudge(i, blame, e.year, event, CLEANED_KIN)

    # --- possessions ------------------------------------------------------------------

    def _pass(self, item: Item, to: Person | None, year: int, how: str) -> None:
        if item.owner is not None:
            item.hands[-1].until = year
            self.held[item.owner].remove(item.index)
        item.owner = None if to is None else to.index
        if to is None:
            item.hands.append(Holding(-1, year, year, how))
            if item.kind not in FORBIDDEN:
                self.stored.append(item.index)
            return
        item.hands.append(Holding(to.index, year, None, how))
        self.held.setdefault(to.index, []).append(item.index)

    def heir(self, p: Person, year: int) -> Person | None:
        """The living spouse, then the eldest living child old enough to
        hold anything (`generate.WORKING_AGE`)."""
        h = self.h
        if p.spouses and p.spouses[-1] in h.alive:
            return h.people[p.spouses[-1]]
        children = sorted((h.people[i] for i in p.children if i in h.alive
                           and year - h.people[i].born >= g.WORKING_AGE),
                          key=lambda c: (c.born, c.index))
        return children[0] if children else None

    def _bequeath(self, p: Person, year: int) -> None:
        for index in list(self.held.get(p.index, ())):
            item, heir, how = self.items[index], self.heir(p, year), "inherited"
            if heir is None and item.kind in FORBIDDEN:
                # Whoever clears the flat finds it, and may keep quiet.
                near = self.met(p, year)
                heir, how = (self.h.people[self.rng.choice(near)], "found") if near else (None, "")
            if heir is None:
                self._pass(item, None, year, "to the store")
                continue
            t = heir.traits
            if item.kind in FORBIDDEN:
                if self.rng.random() < KEEP * (t[CURIOSITY] + 1 - t[PIETY]):
                    self._pass(item, heir, year, how)
                    self.secrets.append(Secret(heir.index, "kept", index, year, None))
                else:
                    self._pass(item, None, year, "handed in")
            elif item.kind == "Ration card":
                if self.rng.random() < 1 - t[PIETY]:
                    self._pass(item, heir, year, "inherited")
                    self.secrets.append(Secret(heir.index, "drawn", index, year, None))
                else:
                    self._pass(item, None, year, "handed in")
            else:
                self._pass(item, heir, year, "inherited")

    # --- the present ------------------------------------------------------------------

    def settle(self, now: int) -> None:
        """The edges the card carries: a live grudge or an outstanding debt
        held by somebody alive, against somebody alive or lately dead, and
        what each living person holds. And the secrets still kept."""
        people = self.h.people

        def end(target: int) -> int | None:
            died = people[target].died
            if died is None:
                return now
            return died if died >= now - RECENT else None

        pairs: dict[tuple[int, int], list[Grudge]] = {}
        for x in self.grudges:
            pairs.setdefault((x.holder, x.target), []).append(x)
        edges: list[Edge] = []
        for (holder, target), held in pairs.items():
            at = end(target)
            if people[holder].died is not None or at is None:
                continue
            if sum(x.strength(at) for x in held) >= LIVE:
                latest = max(held, key=lambda x: (x.year, x.cause))
                edges.append((holder, GRUDGE, target, latest.cause))
        owed: dict[tuple[int, int], Debt] = {}
        for d in self.debts:
            if people[d.debtor].died is None and end(d.creditor) is not None and (
                    d.settled is None or d.how == "creditor died"):
                owed[d.debtor, d.creditor] = d
        edges += [(a, OWES, b, d.cause) for (a, b), d in owed.items()]
        edges += [(i.owner, OWNS, i.title, None) for i in self.items
                  if i.owner is not None and people[i.owner].died is None]
        self.edges = sorted(edges, key=lambda e: (e[0], e[1], str(e[2])))
        self.causes = {e[3] for e in self.edges if e[3] is not None} | self._citable()
        self.by_holder = {}
        for e in self.edges:
            self.by_holder.setdefault(e[0], []).append(e)
        self.kept = [s for s in self.secrets
                     if self.items[s.item].owner == s.person
                     and people[s.person].died is None
                     and self.items[s.item].hands[-1].since == s.year]

    def _citable(self) -> set[int]:
        """The events a case's Judicial file can cite, so each is an article
        the player can look up: for every pair of a natural death in the
        last year anybody died and somebody alive now, with any grudge or
        debt between them ever, either way round, the latest event behind
        one. `cases._motives` picks the same event by the same rule - latest
        year, then latest event."""
        people = self.h.people
        final = max((p.died for p in people if p.died is not None), default=None)
        dead = {p.index for p in people if p.died == final and p.fate == g.FATES[1]}
        latest: dict[tuple[int, int], tuple[int, int]] = {}
        links = [(x.holder, x.target, x.year, x.cause) for x in self.grudges]
        links += [(d.debtor, d.creditor, d.year, d.cause) for d in self.debts]
        for a, b, year, cause in links:
            if (a in dead and people[b].died is None) or (b in dead and people[a].died is None):
                pair = (min(a, b), max(a, b))
                latest[pair] = max(latest.get(pair, (year, cause)), (year, cause))
        return {cause for _, cause in latest.values()}

    def of(self, p: Person) -> list[Edge]:
        """``p``'s edges, in order."""
        return self.by_holder.get(p.index, [])

    def secret_text(self, s: Secret) -> tuple[str, str]:
        """(the fact, the record that contradicts it)."""
        people, item = self.h.people, self.items[s.item]
        who = people[s.person].name
        if s.kind == "stolen":
            e = self.h.events[s.cause] if s.cause is not None else None
            victim = people[e.roles[0][0]].name if e else "its keeper"
            return (f"{who} holds {item.title}, taken from {victim} in year {s.year}.",
                    f"The {e.title if e else 'theft'} names no thief, and {item.title} "
                    f"was never recovered.")
        before = people[item.hands[-2].person].name if len(item.hands) > 1 else "its keeper"
        if s.kind == "kept":
            return (f"{who} holds {item.title}, which {before} held until year {s.year}.",
                    f"Judicial register, year {s.year}: {item.title}, of the estate of "
                    f"{before}, handed in and destroyed.")
        return (f"{before}, in whose name {item.title} is, died in year {s.year}.",
                f"Supply ledger, year {g.NOW - 1}: rations drawn on {item.title}, "
                f"in the name of {before}.")


# --- writing ----------------------------------------------------------------------
#
# What `history` adds for the ledger. Every edge ends on an article: a person,
# an item, or an event `history.articled` makes one because an edge here cites
# it.

Article = tuple[str, str, str]


def _target(world: World, edge: Edge) -> str:
    return edge[2] if isinstance(edge[2], str) else world.people[edge[2]].name


def lead(world: World, p: Person) -> list[str]:
    """One sentence per edge `person_edges` yields."""
    if world.ledger is None:
        return []
    who = "He" if p.male else "She"
    out = []
    for e in world.ledger.of(p):
        cause = "" if e[3] is None else f", from the {world.events[e[3]].title}"
        verb = {GRUDGE: "bears a grudge against", OWES: "owes", OWNS: "keeps"}[e[1]]
        out.append(f"{who} {verb} {_target(world, e)}{cause}.")
    return out


def person_edges(world: World, p: Person) -> list[tuple[str, str]]:
    if world.ledger is None:
        return []
    return [(e[1], _target(world, e)) for e in world.ledger.of(p)]


def corpus(world: World) -> tuple[list[Article], list[Article]]:
    """An article and a type for every item. Who holds it now is an `owns`
    edge from the holder; who held it before is only prose."""
    if world.ledger is None:
        return [], []
    source = schema.SOURCE
    articles: list[Article] = []
    types: list[Article] = []
    for item in world.ledger.items:
        hands = [h for h in item.hands if h.person >= 0]
        chain = "; ".join(f"{world.people[h.person].name} from year {h.since} ({h.how})"
                          for h in hands[-3:])
        gone = (f" It went {item.hands[-1].how} in year {item.hands[-1].since}."
                if item.owner is None else "")
        articles.append((source, item.title, f"{item.title} is {ITEMS[item.kind][0]}. "
                                             f"Held by {chain}.{gone}"))
        types.append((source, "item", item.title))
    return articles, types


def store(db: sqlite3.Connection, world: World) -> None:
    """Traits, items, holdings, grudges, debts and secrets, in their tables."""
    ledger = world.ledger
    source = schema.SOURCE
    name = [p.name for p in world.people]
    db.executemany(
        f"INSERT INTO trait (source, person, {', '.join(TRAITS)}) "
        f"VALUES (?, ?{', ?' * len(TRAITS)})",
        [(source, p.name, *(level(x) for x in p.traits))
         for p in world.people if p.traits])
    if ledger is None:
        return
    db.executemany("INSERT INTO item (source, title, kind) VALUES (?, ?, ?)",
                   [(source, i.title, i.kind) for i in ledger.items])
    db.executemany(
        "INSERT INTO possession (source, item, person, since, until, how) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [(source, i.title, name[h.person], h.since, h.until, h.how)
         for i in ledger.items for h in i.hands if h.person >= 0])
    db.executemany(
        "INSERT INTO grudge (source, holder, target, year, cause, weight) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [(source, name[x.holder], name[x.target], x.year, x.cause, x.weight)
         for x in ledger.grudges])
    db.executemany(
        "INSERT INTO debt (source, debtor, creditor, year, cause, settled, how) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(source, name[d.debtor], name[d.creditor], d.year, d.cause, d.settled,
          d.how or None) for d in ledger.debts])
    db.executemany(
        "INSERT INTO secret (source, person, kind, subject, year, fact, record) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(source, name[s.person], s.kind, ledger.items[s.item].title, s.year,
          *ledger.secret_text(s)) for s in ledger.kept])
