"""Version 3's jobs and home levels, after SimSilo (issue #138, phase 2).

Hand-written: the mapping from SimSilo's roles and level plan onto the
fourteen departments the card and the classifier already know. The numbers
it maps from are in `simsilo.py`, which is generated and never edited (MIT,
Copyright (c) 2026 Michael Burns and Simsilo contributors).

Version 3 only. Versions 1 and 2 read `generate.DEPARTMENTS`, which keeps
its name and its contents: `tests/test_buildworld.py` and
`tests/test_cases.py` import it, and version 1 is pinned byte for byte.

- **Departments stay fourteen, with the same names.** SimSilo's twelve map
  onto them cleanly, and a department name is in voices, rooms, committees
  and authored text; a new one would buy no accuracy.
- **SimSilo's roles become titles.** v1 titles are kept verbatim, and 48 are
  appended. Every title is an article with a `part_of` edge, so a title is
  unique silo-wide: SimSilo's `dispatcher` is a Freight Dispatcher because
  the Sheriff's Office has a Dispatcher, and its `cleaner` is a Sweeper
  because a cleaning here is an execution.
- **Seven departments move** to SimSilo's band for their work
  (`simsilo.LEVELS`); the other seven already sit in theirs.
- **The plant** (phase 3): SimSilo's asset classes as named units, each
  kept by a department, and the counted parts their bills use. `upkeep.py`
  runs them a year at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import simsilo
from generate import DEPARTMENTS

#: department -> home level under version 3, where it differs from version
#: 1's. Each is inside SimSilo's band for the work: IT 29-33, the warehouse
#: and library 102-107, the Hospital 17-19, the chem plant in Mechanical
#: Upper 127-133, recycling 100-101, the treatment train 134-140, and the
#: mine adit in the Deep, 141-144.
HOME_LEVELS_V3: dict[str, int] = {
    "IT": 31, "Supply": 102, "Medical": 18, "Chemical": 130, "Recycling": 100,
    "Water Treatment": 136, "Mining": 142,
}

#: Titles version 3 adds to each department, after version 1's, from
#: SimSilo's `roles.toml`. IT and the Sheriff's Office add none.
NEW_TITLES_V3: dict[str, tuple[str, ...]] = {
    "Farms": ("Nutrient Tech", "Pollinator", "Blight Warden", "Herder", "Fish Keeper",
              "Hatchery Keeper", "Veterinarian"),
    "Mechanical": ("Fitter", "Millwright", "Smith", "Glassworker", "Rigger", "Inspector",
                   "Refrigeration Tech"),
    "Electrical": ("Motor Winder", "Electronics Tech"),
    "Water Treatment": ("Plumber",),
    "Supply": ("Porter", "Freight Dispatcher", "Landing Keeper", "Storekeeper", "Spinner",
               "Weaver", "Dyer", "Tailor", "Cobbler", "Papermaker", "Printer"),
    "Cafeteria": ("Baker", "Preserver", "Miller", "Butcher", "Mushroom Grower"),
    "Chemical": ("Distiller", "Soap Maker", "Renderer", "Tanner", "Board Presser"),
    "Recycling": ("Sweeper", "Launderer", "Waste Handler", "Pest Controller"),
    "Medical": ("Lab Tech",),
    "Nursery": ("Librarian",),
    "Judicial": ("Records Clerk", "Lottery Clerk"),
    "Mining": ("Smelter Hand", "Geologist"),
}

#: department -> (home level, job titles) under version 3: version 1's table
#: with the levels above and the new titles appended, in version 1's order.
DEPARTMENTS_V3: dict[str, tuple[int, tuple[str, ...]]] = {
    dept: (HOME_LEVELS_V3.get(dept, home), jobs + NEW_TITLES_V3.get(dept, ()))
    for dept, (home, jobs) in DEPARTMENTS.items()
}

#: department -> the `simsilo.LEVELS` band its version 3 home level is in.
#: Recycling and Supply share SimSilo's Supply band (94-107), whose
#: contents put recycling at 100-101 and the warehouse at 102-107; the
#: Nursery's band is Residential A, which holds the school; Electrical's is
#: the Lower Cistern, with its substation.
HOME_BANDS_V3: dict[str, str] = {
    "Cafeteria": "Top", "Sheriff's Office": "Top", "Judicial": "Administration",
    "Nursery": "Residential A", "Medical": "Hospital", "IT": "IT", "Farms": "Farms Lower",
    "Recycling": "Supply", "Supply": "Supply", "Electrical": "Lower Cistern",
    "Chemical": "Mechanical Upper", "Water Treatment": "Mechanical Core",
    "Mechanical": "Mechanical Core", "Mining": "Deep",
}

#: SimSilo's measured departments (`simsilo.MEASURED_WORKERS`) -> the
#: version 3 departments that do that work. Each row is a group, because
#: SimSilo's maintenance is three departments here and its farms and
#: animals are one.
MEASURED_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("farms", "animals"), ("Farms",)),
    (("maintenance",), ("Mechanical", "Electrical", "Water Treatment")),
    (("kitchens", "processing", "porters"), ("Cafeteria", "Chemical", "Supply")),
    (("admin",), ("IT", "Judicial")),
    (("education",), ("Nursery",)),
    (("sanitation",), ("Recycling",)),
    (("medical",), ("Medical",)),
    (("mine",), ("Mining",)),
    (("sheriff",), ("Sheriff's Office",)),
)
#: The groups whose version 3 share departs from SimSilo's on purpose; see
#: `history.DEPARTMENT_WEIGHTS`. Mining is kept at 3 for a crew and takes
#: its 2.2 points from Farms; admin's offices are 8 rather than 11.9; and
#: maintenance's three come to 23.5 with the pump and plumbing shops.
DEPARTURES: frozenset[str] = frozenset({"mine", "farms", "admin", "maintenance"})

#: The draw weight of a title within its department; anything absent is 1.
#: The weights set the planned shares below; what one run hires is
#: measured in README.md ("Jobs and levels, after SimSilo"), 47.8%, 9.9%,
#: 79.1% and 74.5% at seed 18. SimSilo's figures are its measured workers
#: (`MEASURED_WORKERS`) except where said:
#:
#:   Supply: the porters (Runner, Porter, Freight Dispatcher, Landing Keeper)
#:   are planned at 10 of 20, as SimSilo measures 245 porters against the
#:   250 its `roles.toml` puts in supply (a headcount, not a measurement).
#:   Farms: the four animal titles are planned at 4 of 50, SimSilo's
#:   measured 81 animal workers to 926 on the farms.
#:   Cafeteria: the kitchen titles are planned at 9 of 12, the rest is food
#:   processing (SimSilo's 305 in kitchens against 201 in processing).
#:   Recycling: sanitation is planned at 15 of 19, the rest is the recycler
#:   (SimSilo's 244 in sanitation; the recycler is a single role).
#:
#: Capped titles (`generate.TITLE_CAPS`) are appointed, not drawn, so a
#: weight on one would mean nothing.
TITLE_WEIGHTS_V3: dict[str, float] = {
    "Grower": 20, "Irrigator": 6, "Harvester": 12, "Soil Tender": 3, "Nutrient Tech": 2,
    "Runner": 2, "Porter": 6,
    "Cook": 3, "Server": 2,
    "Sweeper": 8, "Launderer": 3, "Waste Handler": 3,
}

#: SimSilo role (`simsilo.ROLES`) -> the z80ai title that holds it. A role a
#: version 1 title already covers maps to that title; a role that is an office
#: rather than a trade - the mayor's office, the judicial and IT offices,
#: which here are whole departments - maps to "". `baker` is in SimSilo's
#: kitchens and its processing both, so 74 roles are 73 names.
ROLE_TITLE: dict[str, str] = {
    # maintenance
    "machinist": "Machinist", "fitter": "Fitter", "millwright": "Millwright",
    "welder": "Welder", "electrician": "Electrician", "motor_winder": "Motor Winder",
    "plumber": "Plumber", "refrigeration_tech": "Refrigeration Tech",
    "electronics_tech": "Electronics Tech", "smith": "Smith", "glassworker": "Glassworker",
    "rigger": "Rigger", "inspector": "Inspector",
    # farms and animals
    "grower": "Grower", "nutrient_tech": "Nutrient Tech", "seed_keeper": "Seed Keeper",
    "pollinator": "Pollinator", "harvest_crew": "Harvester",
    "pest_and_disease_warden": "Blight Warden", "herder": "Herder",
    "fish_keeper": "Fish Keeper", "hatchery_keeper": "Hatchery Keeper",
    "veterinarian": "Veterinarian",
    # processing and kitchens
    "miller": "Miller", "baker": "Baker", "butcher": "Butcher", "tanner": "Tanner",
    "renderer": "Renderer", "brewer_and_distiller": "Distiller", "soap_maker": "Soap Maker",
    "board_presser": "Board Presser", "mushroom_grower": "Mushroom Grower", "cook": "Cook",
    "preserver": "Preserver", "server": "Server", "dishwasher": "Dishwasher",
    # supply and porters
    "spinner": "Spinner", "weaver": "Weaver", "dyer": "Dyer", "tailor": "Tailor",
    "cobbler": "Cobbler", "storekeeper": "Storekeeper", "recycler": "Reclaimer",
    "papermaker": "Papermaker", "printer": "Printer", "porter": "Porter",
    "dispatcher": "Freight Dispatcher", "landing_keeper": "Landing Keeper",
    # medical
    "physician": "Doctor", "surgeon": "Surgeon", "nurse": "Nurse Practitioner",
    "midwife": "Midwife", "pharmacist": "Apothecary", "lab_tech": "Lab Tech",
    # sanitation
    "cleaner": "Sweeper", "launderer": "Launderer", "waste_handler": "Waste Handler",
    "pest_controller": "Pest Controller",
    # mine
    "miner": "Miner", "driller": "Drill Hand", "smelter_hand": "Smelter Hand",
    "geologist": "Geologist",
    # education, sheriff, admin
    "teacher": "Teacher", "librarian": "Librarian", "archivist": "Archivist",
    "sheriff": "Sheriff", "deputy": "Deputy", "jailer": "Jailer",
    "mayor_office": "", "judicial": "", "it": "", "records": "Records Clerk",
    "lottery_office": "Lottery Clerk",
}

# --- the plant (phase 3) ----------------------------------------------------------

#: SimSilo asset class (`simsilo.ASSETS`) -> the units version 3 names in it.
#: SimSilo's one 275 MW generator is three sets here, each a third of its
#: hours and its parts bill, so the authored log of Generator Three stays
#: true. Left out: the per-m2 and per-person aggregates, which have no unit
#: to name (grow lights, hydroponics, structure, domestic), and five small
#: classes no department here keeps (composters, the mushroom house, UV
#: lamps, the freeze dryer, the cryobank). SimSilo's still is the Distillery
#: and its servers the Server Room: "Still" is an adverb in every question,
#: and "Servers" is one letter from the Cafeteria's Server.
UNIT_TITLES: dict[str, tuple[str, ...]] = {
    "generator": ("Generator One", "Generator Two", "Generator Three"),
    "backup_generator": ("Backup Generator",),
    "sump_pumps": tuple(f"Sump Pump {n}" for n in range(1, 13)),
    "water_lift": tuple(f"Lift Pump {n}" for n in range(1, 21)),
    "chillers": tuple(f"Chiller {n}" for n in range(1, 11)),
    "ventilation": tuple(f"Air Handler {n}" for n in range(1, 21)),
    "water_treatment": ("Treatment Train 1", "Treatment Train 2"),
    "sewage_digesters": ("Digester 1", "Digester 2"),
    "fish_tanks": ("Fish Tanks",),
    "machine_shop": ("Machine Shop",),
    "electronics_lab": ("Electronics Lab",),
    "pump_shop": ("Pump Shop",),
    "motor_shop": ("Motor Shop",),
    "plumbing_shop": ("Plumbing Shop",),
    "brewery_and_still": ("Distillery",),
    "cold_store": ("Cold Store",),
    "salt_works": ("Salt Works",),
    "recycler": ("Recycler",),
    "paper_mill": ("Paper Mill",),
    "pharmacy": ("Pharmacy",),
    "servers": ("Server Room",),
    "library": ("Library",),
    "chem_plant": ("Chem Plant",),
    "mine_works": ("Mine Works",),
}

#: Unit -> the year it was taken out of service, after which it wears, uses
#: and fails nothing. The authored "Maintenance Log: Generator Three" says
#: Generator One was taken down in year 206, and a report of it tripping
#: in year 211 would make that entry a lie.
OUT_OF_SERVICE: dict[str, int] = {"Generator One": 206}

#: SimSilo asset class -> the department that keeps it.
ASSET_DEPARTMENT: dict[str, str] = {
    "generator": "Mechanical", "backup_generator": "Mechanical", "chillers": "Mechanical",
    "ventilation": "Mechanical", "machine_shop": "Mechanical", "motor_shop": "Mechanical",
    "sump_pumps": "Water Treatment", "water_lift": "Water Treatment",
    "water_treatment": "Water Treatment", "sewage_digesters": "Water Treatment",
    "pump_shop": "Water Treatment", "plumbing_shop": "Water Treatment",
    "electronics_lab": "Electrical", "servers": "IT", "fish_tanks": "Farms",
    "cold_store": "Supply", "library": "Supply", "paper_mill": "Supply",
    "pharmacy": "Medical", "recycler": "Recycling", "chem_plant": "Chemical",
    "brewery_and_still": "Chemical", "salt_works": "Chemical", "mine_works": "Mining",
}

#: The asset classes that are shops: they make parts and mend the plant.
SHOPS: tuple[str, ...] = ("machine_shop", "pump_shop", "motor_shop", "plumbing_shop",
                          "electronics_lab")

#: SimSilo part (`simsilo.PARTS`) -> its title, for the parts the units'
#: bills name. SimSilo's names are catalogue lines ("bolts_nuts_washers");
#: these are what a store clerk would write on a slip.
PART_TITLES: dict[str, str] = {
    "bolts_nuts_washers": "Bolts and Nuts", "bronze_bushings": "Bronze Bushings",
    "babbitt_bearings": "Babbitt Bearings", "ball_bearings": "Ball Bearings",
    "leather_cup_seals": "Leather Cup Seals", "fiber_gaskets_and_packing": "Gaskets and Packing",
    "rubber_seals_and_hose": "Rubber Seals and Hose", "bioplastic_o_rings": "O-Rings",
    "casings_impellers_housings": "Impellers and Casings",
    "shafts_and_gears": "Shafts and Gears", "belts_chain_rope": "Belts and Chain",
    "pipe_and_fittings": "Pipe Fittings", "valves_and_taps": "Valves and Taps",
    "insulated_cable": "Insulated Cable",
    "transformers_relays_contactors": "Relays and Contactors", "motors": "Electric Motors",
    "passives": "Resistors and Capacitors", "semiconductors_and_boards": "Circuit Boards",
    "panes_bottles_jars_tubes": "Glassware", "lenses": "Lenses", "hurd_board": "Hurd Board",
}


@dataclass(frozen=True)
class Unit:
    """One named piece of plant: a share of a SimSilo asset class."""

    title: str
    asset: simsilo.Asset
    department: str
    level: int
    #: Of the class's per-unit hours and parts bill: a third for each
    #: generator, otherwise one.
    share: float


def unit_level(asset: simsilo.Asset, department: str) -> int:
    """The department's home level when it is inside the class's SimSilo
    band, and otherwise the band's first level: the generators share
    Mechanical's Level 140, the sump pumps start the Deep at 141."""
    first, last = asset.levels[0]
    home = DEPARTMENTS_V3[department][0]
    return home if first <= home <= last else first


def _units() -> tuple[Unit, ...]:
    out: list[Unit] = []
    for asset in simsilo.ASSETS:
        titles = UNIT_TITLES.get(asset.name, ())
        dept = ASSET_DEPARTMENT.get(asset.name, "")
        out += [Unit(t, asset, dept, unit_level(asset, dept), asset.units / len(titles))
                for t in titles]
    return tuple(out)


#: Every unit, in SimSilo's order.
UNITS: tuple[Unit, ...] = _units()
#: The parts the units use, in SimSilo's catalogue order.
PARTS: tuple[simsilo.Part, ...] = tuple(
    p for p in simsilo.PARTS if any(p.name == n for u in UNITS for n, _ in u.asset.parts_bill))
