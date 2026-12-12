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
"""

from __future__ import annotations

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
