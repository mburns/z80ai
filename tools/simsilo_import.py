#!/usr/bin/env python3
"""
SimSilo's catalog, as a Python module the silo can import.

    python tools/simsilo_import.py SIMSILO_DIR            # writes data/silo/simsilo.py
    python tools/simsilo_import.py --check SIMSILO_DIR    # exit 1 if it would change

Exit 2 is any refusal: a clone at another commit or with edited files, a value
Python cannot write, or a Python older than 3.11.

SimSilo (MIT) simulates a silo of ten thousand week by
week, and its TOML holds the numbers this repository's silo wants for version 3:
crops and herds, the plant and its parts, the shops, the roles, the level plan.
Issue #138 is the plan for using them. This is its first phase, and it adds no
behaviour: it copies the tables into `data/silo/simsilo.py` as plain literals,
so the generator can read them on every Python the CI matrix runs. `tomllib`
needs 3.11 and the matrix starts at 3.10, which is why the output is a module
and not a vendored copy of the TOML.

The clone is read as data. Nothing in it is built or run, its commit is read
from `.git` by hand rather than by asking `git`, and `data/names.toml` is never
opened: `load` refuses it by name. The commit is pinned below. A clone at any
other commit is refused, so moving to a newer SimSilo is a deliberate edit to
`PINNED` and `BLOBS` in a pull request of its own, and `--check` shows what moved.
A clone at the right commit with an edited file is refused too: every file read
must hash to its git blob at the pinned commit.

Where SimSilo leaves a field out, the module carries the default SimSilo's own
loader fills in. From `crates/simsilo-core/src/config.rs`: an asset's units are
1, its priority 5, its repair gain 2, and its repairer the machine shop; a
crop's medium is hydroponic; a herd has one unit. From `catalog.rs:127-135`: a
part's shop is the machine shop.

`MEASURED_WORKERS` is not in the TOML. It is the measured column of the
generated departments table in SimSilo's `docs/design.md`, copied with its line
anchor, because a ten-year baseline run measured it and nothing configures it.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the module this writes imports there, this cannot
    print("simsilo_import.py needs Python 3.11 or later, for tomllib", file=sys.stderr)
    sys.exit(2)  # not 1, which --check keeps for drift

REPO = Path(__file__).resolve().parent.parent
OUTPUT = REPO / "data" / "silo" / "simsilo.py"
PINNED = "3b942d58b0d2ca117224e91de0dcc846d5d6ef54"
# The git blob SHA-1 of every file read, at PINNED. Each was confirmed present in
# the pinned shallow clone's pack, which holds that one commit's objects and no other.
BLOBS = {
    "data/crops.toml": "2adcb92ff0e0cabf9fd7d325cc2567c728fa846d",
    "data/species.toml": "42af40d020831f97a448e9d0552fe586bfdef639",
    "data/catalog/parts.toml": "48019c254ec3bf7923f36aa2263d4e6086a581cd",
    "data/catalog/materials.toml": "041325225d667959ae6f3314664f288ca7a07d76",
    "data/catalog/tools.toml": "c445dbb7bc8ad96af735c1c9f7f42e95fd7f8590",
    "data/assets.toml": "e68851f6e45297e3572675860a3d6d2296249b5e",
    "data/stores.toml": "baf58beec6fc43a6240365e09b5b3904471cfe28",
    "data/catalog/roles.toml": "76a368adc4279b7a7b6f112bdd2f09b360f003e3",
    "data/catalog/levels.toml": "4f941e1ba17e66bc18db4c3df2dcd894b954dcb7",
    "data/catalog/items.toml": "1e3cf805ed0d4961e258c25ed80da9a90c2a5446",
    "data/diet.toml": "42ac30c47fb622314ecceab1dbea002737453396",
    "data/silo.toml": "b0113fed8d461a60becad8ba320d8c041130db18",
    "docs/design.md": "cf81dfbf039dc535e252064f31fb16e492103896",
    "LICENSE": "7bb62090b09f8cd1f54e1308ca70f8b16264a3f7",
}
WIDTH = 100
REFUSED = "names.toml"

Row = dict[str, Any]
Getter = Callable[[Row], object]


# ---------------------------------------------------------------------------
# Reading the clone


def load(root: Path, relative: str) -> Row:
    """Parse one TOML file of the clone; `data/names.toml` is refused unread."""
    if Path(relative).name == REFUSED:
        raise ValueError(f"{relative}: the import never reads SimSilo's names")
    with (root / relative).open("rb") as fh:
        return tomllib.load(fh)


def blob_sha(data: bytes) -> str:
    """The SHA-1 git gives a file's bytes as a blob."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def dirty(root: Path) -> list[str]:
    """Every file read whose bytes are not its blob at the pinned commit."""
    return [rel for rel, sha in BLOBS.items() if blob_sha((root / rel).read_bytes()) != sha]


def head_commit(root: Path) -> str:
    """The clone's HEAD, read from `.git` without running anything in it."""
    git = root / ".git"
    head = (git / "HEAD").read_text().strip()
    if not head.startswith("ref: "):
        return head
    ref = head.removeprefix("ref: ")
    loose = git / ref
    if loose.is_file():
        return loose.read_text().strip()
    for line in (git / "packed-refs").read_text().splitlines():
        sha, _, name = line.partition(" ")
        if name == ref:
            return sha
    raise ValueError(f"{root}: cannot resolve {ref}")


def measured_workers(root: Path) -> tuple[dict[str, int], str]:
    """The workers column of design.md's generated departments table, and its anchor."""
    lines = (root / "docs" / "design.md").read_text().splitlines()
    start = lines.index("<!-- generated: departments -->")
    end = lines.index("<!-- /generated -->", start)
    header = [cell.strip() for cell in lines[start + 1].strip("|").split("|")]
    column = header.index("Workers (measured)")
    workers = {}
    for line in lines[start + 3 : end]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        workers[cells[0]] = int(cells[column])
    # Line numbers are one-based: the header row to the last department.
    return workers, f"docs/design.md:{start + 2}-{end}"


# ---------------------------------------------------------------------------
# Shapes: a dataclass in the output, and how each field is read from a row


@dataclass(frozen=True)
class Field:
    name: str
    type: str
    get: Getter
    note: str = ""  # a trailing comment on the field in the output, such as its source key


@dataclass(frozen=True)
class Shape:
    name: str
    doc: str
    fields: tuple[Field, ...]

    def make(self, row: Row) -> Record:
        return Record(self, tuple(f.get(row) for f in self.fields))


@dataclass(frozen=True)
class Record:
    shape: Shape
    values: tuple[object, ...]


def _text(key: str, default: str | None = None) -> Getter:
    return lambda row: str(row.get(key, default) if default is not None else row[key])


def _real(key: str, default: float | None = None) -> Getter:
    return lambda row: float(row.get(key, default) if default is not None else row[key])


def _count(key: str, default: int | None = None) -> Getter:
    def get(row: Row) -> int:
        value = row.get(key, default) if default is not None else row[key]
        if int(value) != value:
            raise ValueError(f"{key} = {value!r} is not a whole number")
        return int(value)

    return get


def _flag(key: str) -> Getter:
    return lambda row: bool(row.get(key, False))


def _texts(key: str) -> Getter:
    return lambda row: tuple(str(v) for v in row.get(key, ()))


def _pairs(key: str, name: str, amount: str) -> Getter:
    """A list of inline tables as (name, amount) pairs, in source order."""
    return lambda row: tuple((str(v[name]), float(v[amount])) for v in row.get(key, ()))


def _bill(key: str) -> Getter:
    """An inline table of amounts by name, as (name, amount) pairs in source order."""
    return lambda row: tuple((str(k), float(v)) for k, v in row.get(key, {}).items())


def _levels(row: Row) -> tuple[tuple[int, int], ...]:
    """Every level range a `place` names, inclusive at both ends."""
    return tuple(
        (int(lo), int(hi)) for spot in row.get("place", ()) for lo, hi in spot.get("levels", ())
    )


def _nested(shape: Shape, key: str) -> Getter:
    return lambda row: tuple(shape.make(v) for v in row.get(key, ()))


def _scalar(name: str, kind: str, table: str, key: str) -> Field:
    """A field read from `[table] key` of silo.toml, noting where it came from."""

    def get(row: Row) -> object:
        for part in table.split("."):
            row = row[part]
        return {"float": _real, "int": _count}[kind](key)(row)

    return Field(name, kind, get, f"data/silo.toml [{table}] {key}")


STRS = "tuple[str, ...]"
PAIRS = "tuple[tuple[str, float], ...]"
RANGES = "tuple[tuple[int, int], ...]"

CROP = Shape("Crop", "A crop: yield per hectare-tier a year, and what it asks of the farm.", (
    Field("name", "str", _text("name")),
    Field("product", "str", _text("product")),
    Field("yield_t_per_ha_year", "float", _real("yield_t_per_ha_year")),
    Field("days_to_harvest", "float", _real("days_to_harvest")),
    Field("photoperiod_h", "float", _real("photoperiod_h")),
    Field("water_l_per_m2_day", "float", _real("water_l_per_m2_day")),
    Field("n_kg_per_t", "float", _real("n_kg_per_t")),
    Field("residue_ratio", "float", _real("residue_ratio")),
    Field("residue_product", "str", _text("residue_product", "")),
    Field("medium", "str", _text("medium", "hydroponic")),
    Field("needs_pollination", "bool", _flag("needs_pollination")),
))

FARM = Shape("Farm", "A farm allocation: hectare-tiers of one crop, planted in staggered blocks.", (
    Field("name", "str", _text("name")),
    Field("band", "str", _text("band")),
    Field("crop", "str", _text("crop")),
    Field("ha_tiers", "float", _real("ha_tiers")),
    Field("blocks", "int", _count("blocks")),
    Field("priority", "int", _count("priority")),
    Field("rotation_share", "float", _real("rotation_share", 0.0)),
    Field("companion", "bool", _flag("companion")),
))

SPECIES = Shape("Species", "A herd, flock, or stock: breeders, litters, losses, products.", (
    Field("name", "str", _text("name")),
    Field("breeders", "float", _real("breeders")),
    Field("litter", "float", _real("litter_per_breeder_year")),
    Field("grow_days", "float", _real("grow_days")),
    Field("mortality", "float", _real("mortality_per_year")),
    Field("initial_growers", "float", _real("initial_growers", 0.0)),
    Field("breeders_of_grown", "float", _real("breeders_of_grown")),
    Field("breeder_feed_kg_day", "float", _real("breeder_feed_kg_day")),
    Field("grower_feed_kg_day", "float", _real("grower_feed_kg_day")),
    Field("units", "int", _count("units", 1)),
    Field("equipment", "str", _text("equipment", "")),
    Field("feed", PAIRS, _pairs("feed", "resource", "share")),
    Field("products", PAIRS, _pairs("slaughter_products", "resource", "kg_per_head")),
    Field("daily_products", PAIRS, _pairs("daily_products", "resource", "kg_per_head")),
    Field("levels", RANGES, _levels),
))

PART = Shape("Part", "A standard part: its material bill in kg, shop hours, and difficulty.", (
    Field("name", "str", _text("name")),
    Field("family", "str", _text("family")),
    Field("bill", PAIRS, _bill("bill")),
    Field("kg", "float", _real("kg", 0.0)),
    Field("hours", "float", _real("hours", 0.0)),
    Field("made_with", STRS, _texts("made_with")),
    Field("difficulty", "str", _text("difficulty")),
    Field("shop", "str", _text("shop", "machine_shop")),
    Field("notes", "str", _text("notes", "")),
))

MATERIAL = Shape("Material", "A raw material, its sources, and the share recycled (0 if unsaid).", (
    Field("name", "str", _text("name")),
    Field("resource", "str", _text("resource", "")),
    Field("supply", "str", _text("supply")),
    Field("sources", STRS, _texts("sources")),
    Field("recycle", "float", _real("recycle", 0.0)),
    Field("notes", "str", _text("notes", "")),
))

TOOL = Shape("Tool", "A tool of the tech tree, with the tools of the tier below that mend it.", (
    Field("name", "str", _text("name")),
    Field("tier", "str", _text("tier")),
    Field("shop", "str", _text("shop", "")),
    Field("repaired_by", STRS, _texts("repaired_by")),
    Field("makes", STRS, _texts("makes")),
    Field("notes", "str", _text("notes", "")),
))

SYSTEM = Shape("System", "A primary system: how it fails, and the shop and tools that mend it.", (
    Field("name", "str", _text("name")),
    Field("asset", "str", _text("asset", "")),
    Field("fails_by", STRS, _texts("fails_by")),
    Field("shop", "str", _text("shop", "")),
    Field("tools", STRS, _texts("tools")),
    Field("finite", STRS, _texts("finite")),
))

ASSET = Shape("Asset", (
    "A class of plant that wears: units, wear and hours a unit-year, and its parts.\n\n"
    "    `parts` is bulk material in kg; `parts_bill` is counted parts. Both are per unit\n"
    "    a year. `repaired_by` is the role of the shop whose condition limits its repairs."
), (
    Field("name", "str", _text("name")),
    Field("role", "str", _text("role")),
    Field("priority", "int", _count("priority", 5)),
    Field("units", "float", _real("units", 1.0)),
    Field("units_per", "str", _text("units_per", "fixed")),
    Field("wear", "float", _real("wear_per_year")),
    Field("hours", "float", _real("maintenance_h_per_unit_year")),
    Field("repair_gain", "float", _real("repair_gain", 2.0)),
    Field("parts", PAIRS, _pairs("parts", "resource", "kg_per_unit_year")),
    Field("parts_bill", PAIRS, _pairs("parts_bill", "part", "per_unit_year")),
    Field("repaired_by", "str", _text("repaired_by", "machine_shop")),
    Field("levels", RANGES, _levels),
))

ROLE = Shape("Role", "A named role within a SimSilo department.", (
    Field("name", "str", _text("name")),
    Field("critical", "bool", _flag("critical")),
    Field("notes", "str", _text("notes", "")),
))

DEPARTMENT = Shape("Department", "A department's steady-state headcount at 10,000, by role.", (
    Field("name", "str", _text("name")),
    Field("headcount", "int", _count("headcount")),
    Field("sim_department", "str", _text("sim_department", "")),
    Field("roles", "tuple[Role, ...]", _nested(ROLE, "roles")),
))

TRAINING = Shape("Training", "Careers, apprenticeships, and the masters a critical role needs.", (
    Field("career_years", "float", _real("career_years")),
    Field("apprenticeship_years", "float", _real("apprenticeship_years")),
    Field("apprentices_per_master", "float", _real("apprentices_per_master")),
    Field("masters_min_per_critical_role", "int", _count("masters_min_per_critical_role")),
))

BAND = Shape("Band", "A band of the level plan, levels `first` to `last` inclusive.", (
    Field("name", "str", _text("name")),
    Field("first", "int", lambda row: int(row["levels"][0])),
    Field("last", "int", lambda row: int(row["levels"][1])),
    Field("kind", "str", _text("kind")),
    Field("homes", "int", _count("homes", 0)),
    Field("contents", "str", _text("contents", "")),
))

ITEM = Shape("Item", "Kit a person, household, or job needs, and how long it lasts.", (
    Field("name", "str", _text("name")),
    Field("kit", "str", _text("kit")),
    Field("kg", "float", _real("kg", 0.0)),
    Field("bill", PAIRS, _bill("bill")),
    Field("life_years", "float", _real("life_years", 0.0)),
    Field("materials", STRS, _texts("materials")),
    Field("department", "str", _text("department", "")),
    Field("hazard", "str", _text("hazard", "")),
    Field("notes", "str", _text("notes", "")),
))

FOOD = Shape("Food", "A food: its energy, and the share of it lost a day in store.", (
    Field("resource", "str", _text("resource")),
    Field("kcal_per_kg", "float", _real("kcal_per_kg")),
    Field("spoil_per_day", "float", _real("spoil_per_day", 0.0)),
    Field("preservable", "bool", _flag("preservable")),
    Field("cold", "bool", _flag("cold")),
))

DIET = Shape("Diet", "The daily ration: its calories, the basket in kg a person, the foods.", (
    Field("kcal_per_person_day", "float", _real("kcal_per_person_day")),
    Field("basket", PAIRS, _pairs("items", "resource", "kg")),
    Field("foods", "tuple[Food, ...]", _nested(FOOD, "foods")),
))

INJURY = Shape("InjuryType", "Work injuries of one kind: rate, severity, and who suffers them.", (
    Field("name", "str", _text("name")),
    Field("departments", STRS, _texts("departments")),
    Field("rate_per_worker_year", "float", _real("rate_per_worker_year", 0.0)),
    Field("per_km_climbed", "float", _real("per_km_climbed", 0.0)),
    Field("minor_days", "float", _real("minor_days")),
    Field("major_share", "float", _real("major_share")),
    Field("major_days", "float", _real("major_days")),
    Field("fatal_share", "float", _real("fatal_share")),
    Field("disability_share", "float", _real("disability_share")),
    Field("disability", "str", _text("disability")),
))

BIOSECURITY = Shape("Biosecurity", "Blight on crop blocks and plague in herds, a year.", (
    Field("isolation", "float", _real("isolation")),
    Field("blight_per_block_year", "float", _real("blight_per_block_year")),
    Field("blight_spread", "float", _real("blight_spread")),
    Field("plague_per_herd_year", "float", _real("plague_per_herd_year")),
    Field("plague_mortality", "float", _real("plague_mortality")),
    Field("plague_spread", "float", _real("plague_spread")),
))

METHOD = Shape("PreserveMethod", "A way of preserving food, and what it costs a kg.", (
    Field("name", "str", _text("name")),
    Field("product", "str", _text("product")),
    Field("foods", STRS, _texts("foods")),
    Field("salt_kg_per_kg_product", "float", _real("salt_kg_per_kg_product", 0.0)),
    Field("kwh_per_kg_fresh", "float", _real("kwh_per_kg_fresh", 0.0)),
    Field("glass_kg_per_kg_product", "float", _real("glass_kg_per_kg_product", 0.0)),
    Field("h_per_kg_fresh", "float", _real("h_per_kg_fresh")),
    Field("max_kg_day", "float", _real("max_kg_day")),
))

STORAGE = Shape("Storage", "The preserved store, in days of calories, and what eats it.", (
    Field("preserved_days", "float", _real("preserved_days")),
    Field("preserve_surplus_days", "float", _real("preserve_surplus_days")),
    Field("cold_failure_multiplier", "float", _real("cold_failure_multiplier")),
    Field("vermin_loss_per_day", "float", _real("vermin_loss_per_day")),
    Field("cats_for_full_control", "float", _real("cats_for_full_control")),
    Field("methods", "tuple[PreserveMethod, ...]", _nested(METHOD, "methods")),
))

FREIGHT = Shape("Freight", "Porters: hours to carry a tonne 100 m of stair, and errands.", (
    Field("h_per_t_100m_up", "float", _real("h_per_t_100m_up")),
    Field("h_per_t_100m_down", "float", _real("h_per_t_100m_down")),
    Field("parcels_h_per_person_day", "float", _real("parcels_h_per_person_day")),
))

LABOR = Shape("LaborDepartment", "A labour department: triage priority, bands, night shift.", (
    Field("name", "str", _text("name")),
    Field("priority", "int", _count("priority")),
    Field("h_per_person_day", "float", _real("h_per_person_day", 0.0)),
    Field("bands", STRS, _texts("bands")),
    Field("night_share", "float", _real("night_share", 0.0)),
))

STAIR = Shape("Stair", "The stair at a change of shift: width, flow, and crowding.", (
    Field("width_m", "float", _real("stair_width_m")),
    Field("flow_per_min_m", "float", _real("stair_flow_per_min_m")),
    Field("shift_window_h", "float", _real("shift_window_h")),
    Field("crowd_alpha", "float", _real("crowd_alpha")),
    Field("crowd_beta", "float", _real("crowd_beta")),
))

SILO = Shape("Silo", (
    "Scalars from data/silo.toml that issue #138 cites: labour, the shops, incidents, power.\n\n"
    "    The diet's kcal is `DIET.kcal_per_person_day`; injury and fatal shares are in\n"
    "    `INJURY_TYPES`; stores, freight, and the stair have their own tables."
), (
    _scalar("shift_hours", "float", "labor", "shift_hours"),
    _scalar("days_per_week", "float", "labor", "days_per_week"),
    _scalar("parts_share", "float", "labor", "parts_share"),
    _scalar("maintenance_floor_share", "float", "labor", "maintenance_floor_share"),
    _scalar("apprentice_age", "float", "labor", "apprentice_age"),
    _scalar("apprentice_hours", "float", "labor", "apprentice_hours"),
    _scalar("farm_h_per_ha_day", "float", "labor.workload", "farm_h_per_ha_day"),
    _scalar("animal_h_per_t_feed", "float", "labor.workload", "animal_h_per_t_feed"),
    _scalar("parts_stock_days", "float", "materials", "parts_stock_days"),
    _scalar("soil_wear_per_harvest", "float", "farming", "soil_wear_per_harvest"),
    _scalar("rotation_restore", "float", "farming", "rotation_restore"),
    _scalar("rotation_n_fix_kg_per_ha", "float", "farming", "rotation_n_fix_kg_per_ha"),
    _scalar("incidents_per_year", "float", "storyteller", "incidents_per_year"),
    _scalar("rockfall_casualties", "int", "storyteller", "rockfall_casualties"),
    _scalar("fire_casualties", "int", "storyteller", "fire_casualties"),
    _scalar("generator_mw", "float", "power", "capacity_mw"),
    _scalar("domestic_w_per_person", "float", "power", "domestic_w_per_person"),
    _scalar("residential_m2_per_person", "float", "layout", "residential_m2_per_person"),
))

SHAPES = (CROP, FARM, SPECIES, PART, MATERIAL, TOOL, SYSTEM, ASSET, ROLE, DEPARTMENT,
          TRAINING, BAND, ITEM, FOOD, DIET, INJURY, BIOSECURITY, METHOD, STORAGE, FREIGHT,
          LABOR, STAIR, SILO)

# Every file read, in the order the tables appear in the module.
SOURCES = (
    "data/crops.toml",
    "data/species.toml",
    "data/catalog/parts.toml",
    "data/catalog/materials.toml",
    "data/catalog/tools.toml",
    "data/assets.toml",
    "data/stores.toml",
    "data/catalog/roles.toml",
    "data/catalog/levels.toml",
    "data/catalog/items.toml",
    "data/diet.toml",
    "data/silo.toml",
    "docs/design.md",
    "LICENSE",
)


@dataclass(frozen=True)
class Table:
    name: str
    type: str
    source: str
    value: object


def tables(root: Path) -> list[Table]:
    """Every table of the module, in source order."""
    toml = {path: load(root, path) for path in SOURCES if path.endswith(".toml")}
    crops, species = toml["data/crops.toml"], toml["data/species.toml"]
    roles, silo = toml["data/catalog/roles.toml"], toml["data/silo.toml"]

    def many(shape: Shape, rows: Iterable[Row]) -> tuple[Record, ...]:
        return tuple(shape.make(row) for row in rows)

    workers, anchor = measured_workers(root)
    stores = toml["data/stores.toml"]
    parts = {str(row["part"]): float(row["count"]) for row in stores["initial_parts"]}
    stock = {str(row["resource"]): float(row["kg"]) for row in stores["initial_stock"]}
    if (len(parts), len(stock)) != (len(stores["initial_parts"]), len(stores["initial_stock"])):
        raise ValueError("data/stores.toml names a part or resource twice")
    return [
        Table("CROPS", "tuple[Crop, ...]", "data/crops.toml [[crops]]",
              many(CROP, crops["crops"])),
        Table("FARMS", "tuple[Farm, ...]", "data/crops.toml [[farms]]",
              many(FARM, crops["farms"])),
        Table("SPECIES", "tuple[Species, ...]", "data/species.toml [[species]]",
              many(SPECIES, species["species"])),
        Table("PARTS", "tuple[Part, ...]", "data/catalog/parts.toml [[part]]",
              many(PART, toml["data/catalog/parts.toml"]["part"])),
        Table("MATERIALS", "tuple[Material, ...]", "data/catalog/materials.toml [[material]]",
              many(MATERIAL, toml["data/catalog/materials.toml"]["material"])),
        Table("TOOLS", "tuple[Tool, ...]", "data/catalog/tools.toml [[tool]]",
              many(TOOL, toml["data/catalog/tools.toml"]["tool"])),
        Table("SYSTEMS", "tuple[System, ...]", "data/catalog/tools.toml [[system]]",
              many(SYSTEM, toml["data/catalog/tools.toml"]["system"])),
        Table("ASSETS", "tuple[Asset, ...]", "data/assets.toml [[assets]]",
              many(ASSET, toml["data/assets.toml"]["assets"])),
        Table("INITIAL_STOCK", "dict[str, float]", "data/stores.toml [[initial_stock]], in kg",
              stock),
        Table("INITIAL_PARTS", "dict[str, float]", "data/stores.toml [[initial_parts]]", parts),
        Table("ROLES", "tuple[Department, ...]", "data/catalog/roles.toml [[department]]",
              many(DEPARTMENT, roles["department"])),
        Table("TRAINING", "Training", "data/catalog/roles.toml [training]",
              TRAINING.make(roles["training"])),
        Table("LEVELS", "tuple[Band, ...]", "data/catalog/levels.toml [[band]]",
              many(BAND, toml["data/catalog/levels.toml"]["band"])),
        Table("ITEMS", "tuple[Item, ...]", "data/catalog/items.toml [[item]]",
              many(ITEM, toml["data/catalog/items.toml"]["item"])),
        Table("DIET", "Diet", "data/diet.toml [diet]", DIET.make(toml["data/diet.toml"]["diet"])),
        Table("INJURY_TYPES", "tuple[InjuryType, ...]", "data/silo.toml [[injury.types]]",
              many(INJURY, silo["injury"]["types"])),
        Table("BIOSECURITY", "Biosecurity", "data/silo.toml [biosecurity]",
              BIOSECURITY.make(silo["biosecurity"])),
        Table("STORAGE", "Storage", "data/silo.toml [storage]", STORAGE.make(silo["storage"])),
        Table("FREIGHT", "Freight", "data/silo.toml [freight]", FREIGHT.make(silo["freight"])),
        Table("LABOR_DEPARTMENTS", "tuple[LaborDepartment, ...]",
              "data/silo.toml [labor] departments", many(LABOR, silo["labor"]["departments"])),
        Table("STAIR", "Stair", "data/silo.toml [layout], the stair_* and crowd_* keys",
              STAIR.make(silo["layout"])),
        Table("SILO", "Silo", "data/silo.toml, each field's key beside it in class Silo",
              SILO.make(silo)),
        Table("MEASURED_WORKERS", "dict[str, int]",
              f"{anchor}, measured over a ten-year baseline run; not in the TOML", workers),
    ]


# ---------------------------------------------------------------------------
# Writing Python


def quoted(text: str) -> str:
    """A double-quoted Python string, all ASCII: `ascii()` escapes, with \\x, \\u, or \\U."""
    body = ascii(text)[1:-1]
    if ascii(text)[0] == "'":  # ascii() chose single quotes: unescape them, escape doubles
        body = body.replace("\\'", "'").replace('"', '\\"')
    return f'"{body}"'


def literal(value: object) -> str:
    """One value as Python source on one line."""
    if isinstance(value, Record):
        args = ", ".join(
            f"{f.name}={literal(v)}" for f, v in zip(value.shape.fields, value.values, strict=True)
        )
        return f"{value.shape.name}({args})"
    if isinstance(value, tuple):
        inner = ", ".join(literal(v) for v in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{literal(k)}: {literal(v)}" for k, v in value.items()) + "}"
    if isinstance(value, str):
        return quoted(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{value!r} has no Python literal; SimSilo should not hold one")
    if isinstance(value, bool | int | float):
        return repr(value)
    raise TypeError(f"no literal for {type(value).__name__}")


def _words(text: str, room: int) -> list[str]:
    """Split a long string at spaces into pieces that fit, each keeping its space."""
    pieces: list[str] = []
    for word in text.split(" "):
        # The space a piece keeps when the next one starts counts against it.
        if pieces and len(literal(pieces[-1] + " " + word + " ")) <= room:
            pieces[-1] += " " + word
        else:
            if pieces:
                pieces[-1] += " "
            pieces.append(word)
    return pieces


def render(value: object, indent: int, lead: str = "", trail: str = "") -> list[str]:
    """Python source for a value, on one line if it fits and broken down if not."""
    pad = " " * indent
    line = f"{pad}{lead}{literal(value)}{trail}"
    if len(line) <= WIDTH:
        return [line]
    inner: list[str] = []
    if isinstance(value, Record):
        opening, closing = f"{value.shape.name}(", ")"
        for f, v in zip(value.shape.fields, value.values, strict=True):
            inner += render(v, indent + 4, f"{f.name}=", ",")
    elif isinstance(value, tuple):
        opening, closing = "(", ")"
        for v in value:
            inner += render(v, indent + 4, "", ",")
    elif isinstance(value, dict):
        opening, closing = "{", "}"
        for k, v in value.items():
            inner += render(v, indent + 4, f"{literal(k)}: ", ",")
    elif isinstance(value, str) and " " in value:
        opening, closing = "(", ")"
        inner = [f"{pad}    {literal(p)}" for p in _words(value, WIDTH - indent - 4)]
    else:
        raise ValueError(f"cannot fit within {WIDTH} columns: {line.strip()}")
    return [f"{pad}{lead}{opening}", *inner, f"{pad}{closing}{trail}"]


def dataclass_source(shape: Shape) -> list[str]:
    lines = ["@dataclass(frozen=True)", f"class {shape.name}:", f'    """{shape.doc}"""', ""]
    lines += [f"    {f.name}: {f.type}" + (f"  # {f.note}" if f.note else "") for f in shape.fields]
    return lines


def module(root: Path) -> str:
    """The whole of `data/silo/simsilo.py`, from a clone at the pinned commit."""
    commit = head_commit(root)
    if commit != PINNED:
        raise ValueError(f"{root} is at {commit}; this tool pins {PINNED}. "
                         "Move PINNED in a pull request of its own to re-import.")
    edited = dirty(root)
    if edited:
        raise ValueError(f"the clone is dirty: {', '.join(edited)}")
    notice = (root / "LICENSE").read_text().rstrip("\n").splitlines()
    out = [
        "# Generated by tools/simsilo_import.py; do not edit.",
        f"# From SimSilo at commit {commit}.",
        "#",
        "# SimSilo's data is copied here under its licence, which follows in full.",
        "#",
        *[f"# {line}".rstrip() for line in notice],
        '"""SimSilo\'s catalog: crops, herds, parts, plant, roles, levels, and stores.',
        "",
        "Plain literals copied from SimSilo's TOML by `tools/simsilo_import.py`, for the",
        "silo's version 3 economy (issue #138). Nothing here is behaviour. Each table",
        "names the SimSilo file it came from, relative to the clone. SimSilo's",
        "`data/names.toml` was never read.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from dataclasses import dataclass",
        "",
        f'COMMIT = "{commit}"',
        *render(SOURCES, 0, "SOURCES: tuple[str, ...] = "),
    ]
    for shape in SHAPES:
        out += ["", "", *dataclass_source(shape)]
    for table in tables(root):
        out += ["", "", f"# {table.source}"]
        out += render(table.value, 0, f"{table.name}: {table.type} = ")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("simsilo_dir", type=Path, help="a SimSilo clone at the pinned commit")
    parser.add_argument("--check", action="store_true",
                        help="write nothing; exit 1 if the module would change")
    parser.add_argument("--output", type=Path, default=OUTPUT, help=f"default {OUTPUT}")
    args = parser.parse_args(argv)
    try:
        source = module(args.simsilo_dir)
    except (OSError, ValueError, KeyError) as error:
        print(f"simsilo_import: {error}", file=sys.stderr)
        return 2
    current = args.output.read_text() if args.output.exists() else ""
    if args.check:
        if source != current:
            print(f"{args.output} is out of date with {args.simsilo_dir}", file=sys.stderr)
            return 1
        print(f"{args.output} matches SimSilo {PINNED[:8]}")
        return 0
    args.output.write_text(source)
    print(f"wrote {args.output}: {source.count(chr(10))} lines, {len(source.encode())} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
