"""A lead the device writes: dwellings first (issue #169).

A dwelling's lead is its title and the section its floor lies in, so the card
stores a one-byte template id and the eZ80 writes the sentence when the
article is shown. What is held here is that nothing a player sees changes:
the device prints, byte for byte, what a card holding the whole sentence
prints, the index is the same index, and the Python reader agrees with both.
"""

from __future__ import annotations

import io
import os
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import buildwikibin
import libcompose
import libsearch
from libhost import AgonHost

SPEC = libcompose.Spec(18, (("Up Top", 1, 20), ("The Mids", 21, 120),
                            ("Down Deep", 121, 144)))

#: Floors either side of every section boundary, one- to three-digit.
DWELLINGS = [
    ("1 1200 A", "Up Top"), ("2 330 B", "Up Top"), ("20 600 C", "Up Top"),
    ("21 1200 A", "The Mids"), ("64 900 B", "The Mids"),
    ("120 1130 C", "The Mids"), ("121 100 A", "Down Deep"),
    ("144 1230 B", "Down Deep"),
]


def lead_of(title: str, zone: str) -> str:
    floor, _, ring = title.split()
    return (f"Apartment {title} is a dwelling on Level {floor} of Silo 18, "
            f"ring {ring}, in {zone}.")


CORPUS = [
    ("Telephone", "A telephone is a machine that carries speech over wires."),
    ("Amanda M. Wilson", "Amanda M. Wilson is a cook who works the first shift."),
    *[(title, lead_of(title, zone)) for title, zone in DWELLINGS],
]


@pytest.fixture(scope="module")
def cards(tmp_path_factory):
    """The same corpus twice: with whole leads, and with dwellings composed."""
    index = libsearch.build([t for t, _ in CORPUS], [lead for _, lead in CORPUS])
    out = {}
    for name, compose in (("whole", None), ("composed", SPEC)):
        folder = tmp_path_factory.mktemp(name)
        libsearch.write_index(index, folder / "WIKI.IDX")
        libsearch.write_text(index, folder / "WIKI.DAT", compose)
        out[name] = folder
    return index, out


def device(index, folder: Path, queries: list[str], compose) -> tuple[str, int]:
    builder = buildwikibin.build(index.num_docs, compose=compose)
    host = AgonHost(stdin=[*queries, "!"], files={
        "WIKI.IDX": (folder / "WIKI.IDX").read_bytes(),
        "WIKI.DAT": (folder / "WIKI.DAT").read_bytes()})
    out = host.run(builder.build(), max_cycles=2_000_000_000)
    return out, host.cpu.instructions


# --- the reference ---------------------------------------------------------------


def test_a_dwellings_lead_is_written_from_its_title_and_the_section_table():
    assert libcompose.render(SPEC, libcompose.DWELLING, "21 1200 A") == (
        "Apartment 21 1200 A is a dwelling on Level 21 of Silo 18, ring A, "
        "in The Mids.")


def test_a_lead_no_template_writes_is_not_replaced():
    assert libcompose.marker(SPEC, "21 1200 A", "A flat on level 21.") is None
    assert libcompose.marker(SPEC, "Telephone", "A machine.") is None


def test_a_floor_in_no_section_is_not_replaced_and_does_not_raise():
    assert libcompose.marker(SPEC, "300 1200 A", lead_of("300 1200 A", "Up Top")) is None


def test_a_real_lead_that_starts_with_a_template_byte_is_refused():
    with pytest.raises(ValueError, match="stands for a template"):
        libcompose.check_unambiguous(["fine", "\x01 not fine"])


def test_the_spec_survives_the_card():
    assert libcompose.read_trailer(io.BytesIO(b"packed text" + libcompose.trailer(SPEC))) == SPEC


def test_a_text_file_without_the_spec_reads_as_none():
    assert libcompose.read_trailer(io.BytesIO(b"packed text, ending in a NUL\x00")) is None


def test_the_trailer_starts_with_its_magic_and_version_one():
    assert libcompose.trailer(SPEC)[:5] == b"CMPS\x01"


def test_a_trailer_of_another_version_is_refused_with_a_clear_error():
    version_two = b"packed text" + b"CMPS\x02" + libcompose.trailer(SPEC)[5:]
    with pytest.raises(ValueError, match="version 2, and this reader only knows version 1"):
        libcompose.read_trailer(io.BytesIO(version_two))


def card_trailer(folder: Path) -> libcompose.Spec | None:
    with (folder / "WIKI.DAT").open("rb") as dat:
        return libcompose.read_trailer(dat)


def test_a_binary_built_for_another_silo_than_the_card_is_refused_naming_both(cards):
    _, folders = cards
    other_silo = libcompose.Spec(19, SPEC.sections)
    with pytest.raises(ValueError, match=r"silo=19.*silo=18"):
        libcompose.check_same_spec(other_silo, card_trailer(folders["composed"]))


def test_a_binary_built_without_compose_is_refused_for_a_card_that_composes(cards):
    _, folders = cards
    with pytest.raises(ValueError, match=r"compose spec None, but WIKI.DAT"):
        libcompose.check_same_spec(None, card_trailer(folders["composed"]))


def test_a_binary_and_card_with_the_same_spec_pass(cards):
    _, folders = cards
    libcompose.check_same_spec(SPEC, card_trailer(folders["composed"]))


# --- the card ----------------------------------------------------------------------


def test_the_index_is_the_same_whether_or_not_leads_are_composed(cards):
    _, folders = cards
    assert ((folders["whole"] / "WIKI.IDX").read_bytes()
            == (folders["composed"] / "WIKI.IDX").read_bytes())


def test_composing_leaves_the_text_smaller_and_every_article_the_same(cards):
    _, folders = cards
    whole = libsearch.CardSearch(folders["whole"] / "WIKI.IDX", folders["whole"] / "WIKI.DAT")
    composed = libsearch.CardSearch(folders["composed"] / "WIKI.IDX",
                                    folders["composed"] / "WIKI.DAT")
    try:
        assert [composed.article(d) for d in range(len(CORPUS))] == CORPUS
        assert composed.compose == SPEC
        assert whole.compose is None
    finally:
        whole.close()
        composed.close()
    assert ((folders["composed"] / "WIKI.DAT").stat().st_size
            < (folders["whole"] / "WIKI.DAT").stat().st_size)


# --- the device --------------------------------------------------------------------


@pytest.mark.parametrize("title, zone", DWELLINGS)
def test_the_device_prints_a_composed_dwelling_as_it_printed_a_stored_one(cards, title, zone):
    index, folders = cards
    stored, _ = device(index, folders["whole"], [title], None)
    written, _ = device(index, folders["composed"], [title], SPEC)
    assert written == stored
    assert lead_of(title, zone) in " ".join(written.split())


def test_the_device_prints_the_sentence_a_player_reads(cards):
    index, folders = cards
    out, _ = device(index, folders["composed"], ["21 1200 A"], SPEC)
    assert "Apartment 21 1200 A is a dwelling on Level 21 of Silo 18," in out
    assert "ring A, in The Mids." in " ".join(out.split())


def test_an_article_that_is_not_a_template_prints_as_before(cards):
    index, folders = cards
    stored, _ = device(index, folders["whole"], ["telephone"], None)
    written, _ = device(index, folders["composed"], ["telephone"], SPEC)
    assert written == stored
    assert "A telephone is a machine" in written


# --- the silo --------------------------------------------------------------------


V3_DB = Path(os.environ.get("SILO_V3_DB", Path(__file__).resolve().parent.parent
                            / "data" / "silo-v3.db"))
V1_DB = Path(__file__).resolve().parent.parent / "data" / "silo.db"


def _dwelling_leads(db_path: Path) -> list[tuple[str, str]]:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return db.execute(
            "SELECT a.title, a.lead FROM article a JOIN entity_type t "
            "ON t.entity = a.title WHERE t.kind = 'apartment'").fetchall()
    finally:
        db.close()


@pytest.mark.parametrize("db_path, count", [(V1_DB, 2088), (V3_DB, 4680)])
def test_every_dwelling_the_silo_generates_is_composed_exactly(db_path, count):
    """Needs a generated corpus: `data/silo/generate.py` for the first and
    `--demography 3` (not in git) for the second, or `SILO_V3_DB`."""
    if not db_path.exists():
        pytest.skip(f"no database at {db_path}")
    import generate

    spec = generate.compose_spec()
    rows = _dwelling_leads(db_path)
    assert len(rows) == count
    assert all(libcompose.marker(spec, title, lead) == "\x01" for title, lead in rows)
