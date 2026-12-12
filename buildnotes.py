"""
`NOTES` and `SUSPECTS`: the casebook, on the device. `World.notes` and
`World.suspects` are the reference.

    NB_VERB      the two verbs, neither a turn; NOTES lists every row held
    NB_SUSPECTS  a line a suspect: motive, first alibi held, records held
    NB_FLAG      whether a flag is set
    NB_TITLE     a `WHO_NAMES` row's title

Nothing here is stored per game. A row is a person, a kind, the flag that
shows it and its text, all image; whether it shows is read off `FLAGS`,
which the overlay already keeps, so the notebook adds no byte to a save
and can only ever say what the documents the player picked up said.

A line is composed in `buildwho`'s buffer and printed with `PRWRAP`, so
it breaks between words like any other sentence the game says.
"""

from __future__ import annotations

import buildwho
import libworld
from libez80 import EZ80Builder
from libworld import ALIBI, MOTIVE, NONE, RECORD, World

#: A `NB_TAB` row: who, kind, the flag that shows it, its text, and a
#: motive's few words.
ROW = 1 + 1 + 1 + 3 + 3

MESSAGES: dict[str, str] = {
    "NB_EMPTY": libworld.NOTES_EMPTY,
    "NB_UNKNOWN": libworld.SUSPECTS_UNKNOWN,
    "NB_NONE": libworld.NONE_HELD,
    "NB_DASH": "- ",
    "NB_DOT": ".",
    "NB_COLON": ":",
    "NB_MOTIVE": ": motive ",
    "NB_ALIBI": "; alibi ",
    "NB_RECORDS": "; records about them held: ",
}

assert buildwho.ROW == 11, "NB_TITLE multiplies by eleven"
assert buildwho.OUT_LEN >= libworld.NOTE_LEN, "a note must fit WHO_OUT"
assert libworld.MAX_RECORDS <= 9, "SUSPECTS prints the count as one digit"
assert libworld.World.suspect_line("T", "M", "A", 0) == (
    "T" + MESSAGES["NB_MOTIVE"] + "M" + MESSAGES["NB_ALIBI"] + "A"
    + MESSAGES["NB_RECORDS"] + "0" + MESSAGES["NB_DOT"]), "SUSPECTS's words drifted"


def emit_routines(b: EZ80Builder, v_suspects: int) -> None:
    """Everything above. `buildif.emit_world_routines` calls this; the
    dispatcher jumps to `NB_VERB` with A a verb id past `GO`."""
    _emit_notes(b, v_suspects)
    _emit_suspects(b)
    _emit_helpers(b)


def emit_tables(b: EZ80Builder, world: World) -> None:
    """`NB_KNOWN`, then `NB_TAB`, a row a note and `NONE` after the last,
    then each text once."""
    b.label("NB_KNOWN")
    b.db(NONE if world.known_by is None else world.known_by)
    texts: dict[str, int] = {}
    for note in world.casebook:
        for text in (note.text, note.short):
            if text is not None:
                texts.setdefault(text, len(texts))
    b.label("NB_TAB")
    for note in world.casebook:
        b.db(note.who)
        b.db(note.kind)
        b.db(note.seen)
        b.fixup_word(f"NB_P{texts[note.text]}")
        if note.short is None:
            b.d24(0)
        else:
            b.fixup_word(f"NB_P{texts[note.short]}")
    b.db(NONE)
    for text, index in texts.items():
        b.label(f"NB_P{index}")
        b.ascii(text)
        b.db(0)
    for label, text in MESSAGES.items():
        b.label(label)
        b.ascii(text)
        b.db(0)


def emit_ram(b: EZ80Builder) -> None:
    """Scratch: whose heading was printed last, whose line is being
    composed, and what was found for them."""
    for name in ("NB_LAST", "NB_WHO", "NB_COUNT", "NB_HAVE"):
        b.label(name)
        b.db(0)
    b.label("NB_APTR")
    b.d24(0)


def _next_row(b: EZ80Builder, index: str, loop: str) -> None:
    b.ld_de_nn(ROW)
    if index == "ix":
        b.add_ix_de()
    else:
        b.add_iy_de()
    b.jp(loop)


def _emit_notes(b: EZ80Builder, v_suspects: int) -> None:
    """NB_VERB: A the verb. `NOTES`: every row whose flag is set, a line
    each, and the person's title above the first of theirs - the rows are
    grouped by person (`World.check`), so a heading is printed when `who`
    changes. Then the empty notebook if nothing was. Not a turn."""
    b.label("NB_VERB")
    b.cp_n(v_suspects)
    b.jp_z("NB_SUSPECTS")
    b.ld_a_n(NONE)
    b.ld_mem_label_a("NB_LAST")
    b.ld_ix_label("NB_TAB")

    b.label("NBN_LP")
    b.ld_a_ixd(0)
    b.cp_n(NONE)
    b.jp_z("NBN_END")
    b.ld_a_ixd(2)
    b.call("NB_FLAG")
    b.jp_z("NBN_NEXT")
    b.ld_a_ixd(0)
    b.ld_hl_label("NB_LAST")
    b.cp_hl()
    b.jp_z("NBN_LINE")
    b.ld_hl_a()
    b.call("OB_RESET")
    b.ld_a_ixd(0)
    b.call("NB_TITLE")
    b.call("OB_STR")
    b.ld_hl_label("NB_COLON")
    b.call("OB_STR")
    b.call("OB_PRINT")
    b.label("NBN_LINE")
    b.call("OB_RESET")
    b.ld_hl_label("NB_DASH")
    b.call("OB_STR")
    b.ld_hl_ixd(3)
    b.call("OB_STR")
    b.ld_hl_label("NB_DOT")
    b.call("OB_STR")
    b.call("OB_PRINT")
    b.label("NBN_NEXT")
    _next_row(b, "ix", "NBN_LP")

    b.label("NBN_END")
    b.ld_a_mem_label("NB_LAST")
    b.cp_n(NONE)
    b.jp_nz("NOTURN")
    b.ld_hl_label("NB_EMPTY")
    b.label("NB_SAY")
    b.call("PRWRAP")
    b.call("PRNL")
    b.jp("NOTURN")


def _emit_suspects(b: EZ80Builder) -> None:
    """NB_SUSPECTS: nobody until the circle is known; then, for every
    motive row, one line in one shape - the motive's few words if held,
    the first alibi held, and how many records held name them. IX walks
    the motives and IY that person's rows. Not a turn."""
    b.label("NB_SUSPECTS")
    b.ld_a_mem_label("NB_KNOWN")
    b.cp_n(NONE)
    b.jp_z("NB_UNKNOWNS")
    b.call("NB_FLAG")
    b.jp_z("NB_UNKNOWNS")
    b.push_iy()
    b.ld_ix_label("NB_TAB")

    b.label("NBS_LP")
    b.ld_a_ixd(0)
    b.cp_n(NONE)
    b.jp_z("NBS_END")
    b.ld_a_ixd(1)
    b.cp_n(MOTIVE)
    b.jp_nz("NBS_NEXT")
    b.call("OB_RESET")
    b.ld_a_ixd(0)
    b.ld_mem_label_a("NB_WHO")
    b.call("NB_TITLE")
    b.call("OB_STR")
    b.ld_hl_label("NB_MOTIVE")
    b.call("OB_STR")
    b.ld_a_ixd(2)
    b.call("NB_FLAG")
    b.ld_hl_label("NB_NONE")
    b.jp_z("NBS_MOTIVE")
    b.ld_hl_ixd(6)
    b.label("NBS_MOTIVE")
    b.call("OB_STR")
    b.ld_hl_label("NB_ALIBI")
    b.call("OB_STR")

    b.xor_a()
    b.ld_mem_label_a("NB_COUNT")
    b.ld_mem_label_a("NB_HAVE")
    b.ld_hl_label("NB_NONE")
    b.ld_mem_label_hl("NB_APTR")
    b.ld_iy_label("NB_TAB")
    b.label("NBA_LP")
    b.ld_a_iyd(0)
    b.cp_n(NONE)
    b.jp_z("NBA_END")
    b.ld_hl_label("NB_WHO")
    b.cp_hl()
    b.jp_nz("NBA_NEXT")
    b.ld_a_iyd(2)
    b.call("NB_FLAG")
    b.jp_z("NBA_NEXT")
    b.ld_a_iyd(1)
    b.cp_n(RECORD)
    b.jp_nz("NBA_ALIBI")
    b.ld_a_mem_label("NB_COUNT")
    b.inc_a()
    b.ld_mem_label_a("NB_COUNT")
    b.jp("NBA_NEXT")
    b.label("NBA_ALIBI")
    b.cp_n(ALIBI)
    b.jp_nz("NBA_NEXT")
    b.ld_a_mem_label("NB_HAVE")
    b.or_a()
    b.jp_nz("NBA_NEXT")              # the first alibi held is the one said
    b.inc_a()
    b.ld_mem_label_a("NB_HAVE")
    b.ld_hl_iyd(3)
    b.ld_mem_label_hl("NB_APTR")
    b.label("NBA_NEXT")
    _next_row(b, "iy", "NBA_LP")

    b.label("NBA_END")
    b.ld_hl_mem_label("NB_APTR")
    b.call("OB_STR")
    b.ld_hl_label("NB_RECORDS")
    b.call("OB_STR")
    b.ld_a_mem_label("NB_COUNT")
    b.add_a_n(ord("0"))
    b.call("OB_PUT")
    b.ld_hl_label("NB_DOT")
    b.call("OB_STR")
    b.call("OB_PRINT")
    b.label("NBS_NEXT")
    _next_row(b, "ix", "NBS_LP")

    b.label("NBS_END")
    b.pop_iy()
    b.jp("NOTURN")

    b.label("NB_UNKNOWNS")
    b.ld_hl_label("NB_UNKNOWN")
    b.jp("NB_SAY")


def _emit_helpers(b: EZ80Builder) -> None:
    # NB_FLAG: A a flag -> A its byte in FLAGS, zero flag set when clear.
    b.label("NB_FLAG")
    b.ld_hl_label("FLAGS")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()
    b.ld_a_hl()
    b.or_a()
    b.ret()

    # NB_TITLE: A a name -> HL its title, off its `WHO_NAMES` row, eleven
    # bytes a row (2, 4, 5, 10, 11).
    b.label("NB_TITLE")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.push_hl()
    b.pop_de()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_de()
    b.add_hl_hl()
    b.add_hl_de()
    b.ld_de_label("WHO_NAMES")
    b.add_hl_de()
    b.jp("LDPTR")
