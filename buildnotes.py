"""
`NOTES` and `SUSPECTS`: the casebook, on the device. `World.notes` and
`World.suspects` are the reference.

    NB_VERB   the two verbs, neither a turn
    NB_SHOW   the casebook rows one listing shows, under their people
    NB_FLAG   whether a flag is set

Nothing here is stored per game. A row is a person, the flags that show
it and its text, all image; whether it shows is read off `FLAGS`, which
the overlay already keeps, so the notebook adds no byte to a save and
can only ever say what the documents the player picked up said.

A line is composed in `buildwho`'s buffer and printed with `PRWRAP`, so
it breaks between words like any other sentence the game says.
"""

from __future__ import annotations

import buildwho
import libworld
from libez80 import EZ80Builder
from libworld import IN_NOTES, IN_SUSPECTS, NONE, World

#: A `NB_TAB` row: who, kind, the flag that shows it, the flag it also
#: needs, the flag that hides it, its text, and its other half.
ROW = 1 + 1 + 1 + 1 + 1 + 3 + 3
#: In a row's kind byte beside the listings: the row has an other half.
HAS_THEN = 0x80

MESSAGES: dict[str, str] = {
    "NB_EMPTY": libworld.NOTES_EMPTY,
    "NB_UNKNOWN": libworld.SUSPECTS_UNKNOWN,
    "NB_DASH": "- ",
    "NB_BAR": " | ",
    "NB_COLON": ":",
}

assert buildwho.ROW == 11, "NB_TITLE multiplies by eleven"
assert buildwho.OUT_LEN >= libworld.NOTE_LEN, "a note must fit WHO_OUT"


def emit_routines(b: EZ80Builder, v_suspects: int) -> None:
    """Everything above. `buildif.emit_world_routines` calls this; the
    dispatcher jumps to `NB_VERB` with A a verb id past `GO`."""
    _emit_verb(b, v_suspects)
    _emit_show(b)


def emit_tables(b: EZ80Builder, world: World) -> None:
    """`NB_KNOWN`, then `NB_TAB`, a row a note and `NONE` after the last,
    then each text once."""
    b.label("NB_KNOWN")
    b.db(NONE if world.known_by is None else world.known_by)
    texts: dict[str, int] = {}
    for note in world.casebook:
        for text in (note.text, note.then):
            if text is not None:
                texts.setdefault(text, len(texts))
    b.label("NB_TAB")
    for note in world.casebook:
        b.db(note.who)
        b.db(note.views | (0 if note.then is None else HAS_THEN))
        b.db(note.seen)
        b.db(note.also)
        b.db(note.unless)
        b.fixup_word(f"NB_P{texts[note.text]}")
        if note.then is None:
            b.d24(0)
        else:
            b.fixup_word(f"NB_P{texts[note.then]}")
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
    """Scratch: which listing, and whose heading was printed last."""
    for name in ("NB_VIEW", "NB_LAST"):
        b.label(name)
        b.db(0)


def _emit_verb(b: EZ80Builder, v_suspects: int) -> None:
    """NB_VERB: A the verb. `NOTES` lists or says the notebook is empty;
    `SUSPECTS` lists once the circle is known and says so until then.
    Both come back through `NOTURN`: reading a notebook is not a turn."""
    b.label("NB_VERB")
    b.cp_n(v_suspects)
    b.jp_z("NB_SUSPECTS")
    b.ld_a_n(IN_NOTES)
    b.call("NB_SHOW")
    b.ld_a_mem_label("NB_LAST")
    b.cp_n(NONE)
    b.jp_nz("NOTURN")
    b.ld_hl_label("NB_EMPTY")
    b.jp("NB_SAY")

    b.label("NB_SUSPECTS")
    b.ld_a_mem_label("NB_KNOWN")
    b.cp_n(NONE)
    b.jp_z("NB_UNKNOWNS")
    b.call("NB_FLAG")
    b.jp_z("NB_UNKNOWNS")
    b.ld_a_n(IN_SUSPECTS)
    b.call("NB_SHOW")
    b.jp("NOTURN")

    b.label("NB_UNKNOWNS")
    b.ld_hl_label("NB_UNKNOWN")
    b.label("NB_SAY")
    b.call("PRWRAP")
    b.call("PRNL")
    b.jp("NOTURN")

    # NB_FLAG: A a flag -> A its byte in FLAGS, zero flag set when clear.
    b.label("NB_FLAG")
    b.ld_hl_label("FLAGS")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()
    b.ld_a_hl()
    b.or_a()
    b.ret()


def _emit_show(b: EZ80Builder) -> None:
    """NB_SHOW: A a listing. Every row in it whose flags say it shows, a
    line each, and the person's title above the first of theirs. The rows
    are grouped by person (`World.check` holds them to it), so a heading
    is printed when `who` changes. NB_LAST is left `NONE` if nothing was."""
    b.label("NB_SHOW")
    b.ld_mem_label_a("NB_VIEW")
    b.ld_a_n(NONE)
    b.ld_mem_label_a("NB_LAST")
    b.ld_ix_label("NB_TAB")

    b.label("NBS_LP")
    b.ld_a_ixd(0)
    b.cp_n(NONE)
    b.ret_z()
    b.ld_a_ixd(1)
    b.ld_hl_label("NB_VIEW")
    b.and_hl()
    b.jp_z("NBS_NEXT")
    b.ld_a_ixd(2)
    b.call("NB_FLAG")
    b.jp_z("NBS_NEXT")
    b.ld_a_ixd(3)
    b.cp_n(NONE)
    b.jp_z("NBS_UNLESS")
    b.call("NB_FLAG")
    b.jp_z("NBS_NEXT")
    b.label("NBS_UNLESS")
    b.ld_a_ixd(4)
    b.cp_n(NONE)
    b.jp_z("NBS_SHOWN")
    b.call("NB_FLAG")
    b.jp_nz("NBS_NEXT")

    b.label("NBS_SHOWN")
    b.ld_a_ixd(0)
    b.ld_hl_label("NB_LAST")
    b.cp_hl()
    b.jp_z("NBS_LINE")
    b.ld_hl_a()
    # The heading: the title off the person's `WHO_NAMES` row, eleven
    # bytes a row (2, 4, 5, 10, 11).
    b.call("OB_RESET")
    b.ld_a_ixd(0)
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
    b.call("LDPTR")
    b.call("OB_STR")
    b.ld_hl_label("NB_COLON")
    b.call("OB_STR")
    b.call("OB_PRINT")

    b.label("NBS_LINE")
    b.call("OB_RESET")
    b.ld_hl_label("NB_DASH")
    b.call("OB_STR")
    b.ld_hl_ixd(5)
    b.call("OB_STR")
    b.ld_a_ixd(1)
    b.and_n(HAS_THEN)
    b.jp_z("NBS_PRINT")
    b.ld_hl_label("NB_BAR")
    b.call("OB_STR")
    b.ld_hl_ixd(8)
    b.call("OB_STR")
    b.label("NBS_PRINT")
    b.call("OB_PRINT")

    b.label("NBS_NEXT")
    b.ld_de_nn(ROW)
    b.add_ix_de()
    b.jp("NBS_LP")
