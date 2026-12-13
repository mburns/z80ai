"""
The interview, on the device: `ASK <person> ABOUT THE NIGHT`, `ABOUT <the
victim>`, and `SHOW <thing> TO <person>`. `libinterview` is the reference.

    IV_WHOIS   TS_WHOBUF -> the person of the case it is, or NONE
    IV_NIGHT   ASK ... ABOUT THE NIGHT, said from the image
    IV_ABOUT   ASK ... ABOUT <name>, if they have a line about that name
    DO_SHOW    SHOW <thing> TO <door | name>
    IV_SAY     a row said, "You asked me that already" first if it was

`DO_ASK` resolves the door or the name and copies the household's title to
`TS_WHOBUF`, as it always has; `IV_WHOIS` finds the person of the case with
that title, and the two hooks answer from `IV_TAB` before the card is
asked. A world with no interview emits neither hook, so its `ASK` costs
what it did.

A row is a person, a question, the thing shown, a gate, a flag it sets and
its text - all image. What the overlay gains is `HEARD`, a byte a name: a
bit a question asked of them, so a second asking is answered "You asked
me that already" and the same answer.
"""

from __future__ import annotations

import buildwho
import libinterview
import libworld
from libez80 import EZ80Builder
from libworld import (
    ABOUT,
    CARRIED,
    MAX_WORD_LEN,
    NIGHT,
    NIGHT_WORD,
    NONE,
    SHOWN,
    TOPIC,
    World,
)

#: An `IV_TAB` row: who, question, thing, gate, sets, text.
ROW = 1 + 1 + 1 + 1 + 1 + 3
#: An `IV_PEOPLE` row: who, and their title.
PERSON = 1 + 3

MESSAGES: dict[str, str] = {
    "IV_AGAIN": libworld.ASKED_ALREADY,
    "IV_SHRUG": libworld.SHRUG,
    "IV_NOTMINE": libworld.NOT_MINE,
    "IV_SHOWWHO": libinterview.SHOW_WHOM,
    "IV_NOSHOW": libinterview.NO_DOORS,
}

assert buildwho.OUT_LEN >= libworld.NOTE_LEN, "an answer must fit WHO_OUT"


def emit_routines(b: EZ80Builder, world: World) -> None:
    """Everything above; `buildif.emit_world_routines` calls this."""
    _emit_show(b, world)
    _emit_whois(b, world)
    if world.interview:
        _emit_hooks(b)
        _emit_find(b)
        _emit_say(b)


def emit_tables(b: EZ80Builder, world: World) -> None:
    """`IV_PEOPLE`, `IV_TAB` and `IV_WORDS`, then each text once."""
    b.label("IV_PEOPLE")
    for who in world.interviewed():
        b.db(who)
        b.fixup_word(f"WHO_T{who}")
    b.db(NONE)
    texts: dict[str, int] = {}
    b.label("IV_TAB")
    for a in world.interview:
        b.db(a.who)
        b.db(a.ask)
        b.db(a.thing)
        b.db(a.gate)
        b.db(a.sets)
        b.fixup_word(f"IV_P{texts.setdefault(a.text, len(texts))}")
    b.db(NONE)
    for text, index in texts.items():
        b.label(f"IV_P{index}")
        b.ascii(text)
        b.db(0)
    b.label("IV_WORDS")
    for word, ask in ((NIGHT_WORD, NIGHT), *((w, TOPIC + k) for k, w in
                                              enumerate(world.interview_words))):
        b.db(len(word))
        b.ascii(word)
        b.db(ask)
    b.db(0)
    for label, text in MESSAGES.items():
        b.label(label)
        b.ascii(text)
        b.db(0)


def emit_ram(b: EZ80Builder) -> None:
    """Scratch: who is being asked, what, and the thing shown. `HEARD` is
    overlay and lives with it (`buildif._emit_ram`)."""
    for name in ("IV_WHO", "IV_ASK", "IV_THING"):
        b.label(name)
        b.db(NONE)
    b.label("IV_HL")
    b.d24(0)


def _emit_show(b: EZ80Builder, world: World) -> None:
    """DO_SHOW: the thing, carried; then the person, by the door word or by
    name, at their door; then their answer, or `NOT_MINE`. A turn, like
    `ASK`, whatever is said - except a tie asked back."""
    b.label("DO_SHOW")
    b.call("NOUNID")
    b.jp_c("BADNOUN")
    b.ld_mem_label_a("IV_THING")
    b.call("WHEREPTR")
    b.ld_a_hl()
    b.cp_n(CARRIED)
    b.jp_nz("TK_HAVENOT")
    b.ld_a_mem_label("W3LEN")
    b.or_a()
    b.ld_hl_label("IV_SHOWWHO")
    b.jp_z("SH_SAY")
    if not world.doors:
        b.ld_hl_label("IV_NOSHOW")
        b.jp("SH_SAY")
        b.label("SH_SAY")
        b.call("PRWRAP")
        b.call("PRNL")
        b.jp("TURN")
        return

    # DOORID and the refusal both read W2, so the person's word takes the
    # thing's place there: the thing is in IV_THING by now.
    b.ld_hl_label("W3")
    b.ld_de_label("W2")
    b.ld_bc_nn(MAX_WORD_LEN + 1)
    b.ldir()
    b.ld_a_mem_label("W3LEN")
    b.ld_mem_label_a("W2LEN")
    b.call("DOORID")
    b.jp_nc("SH_DOOR")
    b.ld_hl_label("ASK_NOBODY")
    b.ld_mem_label_hl("WHO_ELSE")
    b.ld_a_n(libworld.AFTER_THING)
    b.call("WHO_DOOR")
    b.jp_c("WHO_FAIL")
    b.call("DOORSUBJ")               # somebody has the key
    b.call("SH_EMPTY")
    b.ld_hl_mem_label("WHO_TITLE")   # and the name is who answers
    b.jp("SH_WHO")

    b.label("SH_DOOR")
    b.call("DOORSUBJ")
    b.call("SH_EMPTY")

    b.label("SH_WHO")                # HL: who answers, by title
    b.ld_de_label("TS_WHOBUF")
    b.call("COPYSTR")
    b.call("IV_WHOIS")
    b.cp_n(NONE)
    b.jp_z("SH_NOTMINE")
    if world.interview:
        b.ld_a_n(SHOWN)
        b.ld_mem_label_a("IV_ASK")
        b.call("IV_FIND")
        b.jp_c("SH_NOTMINE")
        b.call("IV_SAY")
        b.jp("TURN")

    b.label("SH_NOTMINE")
    b.ld_hl_label("IV_NOTMINE")
    b.label("SH_SAY")
    b.call("PRWRAP")
    b.call("PRNL")
    b.jp("TURN")

    # SH_EMPTY: HL a household's title or 0 -> back if there is one; an
    # empty flat says nobody answers and ends the turn.
    b.label("SH_EMPTY")
    b.ld_de_nn(0)
    b.or_a()
    b.sbc_hl_de()
    b.ret_nz()
    b.pop_hl()                       # the call, which is not coming back
    b.jp("ASK_NOANSWER")


def _emit_whois(b: EZ80Builder, world: World) -> None:
    """IV_WHOIS: TS_WHOBUF -> A and IV_WHO, the name with answers whose
    title it is, or NONE. `libinterview.interviewee`."""
    b.label("IV_WHOIS")
    if not world.interview:
        b.ld_a_n(NONE)
        b.ret()
        return
    b.ld_ix_label("IV_PEOPLE")
    b.label("IVW_LP")
    b.ld_a_ixd(0)
    b.cp_n(NONE)
    b.jp_z("IVW_END")
    b.ld_hl_ixd(1)
    b.ld_de_label("TS_WHOBUF")
    b.call("STREQ")
    b.ld_a_ixd(0)
    b.jp_z("IVW_END")
    b.ld_de_nn(PERSON)
    b.add_ix_de()
    b.jp("IVW_LP")
    b.label("IVW_END")
    b.ld_mem_label_a("IV_WHO")
    b.ret()


def _emit_hooks(b: EZ80Builder) -> None:
    """The two places `DO_ASK` asks the image first. Each returns carry
    clear when it has answered, and the caller ends the turn; carry set,
    with HL as it was, to go on as before."""
    # IV_NIGHT: W3 is NIGHT and IV_WHO has an answer to it.
    b.label("IV_NIGHT")
    b.ld_a_mem_label("IV_WHO")
    b.cp_n(NONE)
    b.jp_z("IV_NO")
    b.ld_hl_label("IV_WORDS")
    b.ld_de_label("W3")
    b.ld_a_mem_label("W3LEN")
    b.call("LOOKUP")
    b.ret_c()
    b.ld_mem_label_a("IV_ASK")
    b.ld_a_n(NONE)
    b.ld_mem_label_a("IV_THING")
    b.call("IV_FIND")
    b.ret_c()
    b.jp("IV_SAY")                   # which returns carry clear

    # IV_ABOUT: HL a title; IV_WHO's first open row about a name with that
    # title, from the first `ABOUT_NAMES` of `World.names`.
    b.label("IV_ABOUT")
    b.ld_mem_label_hl("IV_HL")
    b.ld_a_mem_label("IV_WHO")
    b.cp_n(NONE)
    b.jp_z("IVA_NO")
    b.ld_ix_label("IV_TAB")
    b.label("IVA_LP")
    b.ld_a_ixd(0)
    b.cp_n(NONE)
    b.jp_z("IVA_NO")
    b.ld_hl_label("IV_WHO")
    b.cp_hl()
    b.jp_nz("IVA_NEXT")
    b.ld_a_ixd(1)
    b.cp_n(ABOUT)
    b.jp_c("IVA_NEXT")
    b.cp_n(SHOWN)
    b.jp_nc("IVA_NEXT")
    b.call("IV_GATE")
    b.jp_z("IVA_NEXT")
    b.ld_a_ixd(1)
    b.sub_n(ABOUT)
    b.call("NB_TITLE")
    b.ld_de_mem_label("IV_HL")
    b.call("STREQ")
    b.jp_z("IV_SAY")
    b.label("IVA_NEXT")
    b.ld_de_nn(ROW)
    b.add_ix_de()
    b.jp("IVA_LP")
    b.label("IVA_NO")
    b.ld_hl_mem_label("IV_HL")
    b.label("IV_NO")
    b.scf()
    b.ret()


def _emit_find(b: EZ80Builder) -> None:
    """IV_FIND: IX the first open row for IV_WHO, IV_ASK and IV_THING, carry
    clear; carry set if there is none. IV_GATE: IX a row -> zero flag when
    its gate is shut."""
    b.label("IV_FIND")
    b.ld_ix_label("IV_TAB")
    b.label("IVF_LP")
    b.ld_a_ixd(0)
    b.cp_n(NONE)
    b.jp_z("IV_NO")
    for offset, label in ((0, "IV_WHO"), (1, "IV_ASK"), (2, "IV_THING")):
        b.ld_a_ixd(offset)
        b.ld_hl_label(label)
        b.cp_hl()
        b.jp_nz("IVF_NEXT")
    b.call("IV_GATE")
    b.jp_z("IVF_NEXT")
    b.or_a()
    b.ret()
    b.label("IVF_NEXT")
    b.ld_de_nn(ROW)
    b.add_ix_de()
    b.jp("IVF_LP")

    b.label("IV_GATE")
    b.ld_a_ixd(3)
    b.cp_n(NONE)
    b.jp_nz("NB_FLAG")
    b.or_a()                         # A is 255: open
    b.ret()


def _emit_say(b: EZ80Builder) -> None:
    """IV_SAY: IX a row -> said, `HEARD` marked for a question, its flag
    set; carry clear. Composed in `WHO_OUT`, so it wraps as one sentence."""
    b.label("IV_SAY")
    b.call("OB_RESET")
    b.ld_a_ixd(1)
    b.cp_n(SHOWN)
    b.jp_nc("IVS_TEXT")
    b.ld_b_a()
    b.ld_a_n(1)
    b.inc_b()
    b.jr("IVS_TEST")
    b.label("IVS_SHIFT")
    b.add_a_a()
    b.label("IVS_TEST")
    b.djnz("IVS_SHIFT")
    b.ld_c_a()                       # the question's bit
    b.ld_a_ixd(0)
    b.ld_hl_label("HEARD")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()
    b.ld_a_hl()
    b.ld_b_a()
    b.or_c()
    b.ld_hl_a()
    b.ld_a_b()
    b.and_c()
    b.jp_z("IVS_TEXT")
    b.ld_hl_label("IV_AGAIN")
    b.call("OB_STR")
    b.label("IVS_TEXT")
    b.ld_hl_ixd(5)
    b.call("OB_STR")
    b.ld_a_ixd(4)
    b.cp_n(NONE)
    b.jp_z("IVS_PRINT")
    b.ld_hl_label("FLAGS")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()
    b.ld_a_n(1)
    b.ld_hl_a()
    b.label("IVS_PRINT")
    b.call("OB_PRINT")
    b.or_a()
    b.ret()
