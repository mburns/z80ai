"""
Tab, `?`, "Did you mean" and `HELP <verb>`, on the device. `libcomplete` is
the reference, and `tests/test_complete.py` holds this to it.

    CP_COMPLETE  the Tab key, called by `READ_INPUT`
    CP_PARSE     the words typed -> the sources that apply and the phrase begun
    CP_NEXT      the next candidate of those sources, in CP_CAND
    CP_SCAN      every candidate the phrase begins: counted, or listed
    CP_FILL      what they share, past the phrase, onto the line
    DO_WHAT      `?` and `WHAT`: what is here, by section
    CP_DYM       the verb nearest an unknown word, within a letter or two
    DO_HELP      `HELP`, and `HELP <verb>`

## A source is a walk over a table that was already there

Nothing here is a list of its own. The doors are `DOORTAB`'s word table, a
household is `DOORSUBJ`, a name is a `WHO_NAMES` row held to `WHO_KNOWN`, a place
is a `ROOMS` row, and a thing is a `THINGS` row whose `WHERE` byte says it is
carried or here. A source yields one candidate a call into `CP_CAND` and keeps
its place in `CP_IDX` and `CP_PTR`; `CP_NEXT` moves on to the next source of the
verb's list when one runs dry. So the one rule that makes completion fair - a
name is offered only when `WHO_KNOWN` says so - is the rule `KNOCK <surname>`
already answers to, and is in one place.

## Bytes

`READ_INPUT` is `libagonio`'s and calls `CP_COMPLETE` on a Tab only in a build
that asks for it. Nothing here is overlay: a saved game is the bytes it was.
"""

from __future__ import annotations

import libcomplete
import libworld
from buildwho import ROW as NAME_ROW
from libagon import MOS_OUTCHAR
from libcomplete import (
    CAND_MAX,
    DOC,
    DOORW,
    HERE,
    HOUSE,
    LINE_MAX,
    LIST_MAX,
    LIST_WIDTH,
    NAMES,
    NIGHT,
    PEOPLE,
    PLACE,
    ROLE,
    TOPIC,
    VERB,
)
from libez80 import EZ80Builder
from libworld import CARRIED, World

#: The words the device prints around what it finds.
MESSAGES: dict[str, str] = {
    "CPM_DYM1": "Did you mean ",
    "CPM_DYM2": "?\r\n",
    "CPM_NIGHT": libworld.NIGHT_WORD,
    "CPM_MORE": libcomplete.MORE,
    "CPM_HINT": libcomplete.WHAT_HINT,
    **{f"CPM_SEC{i}": label for i, (label, _) in enumerate(libcomplete.SECTIONS)},
}

#: What `CP_W` has room for: the longest word a table holds, and one more. A
#: longer word is kept as thirteen letters, which fits no table.
WORD_LEN = libworld.MAX_WORD_LEN + 2

#: Bytes between the three rows of the edit-distance table, which hold a verb's
#: letters and one over (`MAX_WORD_LEN` is twelve).
DY_STRIDE = 16

#: A room row's stride: name pointer, description pointer, an exit a direction.
_ROOM_ROW = 3 + 3 + len(libworld.DIRECTIONS)


def _word_table(b: EZ80Builder, label: str, words: list[tuple[str, int]]) -> None:
    """`buildif._emit_word_table`'s shape: length, bytes, id, and a zero length."""
    b.label(label)
    for word, ident in words:
        b.db(len(word))
        b.ascii(word)
        b.db(ident)
    b.db(0)


def emit_tables(b: EZ80Builder, world: World, verb_words: set[str]) -> None:
    """The contexts, the verbs offered, the help, and the words around them."""
    rows = libcomplete.contexts(world, verb_words)
    _word_table(b, "CP_CTXW", [(w, i) for i, (words, _, _) in enumerate(rows) for w in words])
    _word_table(b, "CP_SEPW", [(w, 1) for w in libcomplete.SEPARATORS])
    b.label("CP_CTXL")
    for i in range(len(rows)):
        b.fixup_word(f"CPL_{i}_0")
        b.fixup_word(f"CPL_{i}_1")
    for i, (_, before, after) in enumerate(rows):
        for stage, sources in enumerate((before, after)):
            b.label(f"CPL_{i}_{stage}")
            b.db(*sources, libcomplete.END)
    b.label("CPL_VERB")
    b.db(VERB, libcomplete.END)
    for i, (_, sources) in enumerate(libcomplete.SECTIONS):
        b.label(f"CPL_SEC{i}")
        b.db(*(s for s in sources if libcomplete.usable(world, s)), libcomplete.END)

    if libcomplete.usable(world, TOPIC):
        _word_table(b, "CP_TOPW", [(w, i) for i, w in enumerate(world.interview_words)])

    b.label("CP_VERBS")
    for verb in libcomplete.verbs(verb_words):
        b.ascii(verb)
        b.db(0)
    b.db(0)

    topics = libcomplete.help_topics(world, verb_words)
    _word_table(b, "CP_HELPW", [(w, i) for i, (words, _) in enumerate(topics) for w in words])
    b.label("CP_HELPT")
    for i in range(len(topics)):
        b.fixup_word(f"CP_HELP{i}")
    for i, (_, text) in enumerate(topics):
        b.label(f"CP_HELP{i}")
        b.ascii(text)
        b.db(0)

    for label, text in MESSAGES.items():
        b.label(label)
        b.ascii(text)
        b.db(0)


def emit_ram(b: EZ80Builder) -> None:
    """Scratch, none of it overlay. `CP_LAST` is the line sent last: a console
    reads up to 120 characters, so it holds that many."""
    for name in ("CP_AGAIN", "CP_WAS", "CP_LASTLEN", "CP_PLEN", "CP_SRC", "CP_IDX",
                 "CP_COUNT", "CP_CLEN", "CP_LISTMODE", "CP_COL", "CP_SHOWN", "CP_MORE",
                 "CP_FIRST", "CP_ILEN", "CP_WANT", "CP_ROOM", "CP_N", "CP_CTX",
                 "CP_STAGE", "CP_WB", "CP_WL", "CP_HASD", "CP_T", "CP_LOWER",
                 "DY_M", "DY_I", "DY_LIM", "DY_BEST", "DY_CH", "DY_A2"):
        b.label(name)
        b.db(0)
    for name in ("CP_PP", "CP_LISTP", "CP_LP", "CP_PTR", "CP_DW", "CP_SAVE",
                 "CP_LABEL", "DY_C", "DY_WP", "DY_PTR", "DY_BESTP"):
        b.label(name)
        b.d24(0)
    b.label("CP_LAST")
    b.ds(121)
    b.label("CP_CAND")
    b.ds(CAND_MAX + 1)
    b.label("CP_COMMON")
    b.ds(CAND_MAX + 1)
    b.label("CP_W")
    b.ds(WORD_LEN)
    b.label("DY_ROW")
    b.ds(3 * DY_STRIDE)


def emit_routines(b: EZ80Builder, world: World) -> None:
    """Every routine above. `buildif.emit_world_routines` calls this."""
    _emit_complete(b)
    _emit_parse(b)
    _emit_scan(b)
    _emit_sources(b, world)
    _emit_fill(b)
    _emit_list(b)
    _emit_what(b)
    _emit_dym(b)
    _emit_help(b)


def _emit_complete(b: EZ80Builder) -> None:
    """CP_COMPLETE: a Tab. The previous key's `CP_AGAIN` is read first and
    cleared, so a Tab that finds nothing leaves the next one a first."""
    b.label("CP_COMPLETE")
    b.ld_a_mem_label("ATTERM")
    b.or_a()
    b.ret_nz()                       # at the screen: the archive's words, not the world's
    b.ld_a_mem_label("CP_AGAIN")
    b.ld_mem_label_a("CP_WAS")
    b.xor_a()
    b.ld_mem_label_a("CP_AGAIN")
    b.call("CP_PARSE")
    b.ret_c()
    b.xor_a()
    b.ld_mem_label_a("CP_LISTMODE")
    b.call("CP_SCAN")
    b.ld_a_mem_label("CP_COUNT")
    b.or_a()
    b.ret_z()
    b.call("CP_FILL")
    b.ld_a_mem_label("CP_COUNT")
    b.cp_n(1)
    b.ret_z()                        # one match: filled, and that is all
    b.ld_a_n(1)
    b.ld_mem_label_a("CP_AGAIN")
    b.ld_a_mem_label("CP_WAS")
    b.or_a()
    b.ret_z()                        # a first Tab on several: the prefix, no list
    b.call("PRNL")
    b.call("CP_LRESET")
    b.ld_a_n(1)
    b.ld_mem_label_a("CP_LISTMODE")
    b.call("CP_SCAN")
    b.call("CP_MOREITEM")
    # The line as it was: the list is printed below it and the prompt returns.
    b.call("PRNL")
    b.ld_hl_label("WPROMPT")
    b.call("PRSTR")
    b.ld_a_mem_label("INPLEN")
    b.ld_hl_label("INPBUF")
    b.jp("PRWORD")


def _emit_parse(b: EZ80Builder) -> None:
    """CP_PARSE: INPBUF -> CP_LISTP (the sources) and CP_PP/CP_PLEN (the phrase
    begun), carry set when the verb takes nothing. `libcomplete.parse`.

    HL and B walk the line the way `WHO_PHRASE` does: HL is the place, B the
    bytes left, so the phrase's length is B where it begins.
    """
    b.label("CP_PARSE")
    b.ld_a_mem_label("INPLEN")
    b.ld_b_a()
    b.ld_hl_label("INPBUF")
    b.call("WP_SKIPSP")
    b.call("CP_SETP")
    b.call("CP_WORD")
    b.ld_a_b()
    b.or_a()
    b.jr_nz("CPP_VERB")
    b.ld_hl_label("CPL_VERB")        # still on the verb: complete the verb
    b.ld_mem_label_hl("CP_LISTP")
    b.or_a()
    b.ret()

    b.label("CPP_VERB")
    b.push_hl()
    b.push_bc()
    b.ld_hl_label("CP_CTXW")
    b.ld_de_label("CP_W")
    b.ld_a_mem_label("CP_WL")
    b.call("LOOKUP")
    b.pop_bc()
    b.pop_hl()
    b.ret_c()                        # a verb that takes nothing
    b.ld_mem_label_a("CP_CTX")
    b.xor_a()
    b.ld_mem_label_a("CP_STAGE")
    b.call("WP_SKIPSP")
    b.call("CP_SETP")

    b.label("CPP_LP")
    b.call("WP_SKIPSP")
    b.ld_a_b()
    b.ld_mem_label_a("CP_WB")        # the bytes left where this word begins
    b.call("CP_WORD")
    b.ld_a_b()
    b.or_a()
    b.jr_z("CPP_DONE")               # it runs to the end: the word begun
    b.push_hl()
    b.push_bc()
    b.ld_hl_label("CP_SEPW")
    b.ld_de_label("CP_W")
    b.ld_a_mem_label("CP_WL")
    b.call("LOOKUP")
    b.pop_bc()
    b.pop_hl()
    b.jr_c("CPP_NOSEP")
    b.ld_a_n(1)
    b.ld_mem_label_a("CP_STAGE")
    b.call("WP_SKIPSP")
    b.call("CP_SETP")
    b.jr("CPP_LP")

    # Noise with nothing of the phrase before it is stepped over, so `ASK THE
    # MORRIS` begins at MORRIS; anywhere else it is part of what was typed.
    b.label("CPP_NOSEP")
    b.push_hl()
    b.push_bc()
    b.ld_hl_label("NOISE")
    b.ld_de_label("CP_W")
    b.ld_a_mem_label("CP_WL")
    b.call("LOOKUP")
    b.pop_bc()
    b.pop_hl()
    b.jr_c("CPP_LP")
    b.ld_a_mem_label("CP_WB")
    b.ld_e_a()
    b.ld_a_mem_label("CP_PLEN")
    b.sub_e()
    b.jr_nz("CPP_LP")                # something of the phrase is before it
    b.call("WP_SKIPSP")
    b.call("CP_SETP")
    b.jr("CPP_LP")

    # The sources: this verb's row of `CP_CTXL`, the second list past a separator.
    b.label("CPP_DONE")
    b.ld_a_mem_label("CP_CTX")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.add_hl_hl()
    b.push_hl()
    b.pop_de()
    b.add_hl_hl()
    b.add_hl_de()                    # x6
    b.ld_a_mem_label("CP_STAGE")
    b.or_a()
    b.jr_z("CPP_ROW")
    b.ld_de_nn(3)
    b.add_hl_de()
    b.label("CPP_ROW")
    b.ld_de_label("CP_CTXL")
    b.add_hl_de()
    b.call("LDPTR")
    b.ld_mem_label_hl("CP_LISTP")
    b.or_a()
    b.ret()

    # CP_SETP: the phrase begins here.
    b.label("CP_SETP")
    b.ld_mem_label_hl("CP_PP")
    b.ld_a_b()
    b.ld_mem_label_a("CP_PLEN")
    b.ret()

    # CP_WORD: the word at HL, B bytes left -> upper-cased in CP_W, its length in
    # CP_WL (thirteen at most: no table's word is longer), HL and B past it.
    b.label("CP_WORD")
    b.ld_de_label("CP_W")
    b.ld_c_n(0)
    b.label("CW_LP")
    b.ld_a_b()
    b.or_a()
    b.jr_z("CW_END")
    b.ld_a_hl()
    b.cp_n(32)
    b.jr_z("CW_END")
    b.ld_a_c()
    b.cp_n(WORD_LEN - 1)
    b.jr_nc("CW_SKIP")
    b.ld_a_hl()
    b.call("UPPER")
    b.ld_de_a()
    b.inc_de()
    b.inc_c()
    b.label("CW_SKIP")
    b.inc_hl()
    b.dec_b()
    b.jr("CW_LP")
    b.label("CW_END")
    b.ld_a_c()
    b.ld_mem_label_a("CP_WL")
    b.ret()


def _emit_scan(b: EZ80Builder) -> None:
    """CP_SCAN: every candidate of CP_LISTP's sources that CP_PP/CP_PLEN begins -
    counted into CP_COUNT with what they share in CP_COMMON, or, in list mode,
    printed. CP_NEXT yields; CP_MATCH decides."""
    b.label("CP_SCAN")
    b.xor_a()
    b.ld_mem_label_a("CP_COUNT")
    b.ld_a_n(0xFF)
    b.ld_mem_label_a("CP_SRC")
    b.ld_hl_mem_label("CP_LISTP")
    b.ld_mem_label_hl("CP_LP")
    b.call("DOORHERE")               # this room's door row, which the sources read
    b.ld_a_n(0)
    b.jr_z("CSC_ND")
    b.ld_mem_label_hl("CP_DW")
    b.ld_a_n(1)
    b.label("CSC_ND")
    b.ld_mem_label_a("CP_HASD")
    b.label("CSC_LP")
    b.call("CP_NEXT")
    b.ret_c()
    b.call("CP_MATCH")
    b.jr_nz("CSC_LP")
    b.ld_a_mem_label("CP_LISTMODE")
    b.or_a()
    b.jr_z("CSC_T")
    b.call("CP_SHOW")
    b.jr("CSC_LP")
    b.label("CSC_T")
    b.call("CP_TALLY")
    b.jr("CSC_LP")

    # CP_MATCH: zero flag when the phrase begins CP_CAND, whatever the case.
    b.label("CP_MATCH")
    b.ld_a_mem_label("CP_PLEN")
    b.or_a()
    b.ret_z()
    b.ld_b_a()
    b.ld_hl_mem_label("CP_PP")
    b.ld_de_label("CP_CAND")
    b.label("CMA_LP")
    b.ld_a_de()
    b.or_a()
    b.jr_z("CMA_NO")                  # the candidate is shorter than the phrase
    b.call("UPPER")
    b.ld_c_a()
    b.ld_a_hl()
    b.call("UPPER")
    b.cp_c()
    b.jr_nz("CMA_NO")
    b.inc_hl()
    b.inc_de()
    b.djnz("CMA_LP")
    b.xor_a()
    b.ret()
    b.label("CMA_NO")
    b.ld_a_n(1)
    b.or_a()
    b.ret()

    # CP_TALLY: a match. The first becomes CP_COMMON; each after cuts it back to
    # what it shares with that one, whatever the case.
    b.label("CP_TALLY")
    b.ld_a_mem_label("CP_COUNT")
    b.or_a()
    b.jr_nz("CT_MORE")
    b.ld_hl_label("CP_CAND")
    b.ld_de_label("CP_COMMON")
    b.ld_c_n(0)
    b.label("CT_F")
    b.ld_a_hl()
    b.ld_de_a()
    b.or_a()
    b.jr_z("CT_FD")
    b.inc_hl()
    b.inc_de()
    b.inc_c()
    b.jr("CT_F")
    b.label("CT_FD")
    b.ld_a_c()
    b.ld_mem_label_a("CP_CLEN")
    b.jr("CT_INC")

    b.label("CT_MORE")
    b.ld_a_mem_label("CP_CLEN")
    b.ld_b_a()
    b.ld_c_n(0)
    b.ld_hl_label("CP_CAND")
    b.ld_de_label("CP_COMMON")
    b.label("CT_L")
    b.ld_a_c()
    b.cp_b()
    b.jr_z("CT_E")
    b.ld_a_hl()
    b.or_a()
    b.jr_z("CT_E")
    b.call("UPPER")
    b.ld_mem_label_a("CP_T")
    b.ld_a_de()
    b.call("UPPER")
    b.push_hl()
    b.ld_hl_label("CP_T")
    b.cp_hl()
    b.pop_hl()
    b.jr_nz("CT_E")
    b.inc_hl()
    b.inc_de()
    b.inc_c()
    b.jr("CT_L")
    b.label("CT_E")
    b.ld_a_c()
    b.ld_mem_label_a("CP_CLEN")

    b.label("CT_INC")
    b.ld_a_mem_label("CP_COUNT")
    b.cp_n(255)
    b.ret_z()
    b.inc_a()
    b.ld_mem_label_a("CP_COUNT")
    b.ret()

    # CP_NEXT: the next candidate in CP_CAND, carry when there are no more. A
    # source that runs dry hands over to the next of the list.
    b.label("CP_NEXT")
    b.ld_a_mem_label("CP_SRC")
    b.cp_n(0xFF)
    b.jr_nz("CN_RUN")
    b.ld_hl_mem_label("CP_LP")
    b.ld_a_hl()
    b.cp_n(0xFF)
    b.jr_nz("CN_NEW")
    b.scf()
    b.ret()
    b.label("CN_NEW")
    b.inc_hl()
    b.ld_mem_label_hl("CP_LP")
    b.ld_mem_label_a("CP_SRC")
    b.xor_a()
    b.ld_mem_label_a("CP_IDX")
    b.label("CN_RUN")
    b.call("CP_SRCRUN")
    b.ret_nc()
    b.ld_a_n(0xFF)
    b.ld_mem_label_a("CP_SRC")
    b.jr("CP_NEXT")


def _emit_sources(b: EZ80Builder, world: World) -> None:
    """CP_SRCRUN and the sources it runs: each leaves one candidate in CP_CAND
    with carry clear, or carry set when it has no more. A source the world has
    nothing for is not emitted, and no list names it (`libcomplete.usable`)."""
    things, names, rooms = len(world.things), len(world.names), len(world.rooms)
    live = {s: libcomplete.usable(world, s) for s in range(11)}

    b.label("CP_SRCRUN")
    b.ld_a_mem_label("CP_SRC")
    for source, label in ((DOORW, "CS_DOORW"), (HOUSE, "CS_HOUSE"), (NAMES, "CS_NAMES"),
                          (PLACE, "CS_PLACE"), (DOC, "CS_DOC"), (HERE, "CS_HERE"),
                          (NIGHT, "CS_NIGHT"), (VERB, "CS_VERB"), (PEOPLE, "CS_PEOPLE"),
                          (ROLE, "CS_ROLE"), (TOPIC, "CS_TOPIC")):
        if live[source]:
            b.cp_n(source)
            b.jp_z(label)
    b.label("CS_EXH")
    b.scf()
    b.ret()

    if live[DOORW]:
        # The door marks of this room: `CP_DW`, the word table, one entry a
        # call - length, letters, the door's id here.
        b.label("CS_DOORW")
        b.ld_a_mem_label("CP_IDX")
        b.or_a()
        b.jr_nz("CSD_CONT")
        b.ld_a_mem_label("CP_HASD")
        b.or_a()
        b.jp_z("CS_EXH")
        b.ld_hl_mem_label("CP_DW")
        b.jr("CSD_ENT")
        b.label("CSD_CONT")
        b.ld_hl_mem_label("CP_PTR")
        b.label("CSD_ENT")
        b.ld_a_n(1)
        b.ld_mem_label_a("CP_IDX")
        b.ld_a_hl()
        b.or_a()
        b.jp_z("CS_EXH")
        b.ld_b_a()
        b.inc_hl()
        b.call("CP_COPYN")
        b.inc_hl()                   # the id
        b.ld_mem_label_hl("CP_PTR")
        b.or_a()
        b.ret()

        # The households beside them, in the same walk: the id is the index
        # `DOORSUBJ` wants, and nobody has the key to an empty flat.
        b.label("CS_HOUSE")
        b.ld_a_mem_label("CP_IDX")
        b.or_a()
        b.jr_nz("CSH_CONT")
        b.ld_a_mem_label("CP_HASD")
        b.or_a()
        b.jp_z("CS_EXH")
        b.ld_hl_mem_label("CP_DW")
        b.jr("CSH_ENT")
        b.label("CSH_CONT")
        b.ld_hl_mem_label("CP_PTR")
        b.label("CSH_ENT")
        b.ld_a_n(1)
        b.ld_mem_label_a("CP_IDX")
        b.ld_a_hl()
        b.or_a()
        b.jp_z("CS_EXH")
        b.ld_de_nn(0)
        b.ld_e_a()
        b.inc_de()
        b.add_hl_de()
        b.ld_a_hl()
        b.inc_hl()
        b.ld_mem_label_hl("CP_PTR")
        b.call("DOORSUBJ")
        b.ld_de_nn(0)
        b.or_a()
        b.sbc_hl_de()
        b.jr_z("CS_HOUSE")
        b.call("CP_COPYZ")
        b.or_a()
        b.ret()

    if live[NAMES]:
        # `WHO_NAMES`, a row a call, those `WHO_KNOWN` says are known - and not
        # twice: a name whose door is here and whose household is its title was
        # offered beside the door.
        b.label("CS_NAMES")
        b.ld_a_mem_label("CP_IDX")
        b.or_a()
        b.jr_nz("CSN_CONT")
        b.ld_hl_label("WHO_NAMES")
        b.jr("CSN_GO")
        b.label("CSN_CONT")
        b.ld_hl_mem_label("CP_PTR")
        b.label("CSN_GO")
        b.ld_a_mem_label("CP_IDX")
        b.cp_n(names)
        b.jp_nc("CS_EXH")
        b.inc_a()
        b.ld_mem_label_a("CP_IDX")
        b.push_hl()
        b.pop_ix()
        b.ld_de_nn(NAME_ROW)
        b.add_hl_de()
        b.ld_mem_label_hl("CP_PTR")
        b.call("WHO_KNOWN")
        b.jp_nc("CS_NAMES")
        b.ld_a_ixd(3)
        b.ld_hl_label("HERE")
        b.cp_hl()
        b.jr_nz("CSN_TAKE")
        b.ld_a_ixd(4)
        b.call("DOORSUBJ")
        b.ld_de_nn(0)
        b.or_a()
        b.sbc_hl_de()
        b.jr_z("CSN_TAKE")
        b.ex_de_hl()
        b.ld_hl_ixd(0)
        b.call("STREQ")
        b.jp_z("CS_NAMES")
        b.label("CSN_TAKE")
        b.ld_hl_ixd(0)
        b.call("CP_COPYZ")
        b.or_a()
        b.ret()

    if live[PLACE]:
        b.label("CS_PLACE")
        b.ld_a_mem_label("CP_IDX")
        b.cp_n(rooms)
        b.jp_nc("CS_EXH")
        b.ld_c_a()
        b.inc_a()
        b.ld_mem_label_a("CP_IDX")
        b.ld_a_c()
        b.call("ROOMROW")
        b.call("LDPTR")
        b.call("CP_COPYZ")
        b.or_a()
        b.ret()

    if live[DOC] or live[HERE]:
        # A thing whose `WHERE` byte is the wanted place: carried, or this room.
        if live[DOC]:
            b.label("CS_DOC")
            b.ld_a_n(CARRIED)
            b.jr("CST_GO")
        if live[HERE]:
            b.label("CS_HERE")
            b.ld_a_mem_label("HERE")
        b.label("CST_GO")
        b.ld_mem_label_a("CP_WANT")
        b.label("CST_LP")
        b.ld_a_mem_label("CP_IDX")
        b.cp_n(things)
        b.jp_nc("CS_EXH")
        b.ld_c_a()
        b.inc_a()
        b.ld_mem_label_a("CP_IDX")
        b.ld_a_c()
        b.call("WHEREPTR")
        b.ld_a_mem_label("CP_WANT")
        b.cp_hl()
        b.jr_nz("CST_LP")
        b.ld_a_c()
        b.call("THINGROW")
        b.call("LDPTR")
        b.call("CP_COPYZ")
        b.or_a()
        b.ret()

    if live[NIGHT]:
        b.label("CS_NIGHT")
        b.ld_a_mem_label("CP_IDX")
        b.or_a()
        b.jp_nz("CS_EXH")
        b.inc_a()
        b.ld_mem_label_a("CP_IDX")
        b.ld_hl_label("CPM_NIGHT")
        b.call("CP_COPYZ")
        b.or_a()
        b.ret()

    b.label("CS_VERB")
    b.ld_a_mem_label("CP_IDX")
    b.or_a()
    b.jr_nz("CSV_CONT")
    b.ld_hl_label("CP_VERBS")
    b.jr("CSV_ENT")
    b.label("CSV_CONT")
    b.ld_hl_mem_label("CP_PTR")
    b.label("CSV_ENT")
    b.ld_a_n(1)
    b.ld_mem_label_a("CP_IDX")
    b.ld_a_hl()
    b.or_a()
    b.jp_z("CS_EXH")
    b.call("CP_COPYZ")
    b.ld_mem_label_hl("CP_PTR")
    b.or_a()
    b.ret()

    if live[PEOPLE]:
        # `PEOPLEW`: the words of the world's people, those standing here.
        b.label("CS_PEOPLE")
        b.ld_a_mem_label("CP_IDX")
        b.or_a()
        b.jr_nz("CSP_CONT")
        b.ld_hl_label("PEOPLEW")
        b.jr("CSP_ENT")
        b.label("CSP_CONT")
        b.ld_hl_mem_label("CP_PTR")
        b.label("CSP_ENT")
        b.ld_a_n(1)
        b.ld_mem_label_a("CP_IDX")
        b.ld_a_hl()
        b.or_a()
        b.jp_z("CS_EXH")
        b.ld_mem_label_hl("CP_SAVE")
        b.ld_de_nn(0)
        b.ld_e_a()
        b.inc_de()
        b.add_hl_de()
        b.ld_a_hl()
        b.inc_hl()
        b.ld_mem_label_hl("CP_PTR")
        b.ld_hl_label("PWHERE")
        b.ld_de_nn(0)
        b.ld_e_a()
        b.add_hl_de()
        b.ld_a_mem_label("HERE")
        b.cp_hl()
        b.jr_nz("CS_PEOPLE")
        b.ld_hl_mem_label("CP_SAVE")
        b.ld_a_hl()
        b.ld_b_a()
        b.inc_hl()
        b.call("CP_COPYN")
        b.or_a()
        b.ret()

    for source, label, table in ((ROLE, "CS_ROLE", "ROLEW"), (TOPIC, "CS_TOPIC", "CP_TOPW")):
        if not live[source]:
            continue
        # A word table, one entry a call - length, letters, an id - the way the
        # door marks are walked: `ROLEW`, which `GO TO` reads, and `CP_TOPW`,
        # the motives the Judicial file names, offered once its flag is set.
        b.label(label)
        if source == TOPIC:
            b.ld_hl_label("FLAGS")
            b.ld_de_nn(world.known_by or 0)
            b.add_hl_de()
            b.ld_a_hl()
            b.or_a()
            b.jp_z("CS_EXH")
        b.ld_a_mem_label("CP_IDX")
        b.or_a()
        b.jr_nz(f"{label}_C")
        b.ld_hl_label(table)
        b.jr(f"{label}_E")
        b.label(f"{label}_C")
        b.ld_hl_mem_label("CP_PTR")
        b.label(f"{label}_E")
        b.ld_a_n(1)
        b.ld_mem_label_a("CP_IDX")
        b.ld_a_hl()
        b.or_a()
        b.jp_z("CS_EXH")
        b.ld_b_a()
        b.inc_hl()
        b.call("CP_COPYN")
        b.inc_hl()                   # the id
        b.ld_mem_label_hl("CP_PTR")
        b.or_a()
        b.ret()

    # CP_COPYZ: the NUL-terminated string at HL -> CP_CAND, to CAND_MAX letters;
    # HL is left past the string's terminator.
    b.label("CP_COPYZ")
    b.ld_de_label("CP_CAND")
    b.ld_c_n(0)
    b.label("CZ_LP")
    b.ld_a_hl()
    b.inc_hl()
    b.or_a()
    b.jr_z("CZ_END")
    b.ld_b_a()
    b.ld_a_c()
    b.cp_n(CAND_MAX)
    b.jr_nc("CZ_LP")
    b.ld_a_b()
    b.ld_de_a()
    b.inc_de()
    b.inc_c()
    b.jr("CZ_LP")
    b.label("CZ_END")
    b.xor_a()
    b.ld_de_a()
    b.ret()

    # CP_COPYN: B bytes at HL -> CP_CAND, terminated; HL is left past them.
    b.label("CP_COPYN")
    b.ld_de_label("CP_CAND")
    b.label("CN_LP")
    b.ld_a_hl()
    b.ld_de_a()
    b.inc_hl()
    b.inc_de()
    b.djnz("CN_LP")
    b.xor_a()
    b.ld_de_a()
    b.ret()


def _emit_fill(b: EZ80Builder) -> None:
    """CP_FILL: what every match shares, past the phrase, onto the line - as
    much as fits - and a space after the only match when all of it did."""
    b.label("CP_FILL")
    b.ld_a_mem_label("CP_CLEN")
    b.ld_hl_label("CP_PLEN")
    b.sub_hl_ind()
    b.ld_mem_label_a("CP_WANT")      # the common prefix, less the phrase
    b.ld_a_n(LINE_MAX)
    b.ld_hl_label("INPLEN")
    b.sub_hl_ind()
    b.jr_nc("CF_R")
    b.xor_a()
    b.label("CF_R")
    b.ld_mem_label_a("CP_ROOM")      # what the line has room for
    b.ld_hl_label("CP_WANT")
    b.cp_hl()
    b.jr_c("CF_N")
    b.ld_a_mem_label("CP_WANT")
    b.label("CF_N")
    b.ld_mem_label_a("CP_N")
    b.or_a()
    b.jr_z("CF_SP")
    b.ld_b_a()
    # Filled in the case the line was begun in: a verb typed in lower case gets
    # a name that does not shout.
    b.xor_a()
    b.ld_mem_label_a("CP_LOWER")
    b.ld_a_mem_label("INPLEN")
    b.or_a()
    b.jr_z("CF_G")
    b.ld_a_mem_label("INPBUF")
    b.cp_n(ord("a"))
    b.jr_c("CF_G")
    b.cp_n(ord("z") + 1)
    b.jr_nc("CF_G")
    b.ld_a_n(1)
    b.ld_mem_label_a("CP_LOWER")
    b.label("CF_G")
    b.ld_a_mem_label("CP_PLEN")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.ld_hl_label("CP_COMMON")
    b.add_hl_de()
    b.label("CF_LP")
    b.ld_a_hl()
    b.inc_hl()
    b.ld_c_a()
    b.ld_a_mem_label("CP_LOWER")
    b.or_a()
    b.ld_a_c()
    b.jr_z("CF_Q")
    b.cp_n(ord("A"))
    b.jr_c("CF_Q")
    b.cp_n(ord("Z") + 1)
    b.jr_nc("CF_Q")
    b.add_a_n(32)
    b.label("CF_Q")
    b.call("CP_PUT")
    b.djnz("CF_LP")

    b.label("CF_SP")
    b.ld_a_mem_label("CP_COUNT")
    b.cp_n(1)
    b.ret_nz()
    b.ld_a_mem_label("CP_WANT")
    b.ld_hl_label("CP_N")
    b.cp_hl()
    b.ret_nz()                       # not all of it fitted
    b.ld_a_mem_label("CP_ROOM")
    b.cp_hl()
    b.ret_z()
    b.ret_c()
    b.ld_a_n(32)

    # CP_PUT: A onto the line, echoed. Keeps HL and B.
    b.label("CP_PUT")
    b.push_hl()
    b.push_bc()
    b.ld_c_a()
    b.ld_a_mem_label("INPLEN")
    b.ld_hl_label("INPBUF")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()
    b.ld_hl_c()
    b.inc_a()
    b.ld_mem_label_a("INPLEN")
    b.ld_a_c()
    b.rst(MOS_OUTCHAR)
    b.pop_bc()
    b.pop_hl()
    b.ret()


def _emit_list(b: EZ80Builder) -> None:
    """The list a second Tab prints, and `WHAT`'s sections: items two spaces
    apart, wrapped before `LIST_WIDTH`, `LIST_MAX` of them and then `...`."""
    b.label("CP_LRESET")
    b.xor_a()
    b.ld_mem_label_a("CP_COL")
    b.ld_mem_label_a("CP_SHOWN")
    b.ld_mem_label_a("CP_MORE")
    b.ld_a_n(1)
    b.ld_mem_label_a("CP_FIRST")
    b.ret()

    b.label("CP_SHOW")
    b.ld_a_mem_label("CP_SHOWN")
    b.cp_n(LIST_MAX)
    b.jr_nc("CSH_MORE")
    b.inc_a()
    b.ld_mem_label_a("CP_SHOWN")
    b.ld_hl_label("CP_CAND")
    b.jr("CP_ITEM")
    b.label("CSH_MORE")
    b.ld_a_n(1)
    b.ld_mem_label_a("CP_MORE")
    b.ret()

    b.label("CP_MOREITEM")
    b.ld_a_mem_label("CP_MORE")
    b.or_a()
    b.ret_z()
    b.ld_hl_label("CPM_MORE")

    # CP_ITEM: the string at HL, after two spaces - or on a new line if it would
    # run past `LIST_WIDTH` - and not before the first.
    b.label("CP_ITEM")
    b.push_hl()
    b.ld_c_n(0)
    b.label("CI_LEN")
    b.ld_a_hl()
    b.or_a()
    b.jr_z("CI_GO")
    b.inc_hl()
    b.inc_c()
    b.jr("CI_LEN")
    b.label("CI_GO")
    b.ld_a_c()
    b.ld_mem_label_a("CP_ILEN")
    b.pop_hl()
    b.ld_a_mem_label("CP_FIRST")
    b.or_a()
    b.jr_nz("CI_PUT")
    b.ld_a_mem_label("CP_COL")
    b.add_a_c()
    b.add_a_n(2)
    b.cp_n(LIST_WIDTH + 1)
    b.jr_c("CI_SEP")
    b.call("PRNL")
    b.xor_a()
    b.ld_mem_label_a("CP_COL")
    b.jr("CI_PUT")
    b.label("CI_SEP")
    b.ld_a_mem_label("CP_COL")
    b.add_a_n(2)
    b.ld_mem_label_a("CP_COL")
    b.ld_a_n(32)
    b.rst(MOS_OUTCHAR)
    b.ld_a_n(32)
    b.rst(MOS_OUTCHAR)
    b.label("CI_PUT")
    b.ld_a_mem_label("CP_COL")
    b.ld_c_a()
    b.ld_a_mem_label("CP_ILEN")
    b.add_a_c()
    b.ld_mem_label_a("CP_COL")
    b.xor_a()
    b.ld_mem_label_a("CP_FIRST")
    b.jp("PRSTR")


def _emit_what(b: EZ80Builder) -> None:
    """DO_WHAT: a section a source list - what is here, carried, on the doors,
    standing about, known - each only if it has anything, then the hint. Not a
    turn."""
    b.label("DO_WHAT")
    for i in range(len(libcomplete.SECTIONS)):
        b.ld_hl_label(f"CPM_SEC{i}")
        b.ld_de_label(f"CPL_SEC{i}")
        b.call("CP_SECTION")
    b.ld_hl_label("CPM_HINT")
    b.call("PRWRAP")
    b.call("PRNL")
    b.jp("NOTURN")

    # CP_SECTION: HL a label, DE a source list. Counted first, so a section
    # with nothing in it says nothing at all.
    b.label("CP_SECTION")
    b.ld_mem_label_hl("CP_LABEL")
    b.ld_mem_label_de("CP_LISTP")
    b.xor_a()
    b.ld_mem_label_a("CP_PLEN")
    b.ld_mem_label_a("CP_LISTMODE")
    b.call("CP_SCAN")
    b.ld_a_mem_label("CP_COUNT")
    b.or_a()
    b.ret_z()
    b.call("CP_LRESET")
    b.ld_hl_mem_label("CP_LABEL")
    b.call("CP_ITEM")                # the label, as the first item of its line
    b.ld_a_n(1)
    b.ld_mem_label_a("CP_FIRST")
    b.ld_mem_label_a("CP_LISTMODE")
    b.call("CP_SCAN")
    b.call("CP_MOREITEM")
    b.jp("PRNL")


def _emit_dym(b: EZ80Builder) -> None:
    """CP_DYM: the verb of `CP_VERBS` nearest W1, if within a letter (a word of
    four or fewer) or two - the first, of any that tie - said as "Did you
    mean KNOCK?". Carry set when nothing is near. `libcomplete.did_you_mean`."""
    b.label("CP_DYM")
    b.ld_a_mem_label("W1LEN")
    b.cp_n(libcomplete.SHORT_WORD + 1)
    b.ld_a_n(1)
    b.jr_c("DY_L")
    b.inc_a()
    b.label("DY_L")
    b.ld_mem_label_a("DY_LIM")
    b.ld_a_n(255)
    b.ld_mem_label_a("DY_BEST")
    b.ld_hl_label("CP_VERBS")
    b.label("DY_LP")
    b.ld_a_hl()
    b.or_a()
    b.jr_z("DY_END")
    b.ld_mem_label_hl("DY_PTR")
    b.call("CP_DIST")
    b.ld_c_a()
    b.ld_a_mem_label("DY_LIM")
    b.cp_c()
    b.jr_c("DY_NEXT")                # further than a letter or two
    b.ld_a_mem_label("DY_BEST")
    b.cp_c()
    b.jr_c("DY_NEXT")
    b.jr_z("DY_NEXT")                # no nearer than the one already held
    b.ld_a_c()
    b.ld_mem_label_a("DY_BEST")
    b.ld_hl_mem_label("DY_PTR")
    b.ld_mem_label_hl("DY_BESTP")
    b.label("DY_NEXT")
    b.ld_hl_mem_label("DY_PTR")
    b.label("DY_SK")
    b.ld_a_hl()
    b.inc_hl()
    b.or_a()
    b.jr_nz("DY_SK")
    b.jr("DY_LP")
    b.label("DY_END")
    b.ld_a_mem_label("DY_BEST")
    b.cp_n(255)
    b.jr_nz("DY_SAY")
    b.scf()
    b.ret()
    b.label("DY_SAY")
    b.ld_hl_label("CPM_DYM1")
    b.call("PRSTR")
    b.ld_hl_mem_label("DY_BESTP")
    b.call("PRSTR")
    b.ld_hl_label("CPM_DYM2")
    b.call("PRSTR")
    b.or_a()
    b.ret()

    # CP_DIST: HL a verb -> A, its edit distance from W1: a letter inserted,
    # deleted or changed, or two neighbours swapped, is one - so `DWON` is a
    # letter from `DOWN`, which is the slip a player makes. Three rows of the
    # table are kept, `DY_ROW`'s sixteen bytes apart: this one, the last, and
    # the one before it, which a swap looks back to. B counts the verb's
    # letters, HL is W1's letter, IX the verb, IY the row, C the least so far.
    b.label("CP_DIST")
    b.ld_mem_label_hl("DY_C")
    b.ld_c_n(0)
    b.label("DD_M")
    b.ld_a_hl()
    b.or_a()
    b.jr_z("DD_MD")
    b.inc_hl()
    b.inc_c()
    b.jr("DD_M")
    b.label("DD_MD")
    b.ld_a_c()
    b.ld_mem_label_a("DY_M")
    b.inc_a()
    b.ld_b_a()
    b.xor_a()
    b.ld_hl_label("DY_ROW", DY_STRIDE)
    b.label("DD_R")
    b.ld_hl_a()
    b.inc_hl()
    b.inc_a()
    b.djnz("DD_R")                   # the row for no letters of W1: 0, 1, 2...
    b.ld_hl_label("W1")
    b.ld_mem_label_hl("DY_WP")
    b.xor_a()
    b.ld_mem_label_a("DY_A2")
    b.ld_a_n(1)
    b.ld_mem_label_a("DY_I")

    b.label("DD_I")
    b.ld_a_mem_label("W1LEN")
    b.ld_hl_label("DY_I")
    b.cp_hl()
    b.jp_c("DD_END")                 # every letter of W1 done
    b.ld_hl_mem_label("DY_WP")
    b.ld_a_hl()
    b.ld_mem_label_a("DY_CH")
    b.inc_hl()
    b.ld_mem_label_hl("DY_WP")
    b.ld_a_mem_label("DY_I")
    b.ld_mem_label_a("DY_ROW")       # this row begins with the letters taken
    b.ld_a_mem_label("DY_M")
    b.ld_b_a()
    b.ld_ix_mem_label("DY_C")
    b.ld_iy_label("DY_ROW", 1)
    b.ld_hl_label("DY_CH")
    b.label("DD_J")
    b.ld_a_iyd(DY_STRIDE)
    b.inc_a()                        # a letter deleted
    b.ld_c_a()
    b.ld_a_iyd(-1)
    b.inc_a()                        # a letter inserted
    b.cp_c()
    b.jr_nc("DD_1")
    b.ld_c_a()
    b.label("DD_1")
    b.ld_a_ixd(0)
    b.cp_hl()
    b.ld_a_iyd(DY_STRIDE - 1)
    b.jr_z("DD_2")
    b.inc_a()                        # a letter changed
    b.label("DD_2")
    b.cp_c()
    b.jr_nc("DD_3")
    b.ld_c_a()
    b.label("DD_3")
    b.ld_a_mem_label("DY_M")
    b.cp_b()
    b.jr_z("DD_4")                   # the verb's first letter has nothing before it
    b.ld_a_ixd(0)
    b.ld_e_a()
    b.ld_a_mem_label("DY_A2")
    b.sub_e()
    b.jr_nz("DD_4")
    b.ld_a_ixd(-1)
    b.cp_hl()
    b.jr_nz("DD_4")
    b.ld_a_iyd(2 * DY_STRIDE - 2)
    b.inc_a()                        # two neighbours swapped
    b.cp_c()
    b.jr_nc("DD_4")
    b.ld_c_a()
    b.label("DD_4")
    b.ld_a_c()
    b.ld_iyd_a(0)
    b.inc_iy()
    b.inc_ix()
    b.djnz("DD_J")
    # The last row becomes the one before it, and this row the last.
    b.ld_hl_label("DY_ROW", DY_STRIDE)
    b.ld_de_label("DY_ROW", 2 * DY_STRIDE)
    b.ld_bc_nn(DY_STRIDE)
    b.ldir()
    b.ld_hl_label("DY_ROW")
    b.ld_de_label("DY_ROW", DY_STRIDE)
    b.ld_bc_nn(DY_STRIDE)
    b.ldir()
    b.ld_a_mem_label("DY_CH")
    b.ld_mem_label_a("DY_A2")
    b.ld_a_mem_label("DY_I")
    b.inc_a()
    b.ld_mem_label_a("DY_I")
    b.jp("DD_I")
    b.label("DD_END")
    b.ld_a_mem_label("DY_M")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.ld_hl_label("DY_ROW", DY_STRIDE)
    b.add_hl_de()
    b.ld_a_hl()
    b.ret()


def _emit_help(b: EZ80Builder) -> None:
    """DO_HELP: the manual, or with a verb after it that verb's text. A word
    that is not a verb gets the manual: it is what `HELP` alone says."""
    b.label("DO_HELP")
    b.ld_a_mem_label("W2LEN")
    b.or_a()
    b.jr_z("DH_ALL")
    b.ld_hl_label("CP_HELPW")
    b.ld_de_label("W2")
    b.ld_a_mem_label("W2LEN")
    b.call("LOOKUP")
    b.jr_c("DH_ALL")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.push_hl()
    b.pop_de()
    b.add_hl_hl()
    b.add_hl_de()                    # x3, a pointer a topic
    b.ld_de_label("CP_HELPT")
    b.add_hl_de()
    b.call("LDPTR")
    b.jr("DH_SAY")
    b.label("DH_ALL")
    b.ld_hl_label("MSGHELP")
    b.label("DH_SAY")
    b.call("PRWRAP")
    b.call("PRNL")
    b.jp("NOTURN")
