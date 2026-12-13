#!/usr/bin/env python3
"""
The Agon side of the search demo: an eZ80 program that reads a card index.

Built by buildwikisearch.py, which also writes the card files. This module only
knows the *format*, never the corpus - which is what lets a rebuilt card work
with an unchanged binary.

## What runs on the machine

    read a line
    for each word, up to eight that are actually in the index:
        hash -> bucket -> one seek -> walk that bucket's chain
        add each posting's weight into the accumulator
    scan the pages the query touched for the three largest
    read those three titles and leads off the card and print them

There is no arithmetic beyond addition. BM25's multiply, divide and per-document
length all happened at build time, and each posting arrives as a five-bit weight
that is simply added. That is what keeps the accumulator at one byte per
article - 277KB for 284,000 of them, resident, no sharding - and it is why this
runs in milliseconds rather than seconds.

The accumulator is tiered: one flag byte per 256-article page, set when a
posting lands. The clear and report passes walk the flags and visit only
flagged pages, so a query pays for the pages it touched rather than for the
whole corpus - the two whole-corpus passes were the dominant per-query cost.

## Memory

Neither the accumulator nor the unpacking buffers live in the image. `ds`
emits literal zeros, so a 284,000-byte buffer would put 284,000 zeros in the
.bin; instead they sit at fixed addresses above the program, and the build
asserts the image does not reach them.

## Firmware

Unlike the inference builds, this needs to seek: mos_fopen, mos_flseek,
mos_fread and mos_fclose rather than mos_load alone. That widens the surface
that `libhost.AgonHost` models but real MOS has never been checked against - see
tools/mostest.py and the note in EZ80.md.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import buildif
import libagonio
import libcompose
import libgraphcard
import libworld
from libez80 import AGON_LOAD_ADDR, AGON_SRAM_TOP, EZ80Builder, agon_header

if TYPE_CHECKING:
    from libinfer import BuildInputs

from libsearch import (
    MAGIC,
    MAX_ARTICLE,
    MAX_BLOB,
    MAX_PACKED_ARTICLE,
    MAX_PACKED_TITLE,
    MAX_QUERY_TERMS,
    MAX_WEIGHT,
    NUM_BUCKETS,
    TEXT_MAGIC,
)

MOS_API = 0x08
MOS_OUTCHAR = 0x10
MOS_GETKEY = 0x00
MOS_FOPEN = 0x0A
MOS_FCLOSE = 0x0B
MOS_FREAD = 0x1A
MOS_FLSEEK = 0x1C
FA_READ = 0x01

@dataclass
class OracleSpec:
    """What the oracle build needs beyond the search build.

    Held together rather than passed as five arguments because the three files
    are one card: a graph whose ids mean anything only beside the index they
    were built from.
    """

    #: Card file holding the fact graph.
    graph_name: str
    #: Byte offset of the forward edge table, and how many edges it holds.
    forward_at: int
    num_edges: int
    #: Byte offset of the type table, and how many types it holds.
    types_at: int
    num_types: int
    #: Document count and title digest the .GRF was built against. A mismatch
    #: has no other symptom - every id in the wrong graph is still an article.
    num_docs: int
    digest: int
    #: phrase index -> the (relation, kind) steps it means, or `None` for a
    #: phrase the machine should refuse rather than walk.
    paths: list[list[tuple[int, int]] | None]
    #: The phrasebook model, as buildez80.load_for_build returns it.
    model: BuildInputs | None = None
    #: How many times a climb may step before giving up. A property of the
    #: card and not of the format: it is an immediate in the walk routine, so
    #: the choice costs nothing in bytes and shows up only as probes on the
    #: climbs that use it.
    climb_limit: int = libgraphcard.CLIMB_LIMIT
    #: The name index, for `LOOKUP <name>`: its card file and how many
    #: records it holds. `None` builds a card that answers questions and
    #: cannot be asked for a record.
    names_name: str | None = None
    num_names: int = 0
    #: Relation id -> name, so a record can label its lines. The graph file
    #: carries these too; the binary needs them at build time to emit text.
    relations: list[str] = field(default_factory=list)


MAX_INPUT_LEN = 120
MAX_TOKEN_LEN = 32
TOP_K = 3
#: Bytes pulled per postings read. One SD block is 512; this is four of them,
#: which keeps a long postings list to a handful of round trips.
CHUNK = 2048
#: Stack margin below the top of SRAM, matching the inference builds.
STACK_MARGIN = 0x1000

#: Where `PRWRAP` breaks a line, from `libagonio` so that the wrapper and the
#: programs using it cannot disagree. Not a build parameter because nothing yet
#: knows the screen mode - see the second scope of issue #62, where finding
#: that out is the first item.
WRAP_WIDTH = libagonio.WRAP_WIDTH


def accumulator_base(num_docs: int) -> int:
    """Where the score accumulator sits: as high as it can, below the stack."""
    return (AGON_SRAM_TOP - STACK_MARGIN - num_docs) & ~0xFF


#: Offsets into the scratch region, which sits below the accumulator. These are
#: buffers, not data: `ds` would put eleven thousand zeros in the .bin to
#: reserve them, and the file is the thing the user copies onto a card.
PACKBUF_AT = 0
TEXTBUF_AT = PACKBUF_AT + CHUNK + 16
#: Unpacked text is longer than what was read, by as much as the packing saved.
#: A third off is what the corpus measures, so twice the read is room enough.
PAIRTAB_AT = TEXTBUF_AT + 2 * CHUNK + 16
BLOBBUF_AT = PAIRTAB_AT + 3 * 256
SCRATCH_BYTES = BLOBBUF_AT + MAX_BLOB


def scratch_base(num_docs: int) -> int:
    """Where the unpacking buffers sit: directly below the accumulator."""
    return (accumulator_base(num_docs) - SCRATCH_BYTES) & ~0xFF


def num_pages(num_docs: int) -> int:
    """Page-flag bytes, one per 256 articles.

    These are `ds` in the image rather than scratch, so a corpus grows the
    program as well as the accumulator - which is the term that makes the
    ceiling `N * 257/256` rather than `N`, and the one an estimate drops.
    """
    return (num_docs + 255) >> 8


def fixed_bytes(num_docs: int, image_bytes: int) -> int:
    """An image's size with its page table taken out.

    The page table is the only part that moves with the corpus, so this is
    the part `max_docs` can be asked about: everything else is the program.
    """
    return image_bytes - num_pages(num_docs)


def headroom(num_docs: int, image_bytes: int) -> int:
    """Bytes between the top of the image and the unpacking buffers.

    Negative means the corpus cannot be scored in SRAM - which `build`
    asserts, but a caller sizing a corpus wants the distance rather than the
    verdict.
    """
    return scratch_base(num_docs) - (AGON_LOAD_ADDR + image_bytes)


def max_docs(fixed: int) -> int:
    """The largest corpus a program of `fixed` bytes can score in SRAM.

    Both bases are rounded down to a 256-byte boundary, so the accumulator
    and the buffers below it move in whole pages: `scratch_base` falls by
    exactly 256 for each page the corpus adds, while the image rises by one
    byte for the same page. Each page therefore costs 257 bytes, and the
    answer is however many pages the gap holds.

    Solved rather than searched, so that a test bisecting `build` is a second
    implementation rather than the same one twice.
    """
    return 256 * ((scratch_base(0) - AGON_LOAD_ADDR - fixed) // 257)


def build(num_docs: int, index_name: str = "WIKI.IDX",
          text_name: str = "WIKI.DAT",
          org: int = AGON_LOAD_ADDR,
          oracle: OracleSpec | None = None,
          world: libworld.World | None = None,
          compose: libcompose.Spec | None = None) -> EZ80Builder:
    """Emit the search program for a card holding ``num_docs`` articles.

    With ``compose``, a lead stored as a template id is written out when its
    article is shown. The spec is the one the card's WIKI.DAT carries; the
    program is only told because it has to hold the section names itself.

    With ``oracle``, the same program answers from the fact graph first and
    falls back to listing articles - which is what the search build already
    is, so the fallback costs nothing.

    With ``world``, the card becomes a terminal standing in one of that
    world's rooms, and the program is somewhere before it is something to ask.
    Issue #62 pictured the terminal as the small thing inside the world; the
    world is 4,050 bytes and this program is 38,912, so it is the other way
    about and the world is what gets carried.
    """
    pages = num_pages(num_docs)
    acc_base = accumulator_base(num_docs)
    b = EZ80Builder(org=org)
    agon_header(b, "START")

    # --- entry ---------------------------------------------------------------
    b.label("START")
    b.ld_hl_label("BANNER")
    b.call("PRSTR")

    b.ld_hl_label("IDXNAME")
    b.call("OPEN")
    b.or_a()
    b.jp_z("NOCARD")
    b.ld_mem_label_a("IDXH")

    b.ld_hl_label("DATNAME")
    b.call("OPEN")
    b.or_a()
    b.jp_z("NOCARD")
    b.ld_mem_label_a("DATH")

    b.call("CHECKMAGIC")
    b.or_a()
    b.jp_nz("BADCARD")

    # Also checks WIKI.DAT's own magic, since the text is packed and a card
    # written before it was would print the pair table as an article.
    b.call("LOADPAIRS")
    b.or_a()
    b.jp_nz("BADCARD")

    if oracle is not None:
        b.ld_hl_label("GRFNAME")
        b.call("OPEN")
        b.or_a()
        b.jp_z("NOCARD")
        b.ld_mem_label_a("GRFH")
        if oracle.names_name is not None:
            b.ld_hl_label("NAMNAME")
            b.call("OPEN")
            b.or_a()
            b.jp_z("NOCARD")
            b.ld_mem_label_a("NAMH")
        b.call("CHECKGRAPH")
        b.or_a()
        b.jp_nz("BADCARD")

    if world is not None:
        # A world, and the card standing in one of its rooms. `ATTERM` says
        # which of the two is listening: the word table when the player is
        # walking about, the classifier when they are at the screen.
        #
        # They share `INPBUF`, which is the whole of what "the two input paths
        # can coexist" turned out to mean - one line, read by whichever parser
        # the mode byte selects, and neither writes to it.
        b.ld_a_n(world.start)
        b.ld_mem_label_a("HERE")
        buildif.emit_reset(b, world)
        b.call("DESCRIBE")

    b.label("MAINLOOP")
    if world is not None:
        b.call("RULES_RUN")
        # An empty line, a save or a restore comes back here: no rule pass,
        # no tick. The same label `buildif.build` defines, for the same jumps.
        b.label("NOTURN")
    b.call("PRNL")
    b.ld_hl_label("TERMPROMPT" if world is not None else "PROMPT")
    if world is not None:
        b.ld_a_mem_label("ATTERM")
        b.or_a()
        b.jr_nz("ML_PROMPT")
        b.ld_hl_label("WPROMPT")     # walking about, not at the screen
        b.label("ML_PROMPT")
    b.call("PRSTR")
    b.call("READ_INPUT")

    b.ld_a_mem_label("INPLEN")
    b.or_a()
    b.jr_z("NOTURN" if world is not None else "MAINLOOP")
    b.ld_a_mem_label("INPBUF")
    b.cp_n(ord("!"))
    b.jp_z("QUIT")

    if world is not None:
        b.ld_a_mem_label("ATTERM")
        b.or_a()
        b.jp_z("WORLD_TURN")
        # LEAVE stands up again. Checked before the card, so a player who
        # types it never pays for a search that was not a question.
        b.call("SPLIT")
        b.ld_hl_label("LEAVEWORD")
        b.ld_de_label("W1")
        b.ld_a_mem_label("W1LEN")
        b.call("LOOKUP")
        b.jr_c("ML_ASK")
        b.xor_a()
        b.ld_mem_label_a("ATTERM")
        b.call("DESCRIBE")
        b.jp("MAINLOOP")
        b.label("ML_ASK")

    if oracle is not None and oracle.names_name is not None:
        # `LOOKUP <name>` is answered from the name index and the graph, with
        # no search and no classifier in it. Checked here, after LEAVE and
        # before the scan, so a lookup never pays for a search.
        b.call("NM_TRY")
        b.jp_c("MAINLOOP")
    b.call("CLEAR_ACC")
    b.call("SCORE_QUERY")
    if world is None:
        b.call("ORACLE" if oracle else "REPORT")
    else:
        # The scan, then what the world makes of it, then the answer - and in
        # that order, because a sealed record is not printed and a question is
        # noticed whether or not it was answered.
        #
        # This is the whole of "the query drives the plot". Without it the two
        # halves of the binary are two programs that happen to share `INPBUF`;
        # with it, what the player wanted to know is state the rules can read.
        b.call("REPORT")
        # Before NOTICE, not after: a plot that advanced on the lower of two
        # tied ids would be advancing on a coin the player cannot see.
        b.call("AMBIG")
        b.jp_c("MAINLOOP")           # two records tied, and AMBIG has said so
        b.call("NOTICE")
        b.or_a()
        b.jp_nz("MAINLOOP")          # sealed, and NOTICE has said so
        b.call("ORACLE_SCANNED" if oracle else "RP_SHOW")
    b.jp("MAINLOOP")

    b.label("QUIT")
    b.ld_a_mem_label("IDXH")
    b.call("CLOSE")
    b.ld_a_mem_label("DATH")
    b.call("CLOSE")
    if oracle is not None and oracle.names_name is not None:
        b.ld_a_mem_label("NAMH")
        b.call("CLOSE")
    b.call("PRNL")
    b.ret()

    b.label("NOCARD")
    b.ld_hl_label("MSGNOCARD")
    b.call("PRSTR")
    b.ret()

    b.label("BADCARD")
    b.ld_hl_label("MSGBADCARD")
    b.call("PRSTR")
    b.ret()

    # --- file helpers --------------------------------------------------------
    #
    # OPEN: HL = filename -> A = handle (0 on failure).
    b.label("OPEN")
    b.ld_c_n(FA_READ)
    b.ld_a_n(MOS_FOPEN)
    b.rst(MOS_API)
    b.ret()

    b.label("CLOSE")
    b.ld_c_a()
    b.ld_a_n(MOS_FCLOSE)
    b.rst(MOS_API)
    b.ret()

    # SEEK: C = handle, (SEEKOFF) = 32-bit offset.
    b.label("SEEK")
    b.ld_hl_mem_label("SEEKOFF")
    b.ld_a_mem_label("SEEKOFF", 3)
    b.ld_e_a()
    b.ld_a_n(MOS_FLSEEK)
    b.rst(MOS_API)
    b.ret()

    # READ: C = handle, HL = buffer, DE = count -> DE = bytes read.
    b.label("READ")
    b.ld_a_n(MOS_FREAD)
    b.rst(MOS_API)
    b.ret()

    # CHECKMAGIC: the card's magic against the one this binary was built for.
    # A card written by a different format version is refused rather than
    # misread - the failure would otherwise be scores, not an error.
    b.label("CHECKMAGIC")
    b.ld_hl_nn(0)
    b.ld_mem_label_hl("SEEKOFF")
    b.xor_a()
    b.ld_mem_label_a("SEEKOFF", 3)
    b.ld_a_mem_label("IDXH")
    b.ld_c_a()
    b.call("SEEK")
    b.ld_a_mem_label("IDXH")
    b.ld_c_a()
    b.ld_hl_label("IOBUF")
    b.ld_de_nn(len(MAGIC))
    b.call("READ")

    b.ld_hl_label("IOBUF")
    b.ld_de_label("MAGICSTR")
    b.ld_b_n(len(MAGIC))
    b.label("CM_LP")
    b.ld_a_hl()
    b.ld_c_a()
    b.ld_a_de()
    b.sub_c()
    b.ret_nz()                       # A is nonzero: mismatch
    b.inc_hl()
    b.inc_de()
    b.djnz("CM_LP")
    b.xor_a()
    b.ret()

    # --- accumulator ---------------------------------------------------------
    #
    # One byte per article, tiered into 256-article pages so the per-query
    # passes visit only the pages scoring touched.
    _emit_clear_acc(b, num_docs, acc_base, pages)

    # --- query ---------------------------------------------------------------
    b.label("SCORE_QUERY")
    b.xor_a()
    b.ld_mem_label_a("TOKPOS")
    b.ld_mem_label_a("NSCORED")

    b.label("SQ_NEXT")
    b.ld_a_mem_label("NSCORED")
    b.cp_n(MAX_QUERY_TERMS)
    b.ret_nc()                       # eight contributing terms is the cap
    b.call("NEXT_TOKEN")
    b.or_a()
    b.ret_z()                        # no more words
    b.call("SCORE_TERM")
    b.jr("SQ_NEXT")

    # NEXT_TOKEN: pull the next word out of INPBUF into TOKBUF, lowercased.
    # Returns its length in A, zero when the line is exhausted.
    b.label("NEXT_TOKEN")
    b.xor_a()
    b.ld_mem_label_a("TOKLEN")
    b.ld_mem_label_a("NTGLUED")

    b.label("NT_SKIP")               # skip anything that is not a letter/digit
    b.ld_a_mem_label("TOKPOS")
    b.ld_c_a()
    b.ld_a_mem_label("INPLEN")
    b.sub_c()
    b.jr_z("NT_DONE")
    b.call("TOK_CHAR")
    b.call("ALNUM")
    b.jr_c("NT_TAKE")
    b.call("TOK_ADVANCE")
    b.jr("NT_SKIP")

    b.label("NT_TAKE")               # collect the run of letters/digits
    b.ld_a_mem_label("TOKPOS")
    b.ld_c_a()
    b.ld_a_mem_label("INPLEN")
    b.sub_c()
    b.jr_z("NT_DONE")
    b.call("TOK_CHAR")
    b.call("ALNUM")
    b.jr_nc("NT_DONE")
    b.call("LOWER")
    b.ld_c_a()
    b.ld_a_mem_label("TOKLEN")
    b.cp_n(MAX_TOKEN_LEN)
    b.jr_nc("NT_SKIPCH")             # word too long: stop collecting it
    b.ld_hl_label("TOKBUF")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()
    b.ld_hl_c()
    b.ld_a_mem_label("TOKLEN")
    b.inc_a()
    b.ld_mem_label_a("TOKLEN")
    b.label("NT_SKIPCH")
    b.call("TOK_ADVANCE")
    b.jr("NT_TAKE")

    # A single character is an initial, not a word, so it is glued to the run
    # after it: `amanda m wilson` yields `amanda` and `mwilson`. Without this
    # the two Amanda Wilsons are not merely hard to tell apart, they are the
    # *same query* - the index never saw a one-character term either, because
    # `libsearch.tokenize` drops them.
    #
    # `a` and `i` are exempt because they are words. Gluing one eats the word
    # after it, and `what is a black hole` becomes `ablack hole`. Those are the
    # only two single-character stopwords, which `tests/test_wikisearch.py`
    # pins so this pair cannot quietly stop matching the list.
    #
    # NTGLUED makes it a one-shot: without it, a query ending in a lone
    # initial would come back here with TOKLEN still 1 and loop forever.
    b.label("NT_DONE")
    b.ld_a_mem_label("TOKLEN")
    b.cp_n(1)
    b.jr_nz("NT_RET")
    b.ld_a_mem_label("NTGLUED")
    b.or_a()
    b.jr_nz("NT_RET")
    b.ld_a_mem_label("TOKBUF")
    b.cp_n(ord("a"))
    b.jr_z("NT_RET")
    b.cp_n(ord("i"))
    b.jr_z("NT_RET")
    b.ld_a_n(1)
    b.ld_mem_label_a("NTGLUED")
    b.jr("NT_SKIP")

    b.label("NT_RET")
    b.ld_a_mem_label("TOKLEN")
    b.ret()

    # TOK_CHAR: A = INPBUF[TOKPOS]
    b.label("TOK_CHAR")
    b.ld_hl_label("INPBUF")
    b.ld_de_nn(0)
    b.ld_a_mem_label("TOKPOS")
    b.ld_e_a()
    b.add_hl_de()
    b.ld_a_hl()
    b.ret()

    b.label("TOK_ADVANCE")
    b.ld_a_mem_label("TOKPOS")
    b.inc_a()
    b.ld_mem_label_a("TOKPOS")
    b.ret()

    # ALNUM: carry set if A is a letter or digit.
    b.label("ALNUM")
    b.cp_n(ord("0"))
    b.jr_c("AN_NO")
    b.cp_n(ord("9") + 1)
    b.jr_c("AN_YES")
    b.cp_n(ord("A"))
    b.jr_c("AN_NO")
    b.cp_n(ord("Z") + 1)
    b.jr_c("AN_YES")
    b.cp_n(ord("a"))
    b.jr_c("AN_NO")
    b.cp_n(ord("z") + 1)
    b.jr_c("AN_YES")
    b.label("AN_NO")
    b.or_a()                         # clear carry
    b.ret()
    b.label("AN_YES")
    b.scf()
    b.ret()

    b.label("LOWER")
    b.cp_n(ord("A"))
    b.ret_c()
    b.cp_n(ord("Z") + 1)
    b.ret_nc()
    b.add_a_n(0x20)
    b.ret()

    # HASH: TOKBUF/TOKLEN -> HL, h = h*31 + c masked to the bucket count.
    # 31 is (h << 5) - h, so this is five adds and a subtract per character.
    # The character count lives in memory, not in B: the multiply needs BC for
    # the shifted copy, so a DJNZ counter would be destroyed on the first pass.
    b.label("HASH")
    b.ld_hl_nn(0)
    b.ld_a_mem_label("TOKLEN")
    b.or_a()
    b.ret_z()
    b.ld_mem_label_a("HCNT")
    b.ld_ix_label("TOKBUF")

    b.label("H_LP")
    b.ld_mem_label_hl("HTMP")
    for _ in range(5):
        b.add_hl_hl()                # h << 5
    b.ld_bc_mem_label("HTMP")
    b.or_a()
    b.sbc_hl_bc()                    # ... minus h, so h * 31
    b.ld_a_ixd(0)
    b.ld_bc_nn(0)
    b.ld_c_a()
    b.add_hl_bc()                    # ... plus the character

    # Mask to the bucket count. A power of two, so this is one AND on the top
    # byte rather than a 24-bit operation the eZ80 does not have.
    b.ld_mem_label_hl("HTMP")
    b.ld_a_mem_label("HTMP", 2)
    b.and_n(BUCKET_MASK_HI)
    b.ld_mem_label_a("HTMP", 2)
    b.ld_hl_mem_label("HTMP")

    b.inc_ix()
    b.ld_a_mem_label("HCNT")
    b.dec_a()
    b.ld_mem_label_a("HCNT")
    b.jr_nz("H_LP")
    b.ret()

    _emit_score_term(b, acc_base)
    _emit_report(b, num_docs, acc_base, pages,
                 oracle is not None or world is not None,
                 compose is not None)
    if compose is not None:
        _emit_compose(b, compose)
    if oracle is not None or world is not None:
        _emit_ambig(b, world)
    if oracle is not None:
        _emit_oracle(b, oracle, world)
        if oracle.names_name is not None:
            import buildnames

            buildnames.emit_lookup(
                b, oracle.num_names, oracle.num_edges, oracle.forward_at,
                buildnames.labels_for(oracle.relations),
                notice_label="NOTICE" if world is not None else None,
                resolve_label="WHO_LOOKUP" if world is not None else None)
            if world is not None:
                import buildtestimony
                import buildwho

                buildwho.emit_lookup_hook(b)

                buildtestimony.emit_testimony(
                    b, oracle.relations, oracle.forward_at, oracle.num_edges)
        _emit_classifier(b, oracle)
    _emit_console(b, complete=world is not None)
    if world is not None:
        # The world's turn, entered with a line already in INPBUF. `TURN` is
        # the label everything in `buildif` jumps to when it is done, and here
        # it is the way back into this program's loop.
        b.label("WORLD_TURN")
        buildif.emit_dispatch(b, quit_label="QUIT")
        b.label("TURN")
        b.jp("MAINLOOP")
        # `CONSULT <thing>` puts the thing's subject in INPBUF and comes out
        # here, which is the same place a line typed at the screen goes. The
        # player never sat down: they held up a piece of paper and the archive
        # read it.
        buildif.emit_world_routines(
            b, world, ask_label="ML_ASK",
            testify_label=("TS_ENTRY" if oracle is not None
                           and oracle.names_name is not None else None),
            away_label=("PR_AWAY" if oracle is not None
                        and oracle.names_name is not None
                        and "lives_at" in oracle.relations
                        and "shift_is" in oracle.relations else None))
        buildif.emit_world_tables(b, world)
        _emit_notice(b, world)
        b.label("LEAVEWORD")
        for word in ("LEAVE", "STAND", "STOP"):
            b.db(len(word))
            b.ascii(word)
            b.db(0)
        b.db(0)

    _emit_data(b, num_docs, acc_base, pages, index_name, text_name)
    if world is not None:
        buildif.emit_world_ram(b, world, shared_console=True)
    if oracle is not None:
        _emit_classifier_data(b, oracle)

    top = b.org + len(b.code)
    scratch = scratch_base(num_docs)
    assert top <= scratch, (
        f"the image reaches {top:06X}h but the unpacking buffers start at "
        f"{scratch:06X}h; the corpus is too large to score in SRAM - "
        f"{num_docs:,} articles against a limit of "
        f"{max_docs(fixed_bytes(num_docs, len(b.code))):,} for this image")
    b.accumulator = acc_base
    b.num_docs = num_docs
    return b


def _emit_clear_acc(b: EZ80Builder, num_docs: int, acc_base: int,
                    pages: int) -> None:
    """Zero the pages the previous query touched, and their flags.

    A whole-corpus memset is ~284,000 stores; scoring touches a handful of
    256-article pages for a typical lookup. Walking the page table and
    clearing only flagged pages is the same resulting state - every article
    byte is zero and so is every flag - for a fraction of the stores. A
    flagged page's flag is reset as it is cleared, so the table needs no
    pass of its own.
    """
    acc_end = acc_base + num_docs
    b.label("CLEAR_ACC")
    b.ld_iy_label("PAGE_TAB")
    b.ld_hl_nn(pages)
    b.ld_mem_label_hl("PGLEFT")
    b.ld_hl_nn(acc_base)
    b.ld_mem_label_hl("PACC")

    b.label("CA_PAGE")
    b.ld_a_iyd(0)
    b.or_a()
    b.jr_z("CA_NEXT")

    # A flagged page: reset its flag, then clear min(256, remaining) bytes -
    # the final page may be short, and writing past the accumulator would
    # reach the stack margin.
    b.xor_a()
    b.ld_iyd_a(0)
    b.ld_hl_nn(acc_end)
    b.ld_de_mem_label("PACC")
    b.or_a()
    b.sbc_hl_de()                    # HL = articles from this page to the end
    b.ld_de_nn(256)
    b.ld_bc_nn(256)
    b.push_hl()
    b.or_a()
    b.sbc_hl_de()
    b.pop_hl()
    b.jr_nc("CA_HAVE")               # a full page survives
    b.push_hl()
    b.pop_bc()                       # the last page: only its remainder
    b.label("CA_HAVE")
    b.ld_hl_mem_label("PACC")
    b.ld_de_mem_label("PACC")
    b.inc_de()
    b.ld_hl_n(0)                     # the first byte, propagated by the LDIR
    b.dec_bc()
    b.ld_a_b()
    b.or_c()
    b.jr_z("CA_NEXT")                # a one-article page needs no copy
    b.ldir()

    b.label("CA_NEXT")
    b.ld_hl_mem_label("PACC")
    b.ld_bc_nn(256)
    b.add_hl_bc()
    b.ld_mem_label_hl("PACC")
    b.inc_iy()
    b.ld_hl_mem_label("PGLEFT")
    b.ld_de_nn(1)
    b.or_a()
    b.sbc_hl_de()
    b.ld_mem_label_hl("PGLEFT")
    b.jp_nz("CA_PAGE")
    b.ret()


def _emit_score_term(b: EZ80Builder, acc_base: int) -> None:
    """Look one term up and add its postings into the accumulator."""
    b.label("SCORE_TERM")
    b.call("HASH")

    # Seek to the bucket's slot in the table: header + 4 * bucket.
    b.add_hl_hl()
    b.add_hl_hl()                    # 4 bytes per entry
    b.ld_bc_nn(TABLE_AT)
    b.add_hl_bc()
    b.ld_mem_label_hl("SEEKOFF")
    b.xor_a()
    b.ld_mem_label_a("SEEKOFF", 3)
    b.ld_a_mem_label("IDXH")
    b.ld_c_a()
    b.call("SEEK")

    b.ld_a_mem_label("IDXH")
    b.ld_c_a()
    b.ld_hl_label("IOBUF")
    b.ld_de_nn(4)
    b.call("READ")

    # A zero offset means nothing was ever hashed here.
    b.ld_hl_mem_label("IOBUF")
    b.ld_a_mem_label("IOBUF", 3)
    b.or_a()
    b.jr_nz("ST_GO")
    b.ld_de_nn(0)
    b.or_a()
    b.sbc_hl_de()
    b.ret_z()
    b.ld_hl_mem_label("IOBUF")

    b.label("ST_GO")
    b.ld_mem_label_hl("SEEKOFF")
    b.ld_a_mem_label("IOBUF", 3)
    b.ld_mem_label_a("SEEKOFF", 3)

    # Walk the chain: length, term, posting count, postings.
    b.label("ST_CHAIN")
    b.ld_a_mem_label("IDXH")
    b.ld_c_a()
    b.call("SEEK")
    b.ld_a_mem_label("IDXH")
    b.ld_c_a()
    b.ld_hl_label("IOBUF")
    b.ld_de_nn(MAX_TOKEN_LEN + 8)
    b.call("READ")

    b.ld_a_mem_label("IOBUF")
    b.or_a()
    b.ret_z()                        # end of chain, term is not indexed

    # Same length as the token? If not it cannot be the same word.
    b.ld_c_a()
    b.ld_a_mem_label("TOKLEN")
    b.sub_c()
    b.jr_nz("ST_SKIP")

    b.ld_hl_label("IOBUF", 1)
    b.ld_de_label("TOKBUF")
    b.ld_a_mem_label("TOKLEN")
    b.ld_b_a()
    b.label("ST_CMP")
    b.ld_a_hl()
    b.ld_c_a()
    b.ld_a_de()
    b.sub_c()
    b.jr_nz("ST_SKIP")
    b.inc_hl()
    b.inc_de()
    b.djnz("ST_CMP")
    b.jp("ST_MATCH")

    # A different word in the same bucket - a hash collision. Step over its
    # header and postings and keep walking rather than scoring the wrong docs.
    b.label("ST_SKIP")
    b.call("ST_ADVANCE")
    b.jr("ST_CHAIN")

    b.label("ST_MATCH")
    b.ld_a_mem_label("NSCORED")
    b.inc_a()
    b.ld_mem_label_a("NSCORED")
    b.call("ST_COUNT")               # DF into (NPOST), payload start into SEEKOFF
    b.jp("ST_STREAM")

    # ST_ADVANCE / ST_COUNT: header is 1 + len + 3, payload is 4 * df.
    b.label("ST_COUNT")
    b.ld_a_mem_label("IOBUF")
    b.ld_hl_nn(0)
    b.ld_l_a()
    # The header is length(1) + term(length) + count(3), so the count sits at
    # IOBUF + 1 + length - not +4, which would read three bytes of postings.
    b.ld_de_label("IOBUF", 1)
    b.add_hl_de()
    b.push_hl()
    b.pop_ix()
    b.ld_hl_ixd(0)                   # the 24-bit posting count
    b.ld_mem_label_hl("NPOST")

    b.ld_a_mem_label("IOBUF")
    b.ld_hl_nn(4)
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()                    # 1 + len + 3
    b.ld_de_mem_label("SEEKOFF")
    b.add_hl_de()
    b.ld_mem_label_hl("SEEKOFF")
    b.jp_nc("STC_OK")
    b.ld_a_mem_label("SEEKOFF", 3)
    b.inc_a()
    b.ld_mem_label_a("SEEKOFF", 3)
    b.label("STC_OK")
    b.ret()

    b.label("ST_ADVANCE")
    b.call("ST_COUNT")
    # Then skip the payload. It is a byte count now rather than a posting
    # count, which is the whole reason the header carries bytes: once postings
    # vary in width, a count no longer says how far a colliding term reaches.
    b.ld_hl_mem_label("NPOST")
    b.ld_de_mem_label("SEEKOFF")
    b.add_hl_de()
    b.ld_mem_label_hl("SEEKOFF")
    b.jp_nc("STA_OK")
    b.ld_a_mem_label("SEEKOFF", 3)
    b.inc_a()
    b.ld_mem_label_a("SEEKOFF", 3)
    b.label("STA_OK")
    b.ret()

    # Stream the postings in blocks, adding each weight into its slot.
    #
    # A posting is a tag byte and one to three gap bytes, so unlike the flat
    # four it replaced it can straddle the end of a block. Rather than stitch
    # one across the boundary, the file cursor advances by the bytes that held
    # *whole* postings and the straggler is read again at the head of the next
    # block. That re-reads at most three bytes per CHUNK, and cannot stall: the
    # first posting of a block always fits, because a block is either a whole
    # CHUNK - far longer than any posting - or the last few bytes of a payload
    # that ends on a posting boundary by construction.
    b.label("ST_STREAM")
    b.ld_hl_nn(0)
    b.ld_mem_label_hl("RUNDOC")      # every gap is measured from zero

    b.label("STS_BLOCK")
    b.ld_hl_mem_label("NPOST")       # payload bytes still unread
    b.ld_de_nn(0)
    b.or_a()
    b.sbc_hl_de()
    b.ret_z()

    b.ld_hl_mem_label("NPOST")
    b.ld_de_nn(CHUNK)
    b.or_a()
    b.sbc_hl_de()
    b.jr_c("STS_PART")
    b.ld_hl_nn(CHUNK)
    b.jr("STS_HAVE")
    b.label("STS_PART")
    b.ld_hl_mem_label("NPOST")
    b.label("STS_HAVE")
    b.ld_mem_label_hl("NTHIS")

    b.ld_a_mem_label("IDXH")
    b.ld_c_a()
    b.call("SEEK")
    b.ld_a_mem_label("IDXH")
    b.ld_c_a()
    b.ld_hl_label("IOBUF")
    b.ld_de_mem_label("NTHIS")
    b.call("READ")

    # Add each (gap, weight) into the accumulator, saturating at 255, and flag
    # the article's 256-doc page so the clear and report passes visit only
    # pages this query touched.
    b.ld_ix_label("IOBUF")
    b.ld_hl_mem_label("NTHIS")
    b.ld_mem_label_hl("NLEFT")
    b.ld_hl_nn(0)
    b.ld_mem_label_hl("CONSUMED")

    b.label("STS_ONE")
    b.ld_hl_mem_label("NLEFT")
    b.ld_de_nn(0)
    b.or_a()
    b.sbc_hl_de()
    b.jp_z("STS_NEXT")

    # Bits 5 and 6 of the tag hold one less than the gap's width, so the three
    # cases are two compares - no shift, and no arithmetic at all.
    b.ld_a_ixd(0)
    b.and_n(0x60)
    b.jp_z("STS_W1")
    b.cp_n(0x20)
    b.jp_z("STS_W2")

    b.ld_hl_mem_label("NLEFT")       # a three-byte gap: four bytes in all
    b.ld_de_nn(4)
    b.or_a()
    b.sbc_hl_de()
    b.jp_c("STS_NEXT")
    b.ld_hl_ixd(1)
    b.ld_de_nn(4)
    b.jp("STS_GAP")

    b.label("STS_W2")
    b.ld_hl_mem_label("NLEFT")
    b.ld_de_nn(3)
    b.or_a()
    b.sbc_hl_de()
    b.jp_c("STS_NEXT")
    b.ld_hl_nn(0)
    b.ld_l_ixd(1)
    b.ld_h_ixd(2)
    b.ld_de_nn(3)
    b.jp("STS_GAP")

    b.label("STS_W1")
    b.ld_hl_mem_label("NLEFT")
    b.ld_de_nn(2)
    b.or_a()
    b.sbc_hl_de()
    b.jp_c("STS_NEXT")
    b.ld_hl_nn(0)
    b.ld_l_ixd(1)
    b.ld_de_nn(2)

    # HL is the gap and DE the posting's size. The running total is the whole
    # of the decoding: an add, which is what this card has always been willing
    # to pay for.
    b.label("STS_GAP")
    b.push_de()
    b.ex_de_hl()
    b.ld_hl_mem_label("RUNDOC")
    b.add_hl_de()
    b.ld_mem_label_hl("RUNDOC")

    b.ld_de_nn(0)
    b.ld_a_mem_label("RUNDOC", 1)
    b.ld_e_a()
    b.ld_a_mem_label("RUNDOC", 2)
    b.ld_d_a()
    b.ld_hl_label("PAGE_TAB")
    b.add_hl_de()
    b.ld_hl_n(1)

    b.ld_hl_mem_label("RUNDOC")
    b.ld_bc_nn(acc_base)
    b.add_hl_bc()
    b.push_hl()
    b.pop_iy()
    b.ld_a_iyd(0)
    b.ld_c_a()
    b.ld_a_ixd(0)
    b.and_n(MAX_WEIGHT)              # the five bits the tag shares
    b.add_a_c()
    b.jr_nc("STS_STORE")
    b.ld_a_n(255)                    # saturate rather than wrap
    b.label("STS_STORE")
    b.ld_iyd_a(0)

    b.pop_de()                       # the posting's size, kept across the above
    b.push_ix()
    b.pop_hl()
    b.add_hl_de()
    b.push_hl()
    b.pop_ix()
    b.ld_hl_mem_label("NLEFT")
    b.or_a()
    b.sbc_hl_de()
    b.ld_mem_label_hl("NLEFT")
    b.ld_hl_mem_label("CONSUMED")
    b.add_hl_de()
    b.ld_mem_label_hl("CONSUMED")
    b.jp("STS_ONE")

    # Only the bytes that held whole postings. Anything left is the front of
    # one that straddles, and the next block starts there rather than after it.
    b.label("STS_NEXT")
    b.ld_hl_mem_label("SEEKOFF")
    b.ld_de_mem_label("CONSUMED")
    b.add_hl_de()
    b.ld_mem_label_hl("SEEKOFF")
    b.jp_nc("STS_NC")
    b.ld_a_mem_label("SEEKOFF", 3)
    b.inc_a()
    b.ld_mem_label_a("SEEKOFF", 3)
    b.label("STS_NC")
    b.ld_hl_mem_label("NPOST")
    b.ld_de_mem_label("CONSUMED")
    b.or_a()
    b.sbc_hl_de()
    b.ld_mem_label_hl("NPOST")
    b.jp("STS_BLOCK")


#: Watch row: article id, the topic it is about, what asking costs, the text
#: to print while the topic is sealed, and the text to print while it is
#: altered. Eleven bytes, in the image; which text, if either, is two bytes
#: of overlay the rules move.
WATCH_STRIDE = 3 + 1 + 1 + 3 + 3
#: Ends the watch table. No article can have this id - a 24-bit count of
#: articles would have exhausted SRAM a hundred times over first.
WATCH_END = 0xFFFFFF


def _emit_notice(b: EZ80Builder, world: libworld.World) -> None:
    """What the world makes of a question, between the scan and the answer.

    Three things, in one pass over a table that is usually a dozen rows:

        the topic       marked asked, so `C_ASKED` can read it
        the attention   added, so `C_HEAT` can read it
        the seal        printed instead of the record, if there is one

    ## Why this is the hook rather than the classifier

    The obvious place to notice a question is where the question is
    understood. It is the wrong place. `liboracle` gets the relation right
    84.0% of the time on phrasings it has not seen, and a plot that advanced
    only when the classifier agreed would stall one time in six for reasons
    the player cannot see or act on.

    The *document* is not a guess in the same way. BM25 over titles resolves
    the entity without help - `liboracle.entity` says why, and it is that the
    mention carries the rare words while the frame around it is discounted to
    nothing. So the plot hangs off which article was reached, which is the
    reliable half of the machine, and the classifier is left doing the job it
    is measured at.

    ## Why a seal is a clue rather than a wall

    A censored topic is still marked asked and still charged. The archive
    refusing to answer is a thing the player learned, and `data/silo/plant.py`
    already established the principle for the corpus: a record that is wrong
    in a fixed, discoverable way is interesting, and one that is unreliable at
    random is noise. A seal is that, made visible.
    """
    rows = [(doc, index, entry.heat)
            for index, entry in enumerate(world.topics)
            for doc in entry.docs]

    b.label("NOTICE")
    b.ld_a_mem_label("BESTSC")
    b.or_a()
    b.jp_z("NT_QUIET")               # nothing matched: not about anything
    # Anything that matched is logged, whether or not the world watches it.
    # `LOGTOP` is the topic for the log, and 0xFF is a question about
    # something the world has no name for - which the archive still saw.
    b.ld_a_n(0xFF)
    b.ld_mem_label_a("LOGTOP")
    if not rows:
        b.jr("NT_NONE")
    else:
        b.ld_ix_label("WATCH")

        b.label("NT_LP")
        b.ld_hl_ixd(0)
        b.ld_de_nn(WATCH_END)
        b.or_a()
        b.sbc_hl_de()
        b.jr_z("NT_NONE")
        b.ld_hl_ixd(0)
        b.ld_de_mem_label("BESTID")
        b.or_a()
        b.sbc_hl_de()
        b.jr_z("NT_HIT")
        b.ld_de_nn(WATCH_STRIDE)
        b.add_ix_de()
        b.jr("NT_LP")

        b.label("NT_HIT")
        b.ld_a_ixd(3)
        b.ld_mem_label_a("ASKTOP")
        b.ld_mem_label_a("LOGTOP")
        b.call("MARK_ASKED")
        b.ld_a_ixd(4)
        b.or_a()
        b.jr_z("NT_STATE")
        b.call("ADDHEAT")

        # What the archive does with the record is state, not a table: the
        # row carries both texts and the two overlay bytes say which, if
        # either, is printed instead of the article. A seal wins over an
        # alteration, because a record that is closed cannot also be read
        # wrong.
        b.label("NT_STATE")
        b.ld_a_ixd(3)
        b.call("SEALEDPTR")
        b.ld_a_hl()
        b.or_a()
        b.jr_z("NT_ALT")
        b.ld_hl_ixd(5)               # the seal text
        b.jr("NT_SAY")

        b.label("NT_ALT")
        b.ld_a_ixd(3)
        b.call("ALTEREDPTR")
        b.ld_a_hl()
        b.or_a()
        b.jr_z("NT_NONE")
        b.ld_hl_ixd(8)               # the record as the Voice has it read

        b.label("NT_SAY")
        b.push_hl()
        b.call("PRNL")
        b.pop_hl()
        b.call("PRWRAP")
        b.call("PRNL")
        b.call("LOGAPPEND")          # a sealed question is still a question
        b.ld_a_n(1)
        b.ret()

    b.label("NT_NONE")
    b.call("LOGAPPEND")
    b.xor_a()
    b.ret()

    # Nothing matched: not about anything the card holds, which makes it
    # exactly the question worth keeping the words of. Not logged - the log
    # is what the archive was asked about, and this was about nothing.
    b.label("NT_QUIET")
    b.call("ASKAPPEND")
    b.xor_a()
    b.ret()

    if not rows:
        return
    b.label("WATCH")
    for doc, index, heat in rows:
        b.d24(doc)
        b.db(index)
        b.db(heat)
        entry = world.topics[index]
        b.fixup_word(f"SEAL{index}" if entry.censor is not None else "SEALDEF")
        if entry.alter is None:
            b.d24(0)                 # never followed: `check` refuses ALTER
        else:
            b.fixup_word(f"ALT{index}")
    b.d24(WATCH_END)

    b.label("SEALDEF")
    b.ascii(world.seal)
    b.db(0)
    for index, entry in enumerate(world.topics):
        if entry.censor is not None:
            b.label(f"SEAL{index}")
            b.ascii(entry.censor)
            b.db(0)
        if entry.alter is not None:
            b.label(f"ALT{index}")
            b.ascii(entry.alter)
            b.db(0)


def _emit_report(b: EZ80Builder, num_docs: int, acc_base: int,
                 pages: int, split_report: bool = False,
                 compose: bool = False) -> None:
    """Find the best three scores and print their articles.

    Pages the query never touched hold only zeros, so the scan walks the page
    table and skips unflagged pages wholesale instead of reading 277KB to find
    a handful of nonzero bytes. Order is unchanged - pages in order, articles
    in order within a page - so first-wins ties still match libsearch.
    """
    b.label("REPORT")
    for k in range(TOP_K):
        b.ld_hl_nn(0)
        b.ld_mem_label_hl("BESTID", 3 * k)
        b.xor_a()
        b.ld_mem_label_a("BESTSC", k)

    b.ld_iy_label("PAGE_TAB")
    b.ld_hl_nn(pages)
    b.ld_mem_label_hl("PGLEFT")
    b.ld_hl_nn(acc_base)
    b.ld_mem_label_hl("PACC")
    b.ld_hl_nn(0)
    b.ld_mem_label_hl("SCANID")

    b.label("RP_PAGE")
    b.ld_a_iyd(0)
    b.or_a()
    b.jr_nz("RP_DOCPG")

    # An unflagged page is all zeros: skip its 256 articles. The final page
    # may be short, so the skip stops at num_docs, not at a page boundary.
    b.ld_hl_mem_label("SCANID")
    b.ld_de_nn(256)
    b.add_hl_de()
    b.ld_mem_label_hl("SCANID")
    b.ld_de_nn(num_docs)
    b.or_a()
    b.sbc_hl_de()
    b.jp_nc("RP_SCANNED")            # skipped past the final article
    b.jr("RP_PNXT")

    # A flagged page: scan it byte by byte. B counts a full page's 256
    # articles (DJNZ counts 256 from zero); the SCANID check inside ends the
    # final, partial page exactly.
    b.label("RP_DOCPG")
    b.ld_hl_mem_label("PACC")
    b.push_hl()
    b.pop_ix()
    b.ld_b_n(0)

    b.label("RP_SCAN")
    b.ld_a_ixd(0)
    b.or_a()
    b.jr_z("RP_NEXT")
    b.call("RP_OFFER")

    b.label("RP_NEXT")
    b.ld_hl_mem_label("SCANID")
    b.ld_de_nn(1)
    b.add_hl_de()
    b.ld_mem_label_hl("SCANID")
    b.ld_de_nn(num_docs)
    b.or_a()
    b.sbc_hl_de()
    b.jp_z("RP_SCANNED")             # RP_OFFER sits between, past JR range
    b.inc_ix()
    b.djnz("RP_SCAN")

    b.label("RP_PNXT")
    b.ld_hl_mem_label("PACC")
    b.ld_bc_nn(256)
    b.add_hl_bc()
    b.ld_mem_label_hl("PACC")
    b.inc_iy()
    b.ld_hl_mem_label("PGLEFT")
    b.ld_de_nn(1)
    b.or_a()
    b.sbc_hl_de()
    b.ld_mem_label_hl("PGLEFT")
    b.jp_nz("RP_PAGE")
    b.jp("RP_SCANNED")               # unreached: the SCANID checks fire first

    # RP_OFFER: A is a score, (SCANID) its document. Insert if it beats one.
    b.label("RP_OFFER")
    for k in range(TOP_K):
        b.ld_c_a()
        b.ld_a_mem_label("BESTSC", k)
        b.cp_c()
        b.ld_a_c()
        b.jr_nc(f"RP_NEXT{k}")
        # Shift the tail down, then take this slot.
        for j in range(TOP_K - 1, k, -1):
            b.ld_hl_mem_label("BESTID", 3 * (j - 1))
            b.ld_mem_label_hl("BESTID", 3 * j)
            b.ld_a_mem_label("BESTSC", j - 1)
            b.ld_mem_label_a("BESTSC", j)
        b.ld_a_c()
        b.ld_mem_label_a("BESTSC", k)
        b.ld_hl_mem_label("SCANID")
        b.ld_mem_label_hl("BESTID", 3 * k)
        b.ret()
        b.label(f"RP_NEXT{k}")
    b.ret()

    # The scan ends here. An oracle wants the best document without the
    # listing - it prints a fact when it has one - so `split_report` cuts
    # REPORT in two at this line. Without it the label costs no bytes and
    # the scan falls through into the listing exactly as before.
    b.label("RP_SCANNED")
    if split_report:
        b.ret()

    b.label("RP_SHOW")
    b.ld_a_mem_label("BESTSC")
    b.or_a()
    b.jr_nz("RP_LIST")
    b.ld_hl_label("MSGNONE")
    b.call("PRSTR")
    b.ret()

    b.label("RP_LIST")
    b.xor_a()
    b.ld_mem_label_a("SHOWN")

    b.label("RP_ITEM")
    b.ld_a_mem_label("SHOWN")
    b.cp_n(TOP_K)
    b.ret_nc()
    b.ld_hl_label("BESTSC")
    b.ld_de_nn(0)
    b.ld_a_mem_label("SHOWN")
    b.ld_e_a()
    b.add_hl_de()
    b.ld_a_hl()
    b.or_a()
    b.ret_z()                        # fewer than three matched

    b.call("SHOW_ONE")
    b.ld_a_mem_label("SHOWN")
    b.inc_a()
    b.ld_mem_label_a("SHOWN")
    b.jr("RP_ITEM")

    # SHOW_ONE: read the article whose id is BESTID[SHOWN] and print it.
    b.label("SHOW_ONE")
    b.ld_hl_label("BESTID")
    b.ld_a_mem_label("SHOWN")
    b.ld_bc_nn(0)
    b.ld_c_a()
    b.add_hl_bc()
    b.add_hl_bc()
    b.add_hl_bc()                    # 3 bytes per id
    b.push_hl()
    b.pop_ix()
    b.ld_hl_ixd(0)
    b.call("READ_ARTICLE")

    b.call("PRNL")
    b.ld_hl_label("TEXTBUF")
    b.call("PRSTR")                  # the title, up to its NUL
    b.call("PRNL")
    # The lead follows immediately after that NUL.
    b.ld_hl_label("TEXTBUF")
    b.label("SO_FIND")
    b.ld_a_hl()
    b.inc_hl()
    b.or_a()
    b.jr_nz("SO_FIND")
    if compose:
        # A lead that is a template id is written in place, over the id.
        b.ld_a_hl()
        b.cp_n(libcompose.FIRST_MARKER)
        b.jr_c("SO_PLAIN")           # NUL: an empty lead
        b.cp_n(libcompose.LAST_MARKER + 1)
        b.jr_nc("SO_PLAIN")
        b.push_hl()
        b.call("COMPOSE")
        b.pop_hl()
        b.label("SO_PLAIN")
    b.call("PRWRAP")                 # the lead, broken between words
    b.call("PRNL")
    b.ret()

    # READ_TITLE: HL is a document id; leave its title alone in TEXTBUF.
    # `MAX_PACKED_TITLE` bytes rather than a CHUNK, and one NUL rather than
    # two, because a record listing reads a title an edge and a whole chunk
    # each would cost a lookup six questions' worth of card. `libsearch`
    # refuses a title that packs past what this reads.
    b.label("READ_TITLE")
    b.ld_a_n(1)
    b.ld_mem_label_a("NULSEEN")
    b.ld_de_nn(MAX_PACKED_TITLE)
    b.ld_mem_label_de("RA_LEN")
    b.jr("RA_GO")

    # READ_ARTICLE: HL is a document id; leave its title and lead in TEXTBUF.
    # Split out of SHOW_ONE because an oracle wants the title of an article it
    # walked to, which is not one of the three the search scored.
    b.label("READ_ARTICLE")
    b.ld_a_n(2)
    b.ld_mem_label_a("NULSEEN")      # a title and a lead
    b.ld_de_nn(CHUNK)
    b.ld_mem_label_de("RA_LEN")
    b.label("RA_GO")
    # The offset table sits after the pair table, whose size depends on the
    # corpus - so the base is read from the card at startup rather than built
    # in. A binary that knew it would need rebuilding whenever the text did.
    b.add_hl_hl()
    b.add_hl_hl()
    b.ld_de_mem_label("DATBASE")
    b.add_hl_de()
    b.ld_mem_label_hl("SEEKOFF")
    b.xor_a()
    b.ld_mem_label_a("SEEKOFF", 3)
    b.ld_a_mem_label("DATH")
    b.ld_c_a()
    b.call("SEEK")
    b.ld_a_mem_label("DATH")
    b.ld_c_a()
    b.ld_hl_label("IOBUF")
    b.ld_de_nn(4)
    b.call("READ")

    b.ld_hl_mem_label("IOBUF")
    b.ld_mem_label_hl("SEEKOFF")
    b.ld_a_mem_label("IOBUF", 3)
    b.ld_mem_label_a("SEEKOFF", 3)
    b.ld_a_mem_label("DATH")
    b.ld_c_a()
    b.call("SEEK")
    b.ld_a_mem_label("DATH")
    b.ld_c_a()
    b.ld_hl_label("PACKBUF")
    b.ld_de_mem_label("RA_LEN")
    b.call("READ")
    # Fall through: what came off the card is packed, and everything
    # downstream wants a title and a lead it can print.

    # UNPACK: PACKBUF -> TEXTBUF, stopping once NULSEEN NULs have been
    # written - the caller says whether that is a title or a title and a
    # lead. A byte with a zero length in the table stands for itself;
    # anything else is a block move out of the expansion blob. No shifts, no
    # escape, no recursion - the codes are byte values the corpus never uses,
    # so a literal can never be mistaken for one.
    b.label("UNPACK")
    b.ld_ix_label("PACKBUF")
    b.ld_iy_label("TEXTBUF")

    b.label("UP_ONE")
    b.ld_a_ixd(0)
    b.inc_ix()

    # PAIRTAB + 3 * A: the offset and length this byte stands for.
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.push_hl()
    b.pop_de()
    b.add_hl_hl()
    b.add_hl_de()                    # 3 * A
    b.ld_de_label("PAIRTAB")
    b.add_hl_de()
    b.push_hl()
    b.pop_bc()                       # BC -> this byte's slot

    b.ld_hl_nn(0)
    b.ld_l_a()                       # keep the byte itself
    b.push_hl()
    b.push_bc()
    b.pop_hl()
    b.ld_de_nn(2)
    b.add_hl_de()
    b.ld_a_hl()                      # the length
    b.or_a()
    b.jr_nz("UP_PAIR")

    # A literal. Copy it, and stop once the second NUL has gone out.
    b.pop_hl()
    b.ld_a_l()
    b.ld_iyd_a(0)
    b.inc_iy()
    b.or_a()
    b.jr_nz("UP_ONE")
    b.ld_a_mem_label("NULSEEN")
    b.dec_a()
    b.ld_mem_label_a("NULSEEN")
    b.or_a()
    b.jr_nz("UP_ONE")
    b.ret()

    b.label("UP_PAIR")
    b.pop_hl()                       # discard the byte; the table has it now
    # The length has to wait on the stack rather than go straight into C: BC
    # still holds the slot pointer, and C is its low byte.
    b.push_af()
    b.push_bc()
    b.pop_hl()
    b.ld_de_nn(0)
    b.ld_e_hl()
    b.inc_hl()
    b.ld_d_hl()                      # DE = offset into the blob
    b.ld_hl_label("BLOBBUF")
    b.add_hl_de()
    b.pop_af()
    b.ld_c_a()                       # C = length, and it is never zero here

    b.label("UP_COPY")
    b.ld_a_hl()
    b.ld_iyd_a(0)
    b.inc_iy()
    b.inc_hl()
    b.dec_c()
    b.jr_nz("UP_COPY")
    b.jr("UP_ONE")

    # LOADPAIRS: the expansion table off the card, once, into RAM. Also settles
    # where the offset table starts, which is the only thing about WIKI.DAT
    # whose position depends on the corpus.
    b.label("LOADPAIRS")
    b.ld_hl_nn(0)
    b.ld_mem_label_hl("SEEKOFF")
    b.xor_a()
    b.ld_mem_label_a("SEEKOFF", 3)
    b.ld_a_mem_label("DATH")
    b.ld_c_a()
    b.call("SEEK")
    b.ld_a_mem_label("DATH")
    b.ld_c_a()
    b.ld_hl_label("IOBUF")
    b.ld_de_nn(len(TEXT_MAGIC) + 2)
    b.call("READ")

    b.ld_hl_label("IOBUF")
    b.ld_de_label("DATMAGIC")
    b.ld_b_n(len(TEXT_MAGIC))
    b.label("LP_CMP")
    b.ld_a_hl()
    b.ld_c_a()
    b.ld_a_de()
    b.sub_c()
    b.ret_nz()                       # A is nonzero: a card in the old layout
    b.inc_hl()
    b.inc_de()
    b.djnz("LP_CMP")

    b.ld_hl_nn(0)
    b.ld_a_mem_label("IOBUF", len(TEXT_MAGIC))
    b.ld_l_a()
    b.ld_a_mem_label("IOBUF", len(TEXT_MAGIC) + 1)
    b.ld_h_a()
    b.ld_mem_label_hl("BLOBLEN")

    b.ld_a_mem_label("DATH")
    b.ld_c_a()
    b.ld_hl_label("PAIRTAB")
    b.ld_de_nn(3 * 256)
    b.call("READ")
    b.ld_a_mem_label("DATH")
    b.ld_c_a()
    b.ld_hl_label("BLOBBUF")
    b.ld_de_mem_label("BLOBLEN")
    b.call("READ")

    # Where the offsets begin: the header, the table, the blob, and the
    # document count that follows them.
    b.ld_hl_mem_label("BLOBLEN")
    b.ld_de_nn(len(TEXT_MAGIC) + 2 + 3 * 256 + 4)
    b.add_hl_de()
    b.ld_mem_label_hl("DATBASE")
    b.xor_a()
    b.ret()


def _emit_compose(b: EZ80Builder, spec: libcompose.Spec) -> None:
    """COMPOSE: write the lead a template id stands for, over the id.

    HL is the lead's address in TEXTBUF, its first byte a template id, and the
    title is at TEXTBUF. Walks the template `libcompose.templates` describes -
    literal bytes copied, slot bytes below 0x20 filled from the title or the
    section table - and ends the text with a NUL. It reads what UNPACK left and
    nothing off the card, so a composed lead costs no seek.
    """
    parts = libcompose.templates(spec)
    b.label("COMPOSE")
    b.ld_mem_label_hl("CMP_DST")
    b.ld_a_hl()
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.push_hl()
    b.pop_de()
    b.add_hl_hl()
    b.add_hl_de()                    # x3, a pointer an id
    b.ld_de_label("CMP_TAB")
    b.add_hl_de()
    b.push_hl()
    b.pop_ix()
    b.ld_hl_ixd(0)                   # the template's bytes
    b.ld_de_mem_label("CMP_DST")

    b.label("CMP_LP")
    b.ld_a_hl()
    b.inc_hl()
    b.or_a()
    b.jp_z("CMP_END")
    b.cp_n(0x20)
    b.jr_c("CMP_SLOT")
    b.ld_de_a()
    b.inc_de()
    b.jr("CMP_LP")

    b.label("CMP_SLOT")
    b.push_hl()                      # the template, while a slot is filled
    b.cp_n(libcompose.Slot.TITLE)
    b.jp_z("CMP_TITLE")
    b.cp_n(libcompose.Slot.FIRST)
    b.jp_z("CMP_FIRST")
    b.cp_n(libcompose.Slot.LAST)
    b.jp_z("CMP_LAST")

    # SECTION: the title's first word as a number, then the table's range
    # holding it. Floors are small; ten times is shifts and adds.
    b.push_de()
    b.ld_hl_nn(0)
    b.ld_ix_label("TEXTBUF")
    b.label("CMP_NUM")
    b.ld_a_ixd(0)
    b.inc_ix()
    b.sub_n(ord("0"))
    b.cp_n(10)
    b.jr_nc("CMP_NUMD")
    b.push_hl()
    b.pop_bc()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_bc()
    b.add_hl_hl()                    # x10
    b.ld_bc_nn(0)
    b.ld_c_a()
    b.add_hl_bc()
    b.jr("CMP_NUM")
    b.label("CMP_NUMD")
    b.ld_mem_label_hl("CMP_VAL")
    b.ld_ix_label("CMP_SEC")
    b.ld_a_ixd(0)
    b.ld_b_a()                       # how many sections
    b.inc_ix()
    b.label("CMP_SLP")
    b.ld_hl_mem_label("CMP_VAL")
    b.ld_de_ixd(0)
    b.or_a()
    b.sbc_hl_de()
    b.jr_c("CMP_SNEXT")              # above this section
    b.ld_hl_ixd(3)
    b.ld_de_mem_label("CMP_VAL")
    b.or_a()
    b.sbc_hl_de()
    b.jr_c("CMP_SNEXT")              # below it
    b.ld_de_nn(6)
    b.add_ix_de()
    b.push_ix()
    b.pop_hl()
    b.pop_de()
    b.call("CMP_COPYZ")
    b.jp("CMP_NEXT")
    b.label("CMP_SNEXT")
    b.ld_de_nn(6)
    b.add_ix_de()
    b.label("CMP_SKIP")
    b.ld_a_ixd(0)
    b.inc_ix()
    b.or_a()
    b.jr_nz("CMP_SKIP")
    b.djnz("CMP_SLP")
    b.pop_de()                       # no section holds it: write nothing
    b.jp("CMP_NEXT")

    b.label("CMP_TITLE")
    b.ld_hl_label("TEXTBUF")
    b.call("CMP_COPYZ")
    b.jp("CMP_NEXT")

    b.label("CMP_FIRST")
    b.ld_hl_label("TEXTBUF")
    b.call("CMP_COPYF")
    b.jp("CMP_NEXT")

    b.label("CMP_LAST")
    b.ld_hl_label("TEXTBUF")
    b.push_hl()
    b.pop_bc()                       # where the last word began so far
    b.label("CMP_LW")
    b.ld_a_hl()
    b.inc_hl()
    b.or_a()
    b.jr_z("CMP_LC")
    b.cp_n(ord(" "))
    b.jr_nz("CMP_LW")
    b.push_hl()
    b.pop_bc()
    b.jr("CMP_LW")
    b.label("CMP_LC")
    b.push_bc()
    b.pop_hl()
    b.call("CMP_COPYZ")

    b.label("CMP_NEXT")
    b.pop_hl()
    b.jp("CMP_LP")

    b.label("CMP_END")
    b.xor_a()
    b.ld_de_a()
    b.ret()

    # CMP_COPYZ / CMP_COPYF: HL to DE up to a NUL, or up to a space as well.
    b.label("CMP_COPYZ")
    b.ld_a_hl()
    b.or_a()
    b.ret_z()
    b.ld_de_a()
    b.inc_hl()
    b.inc_de()
    b.jr("CMP_COPYZ")
    b.label("CMP_COPYF")
    b.ld_a_hl()
    b.or_a()
    b.ret_z()
    b.cp_n(ord(" "))
    b.ret_z()
    b.ld_de_a()
    b.inc_hl()
    b.inc_de()
    b.jr("CMP_COPYF")

    # The data: a pointer a template id, each template's bytes, and the
    # section table as a count and then (first, last, name) a section.
    b.label("CMP_TAB")
    for template in range(max(parts) + 1):
        b.fixup_word(f"CMP_T{template if template in parts else 0}")
    b.label("CMP_T0")
    b.db(0)
    for template, body in parts.items():
        b.label(f"CMP_T{template}")
        for part in body:
            if isinstance(part, str):
                b.ascii(part)
            else:
                b.db(int(part))
        b.db(0)
    b.label("CMP_SEC")
    b.db(len(spec.sections))
    for name, low, high in spec.sections:
        b.d24(low, high)
        b.ascii(name)
        b.db(0)
    for name in ("CMP_DST", "CMP_VAL"):
        b.label(name)
        b.ds24(1)


def _emit_ambig(b: EZ80Builder, world: libworld.World | None) -> None:
    """AMBIG: carry set when the search cannot tell its best two apart.

    A tie is the one verdict the scorer can give with no judgment in it:
    two records earned the same score from the same words, and there is
    nothing in the query that prefers either. The listing build shows all
    three and lets the reader choose, so it never needs this. An answer or a
    plot hook takes `BESTID[0]`, which on a tie is the lower id - a coin the
    player cannot see. So the machine names the tied records and asks
    instead, which is a Voice teaching its query language rather than
    guessing at it.

    Only an exact tie. A near miss is a judgment, and the score is quantized
    BM25 from `libsearch` - the host reference orders ties by id the same
    way `RP_OFFER` does, so the two agree on what tied.

    With a world the question is logged as about nothing, `0xFF`, since the
    archive did see it, and its words are kept: a query two records answer
    equally is one the author did not foresee.
    """
    b.label("AMBIG")
    b.ld_a_mem_label("BESTSC", 1)
    b.or_a()
    b.ret_z()                        # one match or none; OR left carry clear
    b.ld_c_a()
    b.ld_a_mem_label("BESTSC")
    b.cp_c()
    b.ret_nz()                       # strictly better; CP left carry clear
    b.call("PRNL")
    b.ld_hl_label("MSGAMBIG")
    b.call("PRSTR")
    b.xor_a()
    b.ld_mem_label_a("SHOWN")

    b.label("AM_ITEM")
    b.ld_a_mem_label("SHOWN")
    b.cp_n(TOP_K)
    b.jr_nc("AM_DONE")
    b.ld_hl_label("BESTSC")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()
    b.ld_a_hl()
    b.ld_c_a()
    b.ld_a_mem_label("BESTSC")
    b.cp_c()
    b.jr_nz("AM_DONE")               # scores descend: the first lower ends it
    b.ld_hl_label("BESTID")
    b.ld_a_mem_label("SHOWN")
    b.ld_bc_nn(0)
    b.ld_c_a()
    b.add_hl_bc()
    b.add_hl_bc()
    b.add_hl_bc()                    # 3 bytes per id
    b.push_hl()
    b.pop_ix()
    b.ld_hl_ixd(0)
    b.call("READ_TITLE")
    b.ld_hl_label("TEXTBUF")
    b.call("PRSTR")
    b.call("PRNL")
    b.ld_a_mem_label("SHOWN")
    b.inc_a()
    b.ld_mem_label_a("SHOWN")
    b.jr("AM_ITEM")

    b.label("AM_DONE")
    b.ld_hl_label("MSGSPECIFY")
    b.call("PRSTR")
    if world is not None:
        b.ld_a_n(0xFF)
        b.ld_mem_label_a("LOGTOP")
        b.call("LOGAPPEND")
        b.call("ASKAPPEND")
    b.scf()
    b.ret()

    b.label("MSGAMBIG")
    b.ascii("More than one record matches:")
    b.db(13)
    b.db(10)
    b.db(0)
    b.label("MSGSPECIFY")
    b.ascii("Specify.")
    b.db(13)
    b.db(10)
    b.db(0)


def _emit_console(b: EZ80Builder, complete: bool = False) -> None:
    """The four console routines, shared with any other Agon program.

    Lifted into `libagonio` when the turn loop wanted the same ones. The
    emission is unchanged, which `test_codegen_stability` is the check on.

    With a world in the build the line editor also takes Tab and the up arrow
    (`buildcomplete`); Tab does nothing at the archive's screen.
    """
    libagonio.emit_console(b, MAX_INPUT_LEN, complete=complete)



#: Stride of the resident paths table. A power of two so indexing it is three
#: doublings rather than a multiply, and wide enough for the longest path any
#: phrase means - which is two, with room left over.
PATH_STRIDE = 16

#: `libinfer.NUM_BUCKETS` is 128 trigram buckets; the `NUM_BUCKETS`
#: imported above is libsearch's 1,048,576 hash buckets. Same name, four
#: orders of magnitude apart, so the classifier code names its module.
#: The graph card's magic, from libgraphcard.
GRAPH_MAGIC = libgraphcard.MAGIC


def _emit_oracle(b: EZ80Builder, spec: OracleSpec,
                 world: libworld.World | None = None) -> None:
    """Answer from the fact graph, and fall back to the search when it cannot.

    The four stages, each already measured on its own:

        which article   the BM25 scan that REPORT just did
        which relation  the phrasebook classifier, one forward pass
        the answer      a walk over the graph card
        otherwise       the article listing, which is the search build

    That last line is the whole reason this is one program rather than two: a
    machine that answers "the archive does not record that" and stops is worse
    than one that hands you the article it was reading. `liboracle` calls those
    FACT and SEARCH and marks which it gave you; here the difference is a fact
    printed plainly against a list of articles under a heading.
    """
    # CHECKGRAPH: the graph's magic, then that it was built for this corpus.
    #
    # The second half is the one that matters. A .GRF from a different build
    # has valid ids for a different article list, so it answers fluently and
    # wrongly - there is no other symptom, and no way to notice by reading the
    # output. A refuses on mismatch.
    b.label("CHECKGRAPH")
    b.ld_hl_nn(0)
    b.ld_mem_label_hl("SEEKOFF")
    b.xor_a()
    b.ld_mem_label_a("SEEKOFF", 3)
    b.ld_a_mem_label("GRFH")
    b.ld_c_a()
    b.call("SEEK")
    b.ld_a_mem_label("GRFH")
    b.ld_c_a()
    b.ld_hl_label("IOBUF")
    b.ld_de_nn(len(GRAPH_MAGIC) + 10)
    b.call("READ")

    b.ld_hl_label("IOBUF")
    b.ld_de_label("GRFMAGIC")
    b.ld_b_n(len(GRAPH_MAGIC))
    b.label("CG_LP")
    b.ld_a_hl()
    b.ld_c_a()
    b.ld_a_de()
    b.cp_c()
    b.jp_nz("CG_BAD")
    b.inc_hl()
    b.inc_de()
    b.djnz("CG_LP")

    # num_docs and digest follow the magic and two count bytes.
    b.ld_hl_mem_label("IOBUF", len(GRAPH_MAGIC) + 2)
    b.ld_de_nn(spec.num_docs & 0xFFFFFF)
    b.or_a()
    b.sbc_hl_de()
    b.jp_nz("CG_BAD")
    b.xor_a()
    b.ret()
    b.label("CG_BAD")
    b.ld_a_n(1)
    b.ret()

    b.label("ORACLE")
    b.call("REPORT")                 # scan only: fills BESTID and BESTSC
    b.call("AMBIG")
    b.ret_c()                        # two records tied: asked to specify
    # A world hooks in between the scan and the answer, so that what was asked
    # about is recorded before anything is said about it.
    b.label("ORACLE_SCANNED")
    b.ld_a_mem_label("BESTSC")
    b.or_a()
    b.jp_z("RP_SHOW")                # nothing matched at all
    if spec.model is None:
        # A graph and no classifier: records can be looked up by name, and a
        # question gets the article list, because nothing here can tell what
        # it asked.
        b.jp("RP_SHOW")
        return

    b.call("TOKENIZE")
    b.call("INFER")
    b.call("ARGMAX")                 # -> RESULT, the phrase index

    # RESULT indexes the paths table: a step count, then that many
    # (relation, kind) pairs.
    b.ld_hl_mem_label("RESULT")
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()                    # RESULT * 16
    b.ld_de_label("PATHTAB")
    b.add_hl_de()
    b.ld_a_hl()                      # the step count
    b.cp_n(libgraphcard.REFUSE)
    b.jp_z("RP_IDK")                 # a phrase that is a refusal, not a path
    b.or_a()
    b.jp_z("RP_SHOW")                # a phrase with no walkable path
    b.push_hl()
    b.ld_hl_nn(0)
    b.ld_mem_label_hl("GW_LEFT")
    b.ld_mem_label_a("GW_LEFT")      # widen the count to 24 bits
    b.pop_hl()
    b.inc_hl()
    b.ld_mem_label_hl("GW_STEPS")

    b.ld_hl_mem_label("BESTID")
    b.ld_mem_label_hl("GW_HERE")
    b.ld_hl_nn(spec.forward_at)
    b.ld_mem_label_hl("GW_FWD")
    b.ld_hl_nn(spec.forward_at + spec.num_edges * libgraphcard.EDGE_SIZE)
    b.ld_mem_label_hl("GW_REV")
    b.call("GW_FOLLOW")
    b.jp_c("RP_SHOW")                # no fact: hand over the articles instead

    # Did the path end in a count? `GW_FOLLOW` leaves `GW_STEPS` just past the
    # pair it last read, so the kind byte is the one behind it. That is the
    # same test `libgraphcard.counts` makes, read off the path rather than
    # carried back in a flag - there is nowhere in the walk's state to put a
    # flag that a later step could not overwrite, and the path is the record.
    # A count always ends the path, so "the last step" and "the step that
    # answered" are the same step.
    b.ld_hl_mem_label("GW_STEPS")
    b.dec_hl()
    b.ld_a_hl()
    b.cp_n(libgraphcard.COUNT)
    b.jp_z("RP_TALLY")

    b.call("PRNL")
    b.ld_hl_mem_label("GW_HERE")
    b.call("READ_ARTICLE")
    b.ld_hl_label("TEXTBUF")
    b.call("PRSTR")                  # the title alone: this is an answer
    b.ld_a_n(ord("."))
    b.rst(MOS_OUTCHAR)
    b.jp("PRNL")

    # A number, not a title. Zero is an answer here and prints as one: the walk
    # reached the subject and found nothing pointing at it, which is different
    # from not having understood, and RP_SHOW would say the wrong thing.
    b.label("RP_TALLY")
    b.call("PRNL")
    b.call("PRNUM")
    b.ld_a_n(ord("."))
    b.rst(MOS_OUTCHAR)
    b.jp("PRNL")

    # A refusal. Not the article list: this corpus has no gaps, so the list is
    # never empty and offering it would be the fluent wrong answer wearing a
    # different hat. The machine says it does not know, and says nothing else.
    b.label("RP_IDK")
    if world is not None:
        b.call("ASKAPPEND")          # a refusal is the parser's own verdict
    b.call("PRNL")
    b.ld_hl_label("MSGIDK")
    b.call("PRSTR")
    b.jp("PRNL")

    _emit_prnum(b)


def _emit_prnum(b: EZ80Builder) -> None:
    """PRNUM: print GW_TALLY in decimal. Destroys it - it is printed once.

    Repeated subtraction against each power of ten in turn, unrolled. Division
    is the obvious way and this machine has none; the eZ80's `MLT` multiplies
    8-bit operands, which does not help.

    Unrolled costs 332 bytes where a table walked with `IX` would cost about
    ninety, and that is the wrong way round on any machine where the number
    mattered. Here it does not - the program has 236KB of room - and what the
    unrolled form buys is that each body is the same six lines with a different
    constant, so there is no index to get wrong.

    Leading zeros are suppressed through C, which also has to survive the
    character output call - hence the push. Without the suppression a count of
    three prints as 00000003, which is the sort of thing that reads as a
    machine failing rather than a machine answering.
    """
    b.label("PRNUM")
    b.ld_c_n(0)                      # nothing printed yet
    for power in (10_000_000, 1_000_000, 100_000, 10_000, 1_000, 100, 10):
        at = f"PRNUM{power}"
        b.ld_b_n(0)
        b.label(at)
        b.ld_hl_mem_label("GW_TALLY")
        b.ld_de_nn(power)
        b.or_a()
        b.sbc_hl_de()
        b.jp_c(f"{at}_END")
        b.ld_mem_label_hl("GW_TALLY")
        b.inc_b()
        b.jp(at)
        b.label(f"{at}_END")
        b.ld_a_b()                   # print it unless it is a leading zero
        b.or_a()
        b.jp_nz(f"{at}_OUT")
        b.ld_a_c()
        b.or_a()
        b.jp_z(f"{at}_SKIP")
        b.label(f"{at}_OUT")
        b.ld_a_b()
        b.add_a_n(ord("0"))
        b.push_bc()
        b.rst(MOS_OUTCHAR)
        b.pop_bc()
        b.ld_c_n(1)
        b.label(f"{at}_SKIP")
    b.ld_a_mem_label("GW_TALLY")     # under ten now, and always printed
    b.add_a_n(ord("0"))
    b.rst(MOS_OUTCHAR)
    b.ret()



def _emit_classifier(b: EZ80Builder, spec: OracleSpec) -> None:
    """The phrasebook classifier and the graph walk, borrowed wholesale.

    Nothing here is new. `libnn.emit_tokenizer` hashes the query into buckets,
    `buildez80` emits the column-major layers and the argmax, and
    `buildgraphwalk` does the hop - this only supplies the buffers they expect
    and the paths table that turns a phrase index into a walk.

    That it works at all is because both builders were written to the same
    convention: `AgonPlatform` reads the query from `INPLEN` and `INPBUF`,
    which is exactly what the wiki program's line editor already fills.
    """
    import buildez80
    import buildgraphwalk
    import libagon
    import libinfer

    if spec.model is None:
        # The walk alone, for a card with a graph and no classifier.
        buildgraphwalk.emit_walk(
            b, spec.num_edges, spec.types_at, spec.num_types,
            handle_label="GRFH", buffer_label="IOBUF",
            seekoff_label="SEEKOFF", climb_limit=spec.climb_limit)
        return
    model = spec.model
    plat = libagon.AgonPlatform()

    # buildez80's tokenizer, not libnn's: an activation is three bytes
    # here and libnn's writes two, which is what Platform.activation_size
    # documents as the boundary of what these two machines can share.
    buildez80._emit_tokenizer_helpers(b, plat, libinfer.FLAT,
                                      model.num_buckets)

    # The compact kernel, not the column one. Column unrolls a block per
    # input and runs ~24x faster, and on a resident model that is the right
    # trade; here it is 269KB of threaded code against 236KB of room once the
    # accumulator has taken its byte per article. Compact keeps the weights as
    # a data blob and interprets them, so the model costs 21KB rather than a
    # quarter of a megabyte - and a classifier runs once per question, beside
    # a search that has already gone to the card several times.
    b.label("INFER")
    b.ld_hl_label("BIASES")
    b.ld_mem_label_hl("BIASP")
    for i in range(model.num_layers):
        in_buf, out_buf = buildez80.layer_buffers(i, model.num_layers)
        b.label(f"LAYER{i + 1}")
        b.ld_hl_label(in_buf)
        b.ld_mem_label_hl("INBASE")
        b.ld_ix_label(out_buf)
        b.ld_bc_label(f"WTS{i + 1}")
        b.ld_a_n(0 if i == model.num_layers - 1 else 1)
        b.ld_mem_label_a("RELUF")
        b.call("LAYER")
    b.ret()

    buildez80._emit_argmax(b)
    buildgraphwalk.emit_walk(
        b, spec.num_edges, spec.types_at, spec.num_types,
        handle_label="GRFH", buffer_label="IOBUF", seekoff_label="SEEKOFF",
        climb_limit=spec.climb_limit)

    # After every routine that uses JR: from here the code is too long for a
    # relative jump to reach across, which is why buildez80 orders it so too.
    buildez80._emit_layer_compact(b)


def _emit_classifier_data(b: EZ80Builder, spec: OracleSpec) -> None:
    """Buffers the borrowed emitters address by name."""
    import buildez80

    if spec.model is None:
        _emit_graph_data(b, spec)
        return

    model = spec.model
    layer_sizes = model.layer_sizes

    # The scratch the borrowed emitters name. INPLEN is the wiki program's
    # own - both builders call the query length that - so it is not repeated.
    for name in ("TOKLEN", "TOKC1", "TOKC2", "TOKC3", "TOKPOS",
                 "CTXPOS", "CTXN", "GENCNT", "RELUF",
                 "TMP0", "TMP1", "TMP2"):
        b.label(name)
        b.db(0)
    for name in ("SPSAV", "SPTMP", "INBASE", "BIASP", "TMPV", "MAXI", "IDX",
                 "RESULT"):
        b.label(name)
        b.d24(0)

    # INBUF and CTXBUF must stay adjacent: layer 1 reads a single vector
    # through the INBUF label, and a phrasebook only fills the first half.
    #
    # Sized from the model rather than from `libinfer.NUM_BUCKETS`, because the
    # bucket count is now a property of the model that was trained rather than
    # of the module that trained it - see `tools/bucket_sweep.py`, where 256
    # buys 7.5 points over the 128 this was for years.
    wide = model.num_buckets
    b.label("INBUF")
    b.ds(wide * 3)
    b.label("CTXBUF")
    b.ds(wide * 3)
    assert b.labels["CTXBUF"] == b.labels["INBUF"] + wide * 3

    hidden = layer_sizes[1:-1] or [layer_sizes[-1]]
    # The compact kernel pops one activation past the last weight, so every
    # buffer it walks carries three bytes of slack.
    b.ds(3)
    b.label("BUF_A")
    b.ds(max(hidden) * 3 + 3)
    b.label("BUF_B")
    b.ds(max(hidden) * 3 + 3)
    b.label("OUTBUF")
    b.ds(model.output_size * 3)
    b.label("OUTEND")
    b.ds(3)

    b.label("BIASES")
    b.blob(b"".join(buildez80.encode_biases(bias) for bias in model.biases()))
    for i, weights in enumerate(model.weights(), start=1):
        b.label(f"WTS{i}")
        b.blob(buildez80.encode_weights(weights))

    # Only the oracle build refuses anything, so the message lives here rather
    # than beside MSGNONE - a search card would otherwise carry 24 bytes it can
    # never print, and every article the accumulator holds is worth a byte.
    b.label("MSGIDK")
    b.ascii("I do not know that one.")
    b.db(0)

    # The paths table: one fixed-width row per phrase, so the index is three
    # doublings rather than a multiply. A phrase whose path this cannot walk -
    # an inverse, for now - gets a zero count and falls back to the search, and
    # a phrase that is a refusal gets REFUSE and falls back to nothing.
    b.label("PATHTAB")
    for steps in spec.paths:
        row = [libgraphcard.REFUSE] if steps is None else [len(steps)]
        for relation, kind in (steps or ()):
            row += [relation, kind]
        assert len(row) <= PATH_STRIDE, f"path too long: {steps}"
        b.emit(*row, *([0] * (PATH_STRIDE - len(row))))

    _emit_graph_data(b, spec)


def _emit_graph_data(b: EZ80Builder, spec: OracleSpec) -> None:
    """The graph file's name and handle, the walk's cells, and the name
    index's - everything a card with a graph needs whether or not it has a
    classifier in front of it."""
    import buildgraphwalk
    import buildnames

    b.label("GRFMAGIC")
    b.emit(*GRAPH_MAGIC)
    b.label("GRFNAME")
    b.ascii(spec.graph_name)
    b.db(0)
    b.label("GRFH")
    b.db(0)
    buildgraphwalk.emit_cells(b)
    if spec.names_name is not None:
        b.label("NAMNAME")
        b.ascii(spec.names_name)
        b.db(0)
        b.label("NAMH")
        b.db(0)
        buildnames.emit_cells(b)
        import buildtestimony

        buildtestimony.emit_cells(b)


def _emit_data(b: EZ80Builder, num_docs: int, acc_base: int, pages: int,
               index_name: str, text_name: str) -> None:
    b.label("BANNER")
    b.ascii(f"Simple English Wikipedia - {num_docs:,} articles")
    b.db(13)
    b.db(10)
    b.ascii("Type a question, or ! to quit.")
    b.db(13)
    b.db(10)
    b.db(0)

    b.label("PROMPT")
    b.ascii("? ")
    b.db(0)
    b.label("MSGNONE")
    b.ascii("Nothing on the card matches that.")
    b.db(13)
    b.db(10)
    b.db(0)
    b.label("MSGNOCARD")
    b.ascii(f"Cannot open {index_name} and {text_name}.")
    b.db(13)
    b.db(10)
    b.db(0)
    b.label("MSGBADCARD")
    b.ascii("That card was written for a different format.")
    b.db(13)
    b.db(10)
    b.db(0)

    b.label("IDXNAME")
    b.ascii(index_name)
    b.db(0)
    b.label("DATNAME")
    b.ascii(text_name)
    b.db(0)
    b.label("MAGICSTR")
    b.ascii(MAGIC.decode())
    b.label("DATMAGIC")
    b.ascii(TEXT_MAGIC.decode())

    for name in ("IDXH", "DATH", "INPLEN", "TOKPOS", "TOKLEN", "NSCORED",
                 "SHOWN", "HCNT", "NULSEEN", "NTGLUED", "WRAPCOL"):
        b.label(name)
        b.db(0)
    b.label("BESTSC")
    b.ds(TOP_K)

    # RUNDOC is the running document id a term's gaps add up to, and CONSUMED
    # is how many bytes of the current block held whole postings - see
    # ST_STREAM for why the second is not simply the block size.
    for name in ("SEEKOFF", "HTMP", "HTMP2", "NPOST", "NTHIS", "NLEFT",
                 "RUNDOC", "CONSUMED", "DATBASE", "BLOBLEN",
                 "SCANID", "PGLEFT", "PACC"):
        b.label(name)
        b.d24(0)
        b.db(0)                      # SEEKOFF's high byte; harmless elsewhere
    b.label("BESTID")
    b.ds24(TOP_K)

    b.label("TOKBUF")
    b.ds(MAX_TOKEN_LEN + 1)
    b.label("INPBUF")
    b.ds(MAX_INPUT_LEN + 1)
    b.label("RA_LEN")                # what READ_ARTICLE or READ_TITLE reads
    b.d24(0)
    b.label("IOBUF")
    b.ds(CHUNK + 16)
    # The four unpacking buffers live above the program rather than in it, so
    # the .bin does not carry eleven thousand zeros to reserve them. PAIRTAB is
    # the expansion table, read off the card at startup rather than built in, so
    # a card rebuilt from a different corpus still runs on this binary.
    scratch = scratch_base(num_docs)
    b.equ("PACKBUF", scratch + PACKBUF_AT)
    b.equ("TEXTBUF", scratch + TEXTBUF_AT)
    b.equ("PAIRTAB", scratch + PAIRTAB_AT)
    b.equ("BLOBBUF", scratch + BLOBBUF_AT)

    # One flag per 256-article page: small enough to live in the image
    # (1,110 bytes for the full corpus), where a `ds` costs real zeros.
    b.label("PAGE_TAB")
    b.ds(pages)


#: Where the bucket table starts: straight after the header libsearch writes.
TABLE_AT = 6 + 1 + 1 + 4 + 4 + 4

#: The bucket count is a power of two, so masking a hash to it is one AND on
#: the top byte of a 24-bit value rather than a 24-bit operation the eZ80 lacks.
assert NUM_BUCKETS & (NUM_BUCKETS - 1) == 0, "bucket count must be a power of two"
assert NUM_BUCKETS <= 1 << 24, "a bucket index has to fit in 24 bits"

#: `libsearch` refuses an article larger than what READ_ARTICLE reads and
#: UNPACK unpacks into. It has to be told those sizes, and this is the only
#: place that knows them, so the two are pinned against each other here rather
#: than being written down twice and drifting apart once.
assert MAX_PACKED_ARTICLE == CHUNK, "the build refuses what the device reads"
assert MAX_ARTICLE == 2 * CHUNK, "the build refuses what TEXTBUF holds"
BUCKET_MASK_HI = ((NUM_BUCKETS - 1) >> 16) & 0xFF


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=int, required=True,
                        help="Articles on the card, which sizes the accumulator")
    parser.add_argument("--output", "-o", default="WIKI.bin")
    args = parser.parse_args()

    builder = build(args.docs)
    builder.save(args.output)
    print(f"{args.output}: {len(builder.code):,} bytes, "
          f"accumulator at {builder.accumulator:06X}h "
          f"({args.docs:,} bytes)")


if __name__ == "__main__":
    main()
