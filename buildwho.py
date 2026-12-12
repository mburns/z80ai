"""
A person's name as a noun: `accuse lisa morris`, `knock morris`.

    WHO_PHRASE  the name a command holds, before or after ABOUT, normalised
    WHO_FIND    that name against the doors here and `World.names`
    WHO_DOOR    ... and to a door in this room, or why not
    WHO_FAIL    the why, said: nobody, a tie question, or where they live
    WHO_LOOKUP  a one-word name at the archive, made whole (merged build)

The parser is a word table, and a name is not one of its words: it is up to
four of them, and typed every way a person says a name. So the verbs that
take a person try their own tables first, exactly as before, and come here
only when those miss - which is why every command a world already answered
is answered byte for byte as it was (`tests/transcripts/case7.txt`).

## What a name is matched against

Nothing on the card. A world already holds every name a player can have
learned: the household on each door of the room they stand in, and
`World.names` - the people a case's documents name, each with the door
they live behind and the flags that say they have been read about. Both
are image. Resolving a name reads no card and writes no overlay, so it is
the same in the standalone game, which has no card, as in the merged one.

The title and the typed name are both put through `libnames.normalize`'s
rule - letters upper-cased, digits kept, one space between words, the rest
dropped - and compared word by word: the whole name, `First Last` for a
`First M. Last`, or one word that is the first or the last. One word is
only enough for somebody met or read about (`World.knows`); a whole name
is enough for anybody the world holds.

`libworld.World.resolve` is the reference, and the device is held to it.

## A tie is a question back

Two people that one word fits are two people the player did not tell
apart, and acting on the first would be a coin they cannot see - the
archive's rule (`AMBIG`), kept here. The device names them and asks:
"Which Morris: Lisa V. Morris or Kevin P. Morris?" Not a turn. The line
goes to `SILO.ASK`, as does a name that fits nobody - both are lines the
author did not foresee - so neither reads the card, but both write to it.

## At their door, a name is the door

`ACCUSE` by name acts on the door the name resolves to, with the door's
own comparison: the household behind it against the culprit, and an empty
flat refused. So a name can never mean more than its door - a victim named
on the widower's door is an accusation of the widower's household, as the
door would be.
"""

from __future__ import annotations

import libworld
from libez80 import EZ80Builder
from libworld import MAX_INPUT_LEN, MAX_TIE, NONE, World

#: A `World.names` row: title, room of their door, the door's id in that
#: room, a pointer to the door's word (length first), and a pointer to the
#: flags that say they have been read about (count first).
ROW = 3 + 1 + 1 + 3 + 3

#: The longest sentence a resolution composes: a tie of `MAX_TIE` titles
#: of a console line each, and the words around them.
OUT_LEN = 255

#: What the resolver says, beside `buildif.MESSAGES` and printed the same way.
MESSAGES: dict[str, str] = {
    "WS_WHICH": "Which ",
    "WS_COLON": ": ",
    "WS_COMMA": ", ",
    "WS_OR": " or ",
    "WS_ELSE": " or somebody else",
    "WS_ELSEP": " or somewhere else",
    "WS_QMARK": "?",
    "WS_LIVES": " lives at ",
    "WS_NOHOME": "Nobody can tell you where ",
    "WS_LIVESQ": " lives.",
    "WS_NOBODY": "You do not know anybody called '",
    "WS_NAMEQ": "'.",
}


def local_door(world: World, door: int) -> int:
    """A door's id within its room, which is what `DOORTAB` indexes."""
    room = world.doors[door].room
    return [i for i, d in enumerate(world.doors) if d.room == room].index(door)


def emit_routines(b: EZ80Builder, world: World) -> None:
    """Every routine above. `buildif.emit_world_routines` calls this, so a
    merged build gets them with the rest of the world."""
    _emit_phrase(b)
    _emit_norm(b)
    _emit_match(b)
    _emit_find(b, world)
    _emit_door(b, world)
    _emit_say(b)
    _emit_streq(b)


def emit_tables(b: EZ80Builder, world: World) -> None:
    """`WHO_NAMES`, a row a name, then their titles and flag lists."""
    b.label("WHO_NAMES")
    for index, name in enumerate(world.names):
        b.label(f"WHO_R{index}")     # `buildtravel`'s ENCTAB points here
        b.fixup_word(f"WHO_T{index}")
        if name.door is None:
            b.db(NONE)
            b.db(NONE)
            b.d24(0)
        else:
            b.db(world.doors[name.door].room)
            b.db(local_door(world, name.door))
            b.fixup_word(f"DWORD{name.door}")
        b.fixup_word(f"WHO_F{index}")
    for index, name in enumerate(world.names):
        b.label(f"WHO_T{index}")
        b.ascii(name.title)
        b.db(0)
        b.label(f"WHO_F{index}")
        b.db(len(name.flags))
        for flag in name.flags:
            b.db(flag)
    for label, text in MESSAGES.items():
        b.label(label)
        b.ascii(text)
        b.db(0)


def emit_ram(b: EZ80Builder) -> None:
    """Scratch: none of it outlives a turn, and none of it is overlay."""
    for name in ("WHO_WANT", "WHO_PART", "WHO_RAWLEN", "WHO_MARK", "WHO_WST",
                 "WHO_LEN", "WHO_WORDS", "WHO_FEND",
                 "WN_LEN", "WN_WORDS", "WN_FEND", "WN_LAST", "WN_NEWW",
                 "WHO_COUNT", "WHO_KIND", "WHO_ROOM", "WHO_DOOR_ID",
                 "WHO_R", "WHO_D", "WHO_LOCAL", "WHO_WHY", "OB_LEN",
                 "WHO_PLACE"):
        b.label(name)
        b.db(0)
    for name in ("WN_PTR", "WHO_TITLE", "WHO_WORD", "WHO_T", "WHO_W",
                 "WHO_WPTR", "WHO_ELSE", "OB_PTR"):
        b.label(name)
        b.d24(0)
    b.label("WHO_LIST")
    b.ds(3 * MAX_TIE)
    for name in ("WHO_RAW", "WHO_BUF", "WHO_TBUF"):
        b.label(name)
        b.ds(MAX_INPUT_LEN + 1)
    b.label("WHO_OUT")
    b.ds(OUT_LEN + 1)


def _emit_phrase(b: EZ80Builder) -> None:
    """WHO_PHRASE: A = 0 for the name before ABOUT, 1 for the one after ->
    the name normalised in WHO_BUF, with WHO_LEN, WHO_WORDS and WHO_FEND
    (the first word's length). `libworld.phrase_of` is the reference.

    The words are copied raw into WHO_RAW, a space between, and a word is
    taken back off when it turns out to be noise: leading noise goes, so
    `GO TO MORRIS` is `MORRIS`, and `ABOUT` ends the first name and starts
    the second. Then the lot is normalised the way a title is.
    """
    b.label("WHO_PHRASE")
    b.ld_mem_label_a("WHO_WANT")
    b.xor_a()
    b.ld_mem_label_a("WHO_PART")
    b.ld_mem_label_a("WHO_RAWLEN")
    b.ld_a_mem_label("INPLEN")
    b.ld_b_a()
    b.ld_hl_label("INPBUF")
    b.call("WP_SKIPSP")
    b.call("WP_SKIPWD")              # the verb

    b.label("WP_LP")
    b.call("WP_SKIPSP")
    b.ld_a_b()
    b.or_a()
    b.jp_z("WP_END")
    b.ld_a_mem_label("WHO_RAWLEN")
    b.ld_mem_label_a("WHO_MARK")     # where this word starts, to take it back
    b.or_a()
    b.jp_z("WP_FIRST")
    b.ld_a_n(ord(" "))
    b.call("WP_PUT")
    b.label("WP_FIRST")
    b.ld_a_mem_label("WHO_RAWLEN")
    b.ld_mem_label_a("WHO_WST")
    b.label("WP_COPY")
    b.ld_a_b()
    b.or_a()
    b.jp_z("WP_CLASS")
    b.ld_a_hl()
    b.cp_n(ord(" "))
    b.jp_z("WP_CLASS")
    b.call("UPPER")
    b.call("WP_PUT")
    b.inc_hl()
    b.dec_b()
    b.jp("WP_COPY")

    # Noise, ABOUT, or a word of the name. NOISE gives ABOUT an id of 1.
    b.label("WP_CLASS")
    b.push_hl()
    b.push_bc()
    b.ld_a_mem_label("WHO_WST")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.ld_hl_label("WHO_RAW")
    b.add_hl_de()
    b.ex_de_hl()
    b.ld_a_mem_label("WHO_WST")
    b.ld_c_a()
    b.ld_a_mem_label("WHO_RAWLEN")
    b.sub_c()
    b.ld_hl_label("NOISE")
    b.call("LOOKUP")
    b.pop_bc()
    b.pop_hl()
    b.jp_c("WP_KEEP")
    b.or_a()
    b.jp_nz("WP_ABOUT")
    b.ld_a_mem_label("WHO_MARK")
    b.or_a()
    b.jp_z("WP_DROP")                # leading noise
    b.jp("WP_KEEP")

    b.label("WP_ABOUT")
    b.ld_a_mem_label("WHO_PART")
    b.or_a()
    b.jp_nz("WP_DROP")               # a second ABOUT means nothing
    b.inc_a()
    b.ld_mem_label_a("WHO_PART")
    b.ld_a_mem_label("WHO_WANT")
    b.or_a()
    b.jp_nz("WP_AFTER")
    b.ld_a_mem_label("WHO_MARK")
    b.ld_mem_label_a("WHO_RAWLEN")
    b.jp("WP_END")
    b.label("WP_AFTER")
    b.xor_a()
    b.ld_mem_label_a("WHO_RAWLEN")
    b.jp("WP_LP")

    b.label("WP_KEEP")
    # `AFTER_THING`: the first word that means something is the thing
    # shown, and the name starts after it, the way it does after ABOUT.
    b.ld_a_mem_label("WHO_WANT")
    b.cp_n(libworld.AFTER_THING)
    b.jp_nz("WPK_CMP")
    b.ld_a_mem_label("WHO_PART")
    b.or_a()
    b.jp_nz("WPK_CMP")
    b.ld_a_n(libworld.AFTER_THING)
    b.ld_mem_label_a("WHO_PART")
    b.jp("WP_DROP")
    b.label("WPK_CMP")
    b.ld_a_mem_label("WHO_PART")
    b.ld_c_a()
    b.ld_a_mem_label("WHO_WANT")
    b.cp_c()
    b.jp_z("WP_LP")
    b.label("WP_DROP")
    b.ld_a_mem_label("WHO_MARK")
    b.ld_mem_label_a("WHO_RAWLEN")
    b.jp("WP_LP")

    b.label("WP_END")
    b.ld_a_mem_label("WHO_RAWLEN")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.ld_hl_label("WHO_RAW")
    b.add_hl_de()
    b.xor_a()
    b.ld_hl_a()
    b.ld_hl_label("WHO_RAW")
    b.ld_de_label("WHO_BUF")
    b.call("WHO_NORM")
    b.ld_a_mem_label("WN_LEN")
    b.ld_mem_label_a("WHO_LEN")
    b.ld_a_mem_label("WN_WORDS")
    b.ld_mem_label_a("WHO_WORDS")
    b.ld_a_mem_label("WN_FEND")
    b.ld_mem_label_a("WHO_FEND")
    b.ret()

    # WP_PUT: A onto WHO_RAW, keeping HL and B. Capped at a console line,
    # which the line itself already is.
    b.label("WP_PUT")
    b.push_hl()
    b.push_af()
    b.ld_a_mem_label("WHO_RAWLEN")
    b.cp_n(MAX_INPUT_LEN)
    b.jp_nc("WPP_FULL")
    b.ld_hl_label("WHO_RAW")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()
    b.inc_a()
    b.ld_mem_label_a("WHO_RAWLEN")
    b.pop_af()
    b.ld_hl_a()
    b.pop_hl()
    b.ret()
    b.label("WPP_FULL")
    b.pop_af()
    b.pop_hl()
    b.ret()

    for label, stop_on_space in (("WP_SKIPSP", False), ("WP_SKIPWD", True)):
        b.label(label)
        b.ld_a_b()
        b.or_a()
        b.ret_z()
        b.ld_a_hl()
        b.cp_n(ord(" "))
        if stop_on_space:
            b.ret_z()
        else:
            b.ret_nz()
        b.inc_hl()
        b.dec_b()
        b.jp(label)


def _emit_norm(b: EZ80Builder) -> None:
    """WHO_NORM: the NUL-terminated text at HL -> DE, normalised, with
    WN_LEN, WN_WORDS, WN_FEND (the first word's length) and WN_LAST (where
    the last word starts). `libnames.normalize`'s rule, which `NM_HASHAT`
    also keeps: a space only separates, anything not a letter or a digit
    is dropped without separating, so `V.` is `V` and `O'Brien` `OBRIEN`.
    """
    b.label("WHO_NORM")
    b.ld_mem_label_de("WN_PTR")
    b.xor_a()
    b.ld_mem_label_a("WN_LEN")
    b.ld_mem_label_a("WN_WORDS")
    b.ld_mem_label_a("WN_FEND")
    b.ld_mem_label_a("WN_LAST")
    b.inc_a()
    b.ld_mem_label_a("WN_NEWW")

    b.label("WN_LP")
    b.ld_a_hl()
    b.or_a()
    b.jp_z("WN_END")
    b.inc_hl()
    b.call("UPPER")
    b.cp_n(ord(" "))
    b.jp_nz("WN_CHAR")
    b.ld_a_n(1)
    b.ld_mem_label_a("WN_NEWW")
    b.jp("WN_LP")
    b.label("WN_CHAR")
    b.cp_n(ord("0"))
    b.jp_c("WN_LP")
    b.cp_n(ord("9") + 1)
    b.jp_c("WN_KEEP")
    b.cp_n(ord("A"))
    b.jp_c("WN_LP")
    b.cp_n(ord("Z") + 1)
    b.jp_nc("WN_LP")
    b.label("WN_KEEP")
    b.ld_c_a()
    b.ld_a_mem_label("WN_NEWW")
    b.or_a()
    b.jp_z("WN_PUTC")
    b.xor_a()
    b.ld_mem_label_a("WN_NEWW")
    b.ld_a_mem_label("WN_LEN")
    b.or_a()
    b.jp_z("WN_WORD")
    b.ld_a_mem_label("WN_WORDS")
    b.cp_n(1)
    b.jp_nz("WN_SPACE")
    b.ld_a_mem_label("WN_LEN")
    b.ld_mem_label_a("WN_FEND")
    b.label("WN_SPACE")
    b.ld_a_n(ord(" "))
    b.call("WN_PUT")
    b.label("WN_WORD")
    b.ld_a_mem_label("WN_LEN")
    b.ld_mem_label_a("WN_LAST")
    b.ld_a_mem_label("WN_WORDS")
    b.inc_a()
    b.ld_mem_label_a("WN_WORDS")
    b.label("WN_PUTC")
    b.ld_a_c()
    b.call("WN_PUT")
    b.jp("WN_LP")

    b.label("WN_END")
    b.ld_a_mem_label("WN_WORDS")
    b.cp_n(2)
    b.jp_nc("WN_NUL")
    b.ld_a_mem_label("WN_LEN")
    b.ld_mem_label_a("WN_FEND")
    b.label("WN_NUL")
    b.xor_a()
    # Fall through: a NUL after the text, and back.

    # WN_PUT: A at WN_PTR, which moves on. Keeps HL and C. A title is at
    # most a console line and normalising never lengthens it.
    b.label("WN_PUT")
    b.push_hl()
    b.ld_hl_mem_label("WN_PTR")
    b.ld_hl_a()
    b.or_a()
    b.jp_z("WNP_NUL")                # the terminator: not counted, not passed
    b.inc_hl()
    b.ld_mem_label_hl("WN_PTR")
    b.ld_a_mem_label("WN_LEN")
    b.inc_a()
    b.ld_mem_label_a("WN_LEN")
    b.label("WNP_NUL")
    b.pop_hl()
    b.ret()


def _emit_match(b: EZ80Builder) -> None:
    """WHO_MATCH: the name in WHO_BUF against the title WHO_NORM has just
    put in WHO_TBUF -> A, `FULL`, `PART` or 0. `libworld.match_name`."""
    full, part = libworld.FULL, libworld.PART
    b.label("WHO_MATCH")
    b.ld_a_mem_label("WHO_LEN")
    b.ld_hl_label("WN_LEN")
    b.cp_hl()
    b.jp_nz("WM_FL")
    b.ld_b_a()
    b.ld_hl_label("WHO_BUF")
    b.ld_de_label("WHO_TBUF")
    b.call("WHO_MEMEQ")
    b.jp_nz("WM_FL")
    b.ld_a_n(full)
    b.ret()

    # `First Last` for a `First M. Last`: three words, a one-letter middle.
    b.label("WM_FL")
    b.ld_a_mem_label("WN_WORDS")
    b.cp_n(3)
    b.jp_nz("WM_PART")
    b.ld_a_mem_label("WHO_WORDS")
    b.cp_n(2)
    b.jp_nz("WM_PART")
    b.ld_a_mem_label("WN_LAST")
    b.ld_hl_label("WN_FEND")
    b.sub_hl_ind()
    b.cp_n(3)                        # a space, the initial, a space
    b.jp_nz("WM_NO")
    b.ld_a_mem_label("WHO_FEND")
    b.ld_hl_label("WN_FEND")
    b.cp_hl()
    b.jp_nz("WM_NO")
    b.ld_b_a()
    b.ld_hl_label("WHO_BUF")
    b.ld_de_label("WHO_TBUF")
    b.call("WHO_MEMEQ")
    b.jp_nz("WM_NO")
    b.ld_a_mem_label("WN_LEN")
    b.ld_hl_label("WN_LAST")
    b.sub_hl_ind()
    b.ld_c_a()                       # the title's last word, its length
    b.ld_a_mem_label("WHO_LEN")
    b.ld_hl_label("WHO_FEND")
    b.sub_hl_ind()
    b.dec_a()                        # the typed last word, its length
    b.cp_c()
    b.jp_nz("WM_NO")
    b.ld_b_a()
    b.ld_a_mem_label("WHO_FEND")
    b.inc_a()
    b.ld_de_nn(0)
    b.ld_e_a()
    b.ld_hl_label("WHO_BUF")
    b.add_hl_de()
    b.push_hl()
    b.call("WM_TLAST")
    b.pop_hl()
    b.call("WHO_MEMEQ")
    b.jp_nz("WM_NO")
    b.ld_a_n(full)
    b.ret()

    # One word, the title's first or its last.
    b.label("WM_PART")
    b.ld_a_mem_label("WHO_WORDS")
    b.cp_n(1)
    b.jp_nz("WM_NO")
    b.ld_a_mem_label("WN_WORDS")
    b.cp_n(2)
    b.jp_c("WM_NO")
    b.ld_a_mem_label("WHO_LEN")
    b.ld_hl_label("WN_FEND")
    b.cp_hl()
    b.jp_nz("WM_LAST")
    b.ld_b_a()
    b.ld_hl_label("WHO_BUF")
    b.ld_de_label("WHO_TBUF")
    b.call("WHO_MEMEQ")
    b.jp_z("WM_YES")
    b.label("WM_LAST")
    b.ld_a_mem_label("WN_LEN")
    b.ld_hl_label("WN_LAST")
    b.sub_hl_ind()
    b.ld_c_a()
    b.ld_a_mem_label("WHO_LEN")
    b.cp_c()
    b.jp_nz("WM_NO")
    b.ld_b_a()
    b.call("WM_TLAST")
    b.ld_hl_label("WHO_BUF")
    b.call("WHO_MEMEQ")
    b.jp_nz("WM_NO")
    b.label("WM_YES")
    b.ld_a_n(part)
    b.ret()
    b.label("WM_NO")
    b.xor_a()
    b.ret()

    # WM_TLAST: DE = where the title's last word starts. Keeps B.
    b.label("WM_TLAST")
    b.ld_a_mem_label("WN_LAST")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.ld_hl_label("WHO_TBUF")
    b.add_hl_de()
    b.ex_de_hl()
    b.ret()

    # WHO_MEMEQ: zero flag set when B bytes at HL and DE are the same.
    b.label("WHO_MEMEQ")
    b.ld_a_b()
    b.or_a()
    b.ret_z()
    b.label("WME_LP")
    b.ld_a_de()
    b.cp_hl()
    b.ret_nz()
    b.inc_hl()
    b.inc_de()
    b.djnz("WME_LP")
    b.ret()


def _emit_find(b: EZ80Builder, world: World) -> None:
    """WHO_FIND: A = which name (as WHO_PHRASE) -> A, how many people it
    fits. The first is in WHO_TITLE, WHO_ROOM, WHO_DOOR_ID and WHO_WORD;
    the first `MAX_TIE` titles are in WHO_LIST. `World.resolve`."""
    b.label("WHO_FIND")
    b.call("WHO_PHRASE")
    # WHO_SEEK: the name already in WHO_BUF. People, so a tie is "or
    # somebody else"; `buildtravel` sets WHO_PLACE when it lists rooms.
    b.label("WHO_SEEK")
    b.xor_a()
    b.ld_mem_label_a("WHO_COUNT")
    b.ld_mem_label_a("WHO_KIND")
    b.ld_mem_label_a("WHO_PLACE")
    b.ld_a_mem_label("WHO_WORDS")
    b.or_a()
    b.ret_z()

    if world.doors:
        # The households on this room's doors: met, on a ring, by standing
        # where their names are written.
        b.call("DOORHERE")
        b.jp_z("WF_NAMES")
        b.ld_mem_label_hl("WHO_WPTR")
        b.xor_a()
        b.ld_mem_label_a("WHO_LOCAL")
        b.label("WFD_LP")
        b.ld_hl_mem_label("WHO_WPTR")
        b.ld_a_hl()
        b.or_a()
        b.jp_z("WF_NAMES")
        b.ld_a_mem_label("WHO_LOCAL")
        b.call("DOORSUBJ")
        b.ld_de_nn(0)
        b.or_a()
        b.sbc_hl_de()
        b.jp_z("WFD_NEXT")           # nobody has the key
        b.ld_mem_label_hl("WHO_T")
        b.call("WHO_QUICK")
        b.jp_c("WFD_NEXT")
        b.ld_de_label("WHO_TBUF")
        b.call("WHO_NORM")
        b.call("WHO_MATCH")
        b.or_a()
        b.jp_z("WFD_NEXT")
        b.ld_c_a()
        b.ld_a_mem_label("HERE")
        b.ld_mem_label_a("WHO_R")
        b.ld_a_mem_label("WHO_LOCAL")
        b.ld_mem_label_a("WHO_D")
        b.ld_hl_mem_label("WHO_WPTR")
        b.ld_mem_label_hl("WHO_W")
        b.ld_a_c()
        b.call("WHO_ADD")
        b.label("WFD_NEXT")
        b.ld_hl_mem_label("WHO_WPTR")
        b.ld_a_hl()
        b.add_a_n(2)                 # the length byte, the word, the id
        b.ld_de_nn(0)
        b.ld_e_a()
        b.add_hl_de()
        b.ld_mem_label_hl("WHO_WPTR")
        b.ld_a_mem_label("WHO_LOCAL")
        b.inc_a()
        b.ld_mem_label_a("WHO_LOCAL")
        b.jp("WFD_LP")

    b.label("WF_NAMES")
    if world.names:
        b.ld_ix_label("WHO_NAMES")
        b.ld_b_n(len(world.names))
        b.label("WFN_LP")
        b.push_bc()
        b.push_ix()
        b.ld_hl_ixd(0)
        b.call("WHO_QUICK")
        b.jp_c("WFN_NEXT")
        b.ld_de_label("WHO_TBUF")
        b.call("WHO_NORM")
        b.call("WHO_MATCH")
        b.or_a()
        b.jp_z("WFN_NEXT")
        b.cp_n(libworld.PART)
        b.jp_nz("WFN_ADD")
        b.call("WHO_KNOWN")          # one word is enough only for the known
        b.jp_nc("WFN_NEXT")
        b.ld_a_n(libworld.PART)
        b.label("WFN_ADD")
        b.ld_c_a()
        b.ld_hl_ixd(0)
        b.ld_mem_label_hl("WHO_T")
        b.ld_a_ixd(3)
        b.ld_mem_label_a("WHO_R")
        b.ld_a_ixd(4)
        b.ld_mem_label_a("WHO_D")
        b.ld_hl_ixd(5)
        b.ld_mem_label_hl("WHO_W")
        b.ld_a_c()
        b.call("WHO_ADD")
        b.label("WFN_NEXT")
        b.pop_ix()
        b.ld_de_nn(ROW)
        b.add_ix_de()
        b.pop_bc()
        b.djnz("WFN_LP")
    b.ld_a_mem_label("WHO_COUNT")
    b.ret()

    # WHO_QUICK: HL a title -> carry when it cannot fit, by first letters
    # alone; HL kept. A fit starts where the title does, or - one word typed
    # - where its last word does. Seventy-two doors on a ring are seventy-
    # two titles, and normalising each costs ten times this; a character
    # that is not a letter or a digit decides nothing and is let through.
    b.label("WHO_QUICK")
    b.push_hl()
    b.ld_a_mem_label("WHO_BUF")
    b.ld_c_a()
    b.ld_a_hl()
    b.call("WQ_SAYS")
    b.jp_nc("WQ_MAYBE")              # the first letter fits, or cannot say
    b.ld_a_mem_label("WHO_WORDS")
    b.cp_n(1)
    b.jp_nz("WQ_NO")
    b.ld_e_n(0)
    b.label("WQ_LP")
    b.ld_a_hl()
    b.or_a()
    b.jp_z("WQ_END")
    b.inc_hl()
    b.cp_n(ord(" "))
    b.jp_nz("WQ_LP")
    b.ld_a_hl()
    b.ld_e_a()                       # the character after the last space
    b.jp("WQ_LP")
    b.label("WQ_END")
    b.ld_a_e()
    b.call("WQ_SAYS")
    b.jp_nc("WQ_MAYBE")
    b.label("WQ_NO")
    b.pop_hl()
    b.scf()
    b.ret()
    b.label("WQ_MAYBE")
    b.pop_hl()
    b.or_a()
    b.ret()

    # WQ_SAYS: carry when A is a letter or digit and not C, upper-cased.
    b.label("WQ_SAYS")
    b.call("UPPER")
    b.cp_c()
    b.ret_z()                        # the same: no carry
    b.cp_n(ord("0"))
    b.jp_c("WQS_NO")
    b.cp_n(ord("9") + 1)
    b.jp_c("WQS_YES")
    b.cp_n(ord("A"))
    b.jp_c("WQS_NO")
    b.cp_n(ord("Z") + 1)
    b.jp_nc("WQS_NO")
    b.label("WQS_YES")
    b.scf()
    b.ret()
    b.label("WQS_NO")
    b.or_a()
    b.ret()

    # WHO_KNOWN: IX a name row -> carry when they have been met (their door
    # is in this room) or read about (a flag of theirs is set, or they have
    # none). Derived from HERE and FLAGS, which the overlay already holds.
    b.label("WHO_KNOWN")
    b.ld_a_ixd(3)
    b.ld_hl_label("HERE")
    b.cp_hl()
    b.jp_z("WK_YES")
    b.ld_hl_ixd(8)
    b.ld_a_hl()
    b.or_a()
    b.jp_z("WK_YES")
    b.ld_b_a()
    b.label("WK_LP")
    b.inc_hl()
    b.ld_a_hl()
    b.push_hl()
    b.ld_de_nn(0)
    b.ld_e_a()
    b.ld_hl_label("FLAGS")           # `FLAGPTR`, which a world with no
    b.add_hl_de()                    # rules does not emit
    b.ld_a_hl()
    b.pop_hl()
    b.or_a()
    b.jp_nz("WK_YES")
    b.djnz("WK_LP")
    b.or_a()
    b.ret()
    b.label("WK_YES")
    b.scf()
    b.ret()

    # WHO_ADD: A, how well WHO_T fits. A worse fit than the best so far is
    # ignored, a better one starts the list again, and a title already in
    # the list is the same person found twice - on a door and in the names.
    b.label("WHO_ADD")
    b.ld_hl_label("WHO_KIND")
    b.cp_hl()
    b.ret_c()
    b.jp_z("WA_SAME")
    b.ld_hl_a()
    b.xor_a()
    b.ld_mem_label_a("WHO_COUNT")
    b.label("WA_SAME")
    b.ld_a_mem_label("WHO_COUNT")
    b.cp_n(MAX_TIE)
    b.jp_c("WA_N")
    b.ld_a_n(MAX_TIE)
    b.label("WA_N")
    b.or_a()
    b.jp_z("WA_FIRST")
    b.ld_b_a()
    b.ld_hl_label("WHO_LIST")
    b.label("WA_DUP")
    b.push_hl()
    b.push_bc()
    b.call("LDPTR")
    b.ld_de_mem_label("WHO_T")
    b.call("STREQ")
    b.pop_bc()
    b.pop_hl()
    b.ret_z()
    b.inc_hl()
    b.inc_hl()
    b.inc_hl()
    b.djnz("WA_DUP")
    b.jp("WA_LIST")

    b.label("WA_FIRST")
    b.ld_hl_mem_label("WHO_T")
    b.ld_mem_label_hl("WHO_TITLE")
    b.ld_hl_mem_label("WHO_W")
    b.ld_mem_label_hl("WHO_WORD")
    b.ld_a_mem_label("WHO_R")
    b.ld_mem_label_a("WHO_ROOM")
    b.ld_a_mem_label("WHO_D")
    b.ld_mem_label_a("WHO_DOOR_ID")

    b.label("WA_LIST")
    b.ld_a_mem_label("WHO_COUNT")
    b.cp_n(MAX_TIE)
    b.jp_nc("WA_COUNT")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.push_hl()
    b.pop_de()
    b.add_hl_hl()
    b.add_hl_de()                    # x3, a pointer a title
    b.ld_de_label("WHO_LIST")
    b.add_hl_de()
    b.ld_de_mem_label("WHO_T")
    b.ld_a_e()
    b.ld_hl_a()
    b.inc_hl()
    b.ld_a_d()
    b.ld_hl_a()
    b.inc_hl()
    b.ld_a_mem_label("WHO_T", 2)
    b.ld_hl_a()
    b.label("WA_COUNT")
    b.ld_a_mem_label("WHO_COUNT")
    b.inc_a()
    b.ret_z()                        # 255 is plenty to say "a tie"
    b.ld_mem_label_a("WHO_COUNT")
    b.ret()


def _emit_door(b: EZ80Builder, world: World) -> None:
    """WHO_DOOR and WHO_FAIL: a name to a door in this room, which is where
    `KNOCK`, `ASK` and `ACCUSE` act, or the reason it is not one.

    WHO_DOOR: A = which name -> carry clear and A the door's id here, with
    `DOORROW` this room's; or carry set and WHO_WHY 0 (nobody), 1 (a tie) or
    2 (their door is elsewhere, or they have none).

    WHO_FAIL is jumped to on carry, and says so. Nobody, for a one-word
    name, is the verb's own refusal - `WHO_ELSE`, which the verb sets - so
    `knock 999z` still says there is no such door, word for word.
    """
    b.label("DOORHERE")
    if world.doors:
        # The DOORTAB row for this room in DOORROW, and HL its word table;
        # zero flag when the room has no doors. `DOORID` without the word.
        b.ld_a_mem_label("HERE")
        b.ld_hl_nn(0)
        b.ld_l_a()
        b.add_hl_hl()
        b.add_hl_hl()
        b.add_hl_hl()
        b.add_hl_hl()
        b.ld_de_label("DOORTAB")
        b.add_hl_de()
        b.ld_mem_label_hl("DOORROW")
        b.call("LDPTR")
        b.ld_de_nn(0)
        b.or_a()
        b.sbc_hl_de()
        b.ret()
    else:
        b.xor_a()                    # no doors anywhere: zero flag
        b.ret()

    b.label("WHO_DOOR")
    b.call("WHO_FIND")
    b.or_a()
    b.jp_z("WD_NONE")
    b.cp_n(2)
    b.jp_nc("WD_TIE")
    b.ld_a_mem_label("WHO_ROOM")
    b.ld_hl_label("HERE")
    b.cp_hl()
    b.jp_nz("WD_AWAY")
    b.call("DOORHERE")
    b.ld_a_mem_label("WHO_DOOR_ID")
    b.or_a()                         # clear carry
    b.ret()
    for label, why in (("WD_NONE", 0), ("WD_TIE", 1), ("WD_AWAY", 2)):
        b.label(label)
        b.ld_a_n(why)
        b.ld_mem_label_a("WHO_WHY")
        b.scf()
        b.ret()

    b.label("WHO_FAIL")
    b.ld_a_mem_label("WHO_WHY")
    b.or_a()
    b.jp_nz("WFL_TIE")
    b.ld_a_mem_label("WHO_WORDS")
    b.cp_n(2)
    b.jp_nc("WFL_NOBODY")
    b.ld_hl_mem_label("WHO_ELSE")
    b.jp_hl()
    b.label("WFL_NOBODY")
    b.call("ASKAPPEND")              # a name nobody wrote: kept, like a word
    b.call("WHO_NOBODY")
    b.jp("TURN")
    b.label("WFL_TIE")
    b.cp_n(1)
    b.jp_nz("WFL_AWAY")
    b.call("ASKAPPEND")
    b.call("WHO_TIE")
    b.jp("NOTURN")                   # a question back is not a turn
    b.label("WFL_AWAY")
    b.call("WHO_WHERE")
    b.jp("TURN")


def _emit_say(b: EZ80Builder) -> None:
    """The three sentences, each composed in OUTBUF and wrapped whole -
    `PRWRAP` starts its column afresh on every call, so a sentence printed
    in pieces would wrap in the wrong places."""
    # WHO_TIE: "Which Morris: Lisa V. Morris or Kevin P. Morris?"
    b.label("WHO_TIE")
    b.call("OB_RESET")
    b.ld_hl_label("WS_WHICH")
    b.call("OB_STR")
    b.call("OB_CAP")
    b.ld_hl_label("WS_COLON")
    b.call("OB_STR")
    b.ld_a_mem_label("WHO_COUNT")
    b.cp_n(MAX_TIE + 1)
    b.jp_c("WT_N")
    b.ld_a_n(MAX_TIE)
    b.label("WT_N")
    b.ld_b_a()                       # how many are listed
    b.ld_c_n(0)
    b.ld_hl_label("WHO_LIST")
    b.label("WT_LP")
    b.push_hl()
    b.push_bc()
    b.ld_a_c()
    b.or_a()
    b.jp_z("WT_TITLE")
    b.ld_hl_label("WS_COMMA")
    b.ld_a_b()
    b.dec_a()
    b.cp_c()
    b.jp_nz("WT_SEP")                # not the last listed
    b.ld_a_mem_label("WHO_COUNT")
    b.cp_b()
    b.jp_nz("WT_SEP")                # the last listed, but more were found
    b.ld_hl_label("WS_OR")
    b.label("WT_SEP")
    b.call("OB_STR")
    b.label("WT_TITLE")
    b.pop_bc()
    b.pop_hl()
    b.push_hl()
    b.push_bc()
    b.call("LDPTR")
    b.call("OB_STR")
    b.pop_bc()
    b.pop_hl()
    b.inc_hl()
    b.inc_hl()
    b.inc_hl()
    b.inc_c()
    b.ld_a_c()
    b.cp_b()
    b.jp_c("WT_LP")
    b.ld_a_mem_label("WHO_COUNT")
    b.cp_b()
    b.jp_z("WT_END")
    b.ld_a_mem_label("WHO_PLACE")
    b.or_a()
    b.ld_hl_label("WS_ELSE")
    b.jr_z("WT_ELSE")
    b.ld_hl_label("WS_ELSEP")
    b.label("WT_ELSE")
    b.call("OB_STR")
    b.label("WT_END")
    b.ld_hl_label("WS_QMARK")
    b.call("OB_STR")
    b.jp("OB_PRINT")

    # WHO_WHERE: "Lisa V. Morris lives at 1000A, Level 107, the ring."
    b.label("WHO_WHERE")
    b.call("OB_RESET")
    b.ld_a_mem_label("WHO_ROOM")
    b.cp_n(NONE)
    b.jp_z("WW_NONE")
    b.ld_hl_mem_label("WHO_TITLE")
    b.call("OB_STR")
    b.ld_hl_label("WS_LIVES")
    b.call("OB_STR")
    b.ld_hl_mem_label("WHO_WORD")
    b.ld_b_hl()
    b.label("WW_WORD")
    b.inc_hl()
    b.ld_a_hl()
    b.call("OB_PUT")
    b.djnz("WW_WORD")
    b.ld_hl_label("WS_COMMA")
    b.call("OB_STR")
    b.ld_a_mem_label("WHO_ROOM")
    b.call("ROOMROW")
    b.call("LDPTR")
    b.call("OB_STR")
    b.ld_hl_label("MSGDOT")
    b.call("OB_STR")
    b.jp("OB_PRINT")
    b.label("WW_NONE")
    b.ld_hl_label("WS_NOHOME")
    b.call("OB_STR")
    b.ld_hl_mem_label("WHO_TITLE")
    b.call("OB_STR")
    b.ld_hl_label("WS_LIVESQ")
    b.call("OB_STR")
    b.jp("OB_PRINT")

    # WHO_NOBODY: "You do not know anybody called 'LISA MORRISON'."
    b.label("WHO_NOBODY")
    b.call("OB_RESET")
    b.ld_hl_label("WS_NOBODY")
    b.call("OB_STR")
    b.ld_hl_label("WHO_BUF")
    b.call("OB_STR")
    b.ld_hl_label("WS_NAMEQ")
    b.call("OB_STR")
    # Fall through.

    b.label("OB_PRINT")
    b.xor_a()
    b.call("OB_PUT0")
    b.ld_hl_label("WHO_OUT")
    b.call("PRWRAP")
    b.jp("PRNL")

    b.label("OB_RESET")
    b.ld_hl_label("WHO_OUT")
    b.ld_mem_label_hl("OB_PTR")
    b.xor_a()
    b.ld_mem_label_a("OB_LEN")
    b.ret()

    # OB_STR: the NUL-terminated text at HL onto OUTBUF.
    b.label("OB_STR")
    b.ld_a_hl()
    b.or_a()
    b.ret_z()
    b.call("OB_PUT")
    b.inc_hl()
    b.jp("OB_STR")

    # OB_CAP: WHO_BUF as a name is written - the first letter of each word
    # kept upper, the rest lowered - since it is what the player typed.
    b.label("OB_CAP")
    b.ld_hl_label("WHO_BUF")
    b.ld_c_n(ord(" "))
    b.label("OC_LP")
    b.ld_a_hl()
    b.or_a()
    b.ret_z()
    b.ld_b_a()
    b.ld_a_c()
    b.cp_n(ord(" "))
    b.ld_a_b()
    b.jp_z("OC_PUT")                 # a word's first letter
    b.cp_n(ord("A"))
    b.jp_c("OC_PUT")
    b.cp_n(ord("Z") + 1)
    b.jp_nc("OC_PUT")
    b.add_a_n(0x20)
    b.label("OC_PUT")
    b.call("OB_PUT")
    b.ld_a_b()
    b.ld_c_a()
    b.inc_hl()
    b.jp("OC_LP")

    # OB_PUT: A onto OUTBUF, keeping HL, B and C; past `OUT_LEN` it is
    # dropped. OB_PUT0 writes without counting, for the terminator.
    b.label("OB_PUT")
    b.push_af()
    b.ld_a_mem_label("OB_LEN")
    b.cp_n(OUT_LEN)
    b.jp_nc("OBP_FULL")
    b.inc_a()
    b.ld_mem_label_a("OB_LEN")
    b.pop_af()
    b.push_hl()
    b.ld_hl_mem_label("OB_PTR")
    b.ld_hl_a()
    b.inc_hl()
    b.ld_mem_label_hl("OB_PTR")
    b.pop_hl()
    b.ret()
    b.label("OBP_FULL")
    b.pop_af()
    b.ret()
    b.label("OB_PUT0")
    b.push_hl()
    b.ld_hl_mem_label("OB_PTR")
    b.ld_hl_a()
    b.pop_hl()
    b.ret()


def _emit_streq(b: EZ80Builder) -> None:
    """STREQ: zero flag set when the NUL-terminated strings at HL and DE are
    the same, case-insensitively. Here rather than with `ACCUSE`, which used
    to be its only caller, because a world with no culprit resolves names
    too."""
    b.label("STREQ")
    b.ld_a_de()
    b.call("UPCASE")
    b.ld_c_a()
    b.ld_a_hl()
    b.call("UPCASE")
    b.cp_c()
    b.ret_nz()
    b.or_a()
    b.ret_z()
    b.inc_hl()
    b.inc_de()
    b.jp("STREQ")

    b.label("UPCASE")
    b.cp_n(ord("a"))
    b.ret_c()
    b.cp_n(ord("z") + 1)
    b.ret_nc()
    b.sub_n(0x20)
    b.ret()


def emit_lookup_hook(b: EZ80Builder) -> None:
    """WHO_LOOKUP, for `NM_TRY` in a merged build: a one-word name at the
    archive made whole, so `lookup morris` is `lookup lisa v morris` once
    Morris has been read about. A = 0 for "not a name the world can make
    whole, hash the line as typed", 1 for "hashed: NM_H1 and NM_H2 are the
    title's", 2 for "a tie, and it has been asked". A whole name is left to
    the card, which lists everybody it fits."""
    b.label("WHO_LOOKUP")
    b.xor_a()
    b.call("WHO_PHRASE")
    b.ld_a_mem_label("WHO_WORDS")
    b.cp_n(1)
    b.jp_nz("WL_NO")
    b.call("WHO_SEEK")
    b.or_a()
    b.ret_z()
    b.cp_n(2)
    b.jp_nc("WL_TIE")
    b.ld_hl_mem_label("WHO_TITLE")
    b.push_hl()
    b.pop_ix()
    b.ld_b_n(0)
    b.label("WL_LEN")
    b.ld_a_hl()
    b.or_a()
    b.jp_z("WL_HASH")
    b.inc_hl()
    b.inc_b()
    b.jp("WL_LEN")
    b.label("WL_HASH")
    b.call("NM_HASHAT")
    b.ld_a_n(1)
    b.ret()
    b.label("WL_TIE")
    b.call("ASKAPPEND")
    b.call("PRNL")
    b.call("WHO_TIE")
    b.ld_a_n(2)
    b.ret()
    b.label("WL_NO")
    b.xor_a()
    b.ret()

