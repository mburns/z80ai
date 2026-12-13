"""
`TIME`, `WAIT` and the bell, on the device. `libtime` is the reference.

    DO_TIME     the verb: the hour and the next changeover, not a turn
    TM_LINE     ... that sentence, which `WAIT UNTIL` ends on too
    DO_WAIT     the verb: one turn, or turns until a target is met
    BW_*        the target: the changeover, an hour, or a person at home
    BELL_RING   the changeover, said (only a world with `bells` has it)

`WAIT UNTIL` is `RULES_RUN` in a loop - a rule pass and a tick, which is
what a step is - so the clock is charged what waiting turn by turn costs,
and `TR_SAID` stops it the way it stops a `GO TO` journey: a rule that
prints or moves the player. The bell is said and does not stop it. The target is tested after every
tick, and for an hour or a person before the first, so that waiting for
what is already so is not a turn.

A person at home is the answer to a knock at their door, and only there:
`NAMEROOM` says which ring a name's door is on, and anywhere else the reply
is `AT_DOOR`, the same for everybody. With a card, `away_label` is the
check `ASK` makes (`PR_AWAY`, errands included), called with the person's
document in `TS_WHO` - so the wait equals knocking every turn. With none,
`AWAYTAB` is a byte an hour with a bit a shift - on duty, or off it and at
the Cafeteria - and `NAMEHOME` a byte a `World.names` row, the shifts of
the household behind the door (`libtime.household_mask`). The name is
resolved by the machinery `GO TO` uses (`WHO_SEEK`), and `IS HOME` is
trimmed off the line first.

The bell reads only the clock, `HERE` and the image: `BELLKIND` is a byte
a room, `LESSON` the one overlay byte. It is said through `OB_*` like the
other composed sentences, and it leaves `TR_SAID` alone, so a journey goes on past it.
"""

from __future__ import annotations

import buildwho
import libpresence
import libtime
import libworld
from libez80 import EZ80Builder
from libworld import NONE, World

MESSAGES: dict[str, str] = {
    "BT_IS": "It is ",
    "BT_NEXT": ". The next changeover is at ",
    "BT_00": "00.",
    "BT_ALREADY": "It is already ",
    "BT_DOT": ".",
    "BT_ATHOME": " is already home.",
    "BT_ATDOOR": libtime.AT_DOOR,
    "BT_PASSES": libtime.PASSES,
    "BT_WHEN": libtime.WHEN,
    "BT_CANTSAY": "You cannot tell when ",
    "BT_ISHOME": " is home.",
    "BT_ISHOMEKEY": "IS HOME",
    "BL_TEACH": libtime.TEACHING,
    "BL_RING": libtime.RING_TEACHING,
}

#: The words that mean the changeover, for `LOOKUP`.
WORDS = [(word, 1) for word in libtime.CHANGEOVER_WORDS]


def emit_routines(b: EZ80Builder, world: World,
                  away_label: str | None = None) -> None:
    """Everything above. `buildif.emit_world_routines` calls this.
    `away_label` is the card's household check, where there is one."""
    _emit_time(b)
    _emit_wait(b, world)
    _emit_target(b, world, away_label)
    if world.bells:
        _emit_bell(b)
    if world.ring_lesson:
        _emit_ring_lesson(b)


def emit_tables(b: EZ80Builder, world: World) -> None:
    """`NEXTHOUR`, `AWAYTAB`, `NAMEHOME`, `NAMEROOM` and, with bells, `BELLKIND` and
    the cues."""
    b.label("BT_WORDS")
    for word, ident in WORDS:
        b.db(len(word))
        b.ascii(word)
        b.db(ident)
    b.db(0)
    b.label("NEXTHOUR")
    for hour in range(24):
        b.db(libtime.next_start(hour))
    b.label("AWAYTAB")
    for hour in range(24):
        b.db(libpresence.away_mask(hour) & ~libpresence.ERRANDS)
    b.label("NAMEHOME")
    for index in range(len(world.names)):
        b.db(libtime.household_mask(world, index))
    b.label("NAMEROOM")
    for name in world.names:
        b.db(NONE if name.door is None else world.doors[name.door].room)
    for label, text in MESSAGES.items():
        if label == "BL_RING" and not world.ring_lesson:
            continue
        b.label(label)
        b.ascii(text)
        b.db(0)
    if not world.bells:
        return
    b.label("BELLKIND")
    for room in range(len(world.rooms)):
        b.db(libtime.room_kind(world, room))
    for index, title in enumerate(libpresence.SHIFTS):
        b.label(f"BL_SH{index}")
        b.ascii(title)
        b.db(0)
    b.label("BL_SHP")
    for index in range(len(libpresence.SHIFTS)):
        b.fixup_word(f"BL_SH{index}")
    pieces = []
    b.label("BL_CUES")
    for kind in (libtime.OTHER, libtime.LANDING, libtime.RING, libtime.CAFETERIA):
        for part, text in enumerate(libtime.CUES[kind]):
            b.fixup_word(f"BL_C{kind}{part}")
            pieces.append((f"BL_C{kind}{part}", text))
    for label, text in pieces:
        b.label(label)
        b.ascii(text)
        b.db(0)


def emit_ram(b: EZ80Builder) -> None:
    """Scratch, none of it overlay: the target and which kind it is, the
    person's shift, and what is left of a wait's day."""
    for name in ("BT_KIND", "BT_TGT", "BT_SHIFT", "BT_N", "BT_LEN", "BT_ON",
                 "BT_OFF"):
        b.label(name)
        b.db(0)


def _put2(b: EZ80Builder) -> None:
    """BT_PUT2: A, 0 to 99, as two digits on the output buffer."""
    b.label("BT_PUT2")
    b.ld_c_n(ord("0"))
    b.label("BTP_LP")
    b.cp_n(10)
    b.jr_c("BTP_DONE")
    b.sub_n(10)
    b.inc_c()
    b.jr("BTP_LP")
    b.label("BTP_DONE")
    b.ld_b_a()
    b.ld_a_c()
    b.call("OB_PUT")
    b.ld_a_b()
    b.add_a_n(ord("0"))
    b.jp("OB_PUT")


def _emit_time(b: EZ80Builder) -> None:
    """DO_TIME: "It is 0215. The next changeover is at 0600." """
    b.label("DO_TIME")
    b.call("TM_LINE")
    b.jp("NOTURN")

    b.label("TM_LINE")
    b.call("OB_RESET")
    b.ld_hl_label("BT_IS")
    b.call("OB_STR")
    b.call("TM_NOW")
    b.ld_hl_label("BT_NEXT")
    b.call("OB_STR")
    b.ld_a_mem_label("TD_HOUR")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.ld_de_label("NEXTHOUR")
    b.add_hl_de()
    b.ld_a_hl()
    b.call("BT_PUT2")
    b.ld_hl_label("BT_00")
    b.call("OB_STR")
    b.jp("OB_PRINT")

    # TM_NOW: the clock as HHMM on the output buffer, TD_* set.
    b.label("TM_NOW")
    b.call("TIMEOFDAY")
    b.ld_a_mem_label("TD_HOUR")
    b.call("BT_PUT2")
    b.ld_a_mem_label("TD_TOD")
    b.and_n(3)
    b.ld_c_a()
    b.add_a_a()
    b.add_a_a()
    b.add_a_a()
    b.add_a_a()                      # x16, less one: x15
    b.sub_c()
    b.jp("BT_PUT2")
    _put2(b)


def _emit_wait(b: EZ80Builder, world: World) -> None:
    """DO_WAIT: no target is one turn; a target is a loop of them."""
    b.label("DO_WAIT")
    b.ld_a_mem_label("W2LEN")
    b.or_a()
    b.jp_z("BW_ONE")
    b.ld_hl_label("BT_WORDS")
    b.ld_de_label("W2")
    b.ld_a_mem_label("W2LEN")
    b.call("LOOKUP")
    b.jp_c("BW_NOTWORD")
    b.xor_a()
    b.ld_mem_label_a("BT_KIND")
    b.jp("BW_GO")

    # Four digits are an hour; anything else is a name.
    b.label("BW_NOTWORD")
    b.ld_a_mem_label("W2LEN")
    b.cp_n(4)
    b.jp_nz("BW_NAME")
    b.ld_hl_label("W2")
    b.ld_b_n(4)
    b.label("BW_DIG")
    b.ld_a_hl()
    b.cp_n(ord("0"))
    b.jp_c("BW_NAME")
    b.cp_n(ord("9") + 1)
    b.jp_nc("BW_NAME")
    b.inc_hl()
    b.djnz("BW_DIG")
    # hh in C: ten times the first digit, and the second
    b.ld_hl_label("W2")
    b.ld_a_hl()
    b.sub_n(ord("0"))
    b.ld_c_a()
    b.add_a_a()
    b.add_a_a()
    b.add_a_c()
    b.add_a_a()
    b.ld_c_a()
    b.inc_hl()
    b.ld_a_hl()
    b.sub_n(ord("0"))
    b.add_a_c()
    b.cp_n(24)
    b.jp_nc("BW_WHEN")
    b.add_a_a()
    b.add_a_a()
    b.ld_mem_label_a("BT_TGT")       # the hour's turns, for now
    # mm in C: the same, in quarters - a multiple of fifteen below sixty
    b.inc_hl()
    b.ld_a_hl()
    b.sub_n(ord("0"))
    b.ld_c_a()
    b.add_a_a()
    b.add_a_a()
    b.add_a_c()
    b.add_a_a()
    b.ld_c_a()
    b.inc_hl()
    b.ld_a_hl()
    b.sub_n(ord("0"))
    b.add_a_c()
    b.ld_c_n(0)
    b.label("BW_QTR")
    b.or_a()
    b.jr_z("BW_QDONE")
    b.sub_n(15)
    b.jp_c("BW_WHEN")                # not a multiple
    b.inc_c()
    b.jr("BW_QTR")
    b.label("BW_QDONE")
    b.ld_a_c()
    b.cp_n(libworld.TURNS_PER_HOUR)
    b.jp_nc("BW_WHEN")               # sixty or more
    b.ld_hl_label("BT_TGT")
    b.add_a_hl()
    b.ld_hl_a()
    b.ld_a_n(1)
    b.ld_mem_label_a("BT_KIND")
    b.call("BW_MET")
    b.jp_nc("BW_GO")
    # Already so: the time, and no turn.
    b.call("OB_RESET")
    b.ld_hl_label("BT_ALREADY")
    b.call("OB_STR")
    b.call("TM_NOW")
    b.ld_hl_label("BT_DOT")
    b.call("OB_STR")
    b.jp("BW_SAY")

    b.label("BW_WHEN")
    b.ld_hl_label("BT_WHEN")
    b.call("PRWRAP")
    b.call("PRNL")
    b.jp("NOTURN")

    b.label("BW_SAY")
    b.call("OB_PRINT")
    b.jp("NOTURN")

    b.label("BW_ONE")
    b.ld_hl_label("BT_PASSES")
    b.call("PRWRAP")
    b.call("PRNL")
    b.jp("TURN")

    # The loop. A pass and a tick a turn, stopping on anything said, or on
    # the day running out - which only a target the clock never makes needs.
    b.label("BW_GO")
    b.ld_hl_label("BT_PASSES")
    b.call("PRWRAP")
    b.call("PRNL")
    b.ld_a_n(libworld.DAY)
    b.ld_mem_label_a("BT_N")
    b.label("BW_LP")
    b.xor_a()
    b.ld_mem_label_a("TR_SAID")
    b.call("RULES_RUN")
    b.ld_a_mem_label("TR_SAID")
    b.or_a()
    b.jp_nz("BW_DONE")
    b.call("BW_MET")
    b.jp_c("BW_DONE")
    b.ld_a_mem_label("BT_N")
    b.dec_a()
    b.ld_mem_label_a("BT_N")
    b.jp_nz("BW_LP")
    b.label("BW_DONE")
    b.call("TM_LINE")
    b.jp("NOTURN")


def _emit_target(b: EZ80Builder, world: World,
                 away_label: str | None) -> None:
    """BW_MET: carry set when the target is met at the clock now. BW_NAME:
    a person at home, resolved."""
    b.label("BW_MET")
    b.ld_a_mem_label("BT_KIND")
    b.or_a()
    b.jr_nz("BM_HOUR")
    b.ld_a_mem_label("CLOCK")        # the changeover: a multiple of 32
    b.and_n(libtime.CHANGEOVER_TURNS - 1)
    b.jr_nz("BM_NO")
    b.scf()
    b.ret()
    b.label("BM_NO")
    b.or_a()
    b.ret()
    b.label("BM_HOUR")
    b.call("TIMEOFDAY")
    b.ld_a_mem_label("BT_KIND")
    b.dec_a()
    b.jr_nz("BM_HOME")
    b.ld_a_mem_label("TD_TOD")
    b.ld_hl_label("BT_TGT")
    b.cp_hl()
    b.jr_nz("BM_NO")
    b.scf()
    b.ret()
    b.label("BM_HOME")
    b.dec_a()
    b.jr_z("BM_ROTA")
    if away_label is not None:
        b.call(away_label)           # carry: everybody behind the door is out
        b.jp_c("BM_NO")
        b.scf()
        b.ret()
    # The household's shifts, as bits - bit 7 for a member with none - all
    # in the hour's away mask: out. A bit 7 is never in it, so that member
    # is always home.
    b.label("BM_ROTA")
    b.ld_a_mem_label("TD_HOUR")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.ld_de_label("AWAYTAB")
    b.add_hl_de()
    b.ld_a_hl()
    b.ld_c_a()
    b.ld_a_mem_label("BT_SHIFT")
    b.and_c()
    b.ld_hl_label("BT_SHIFT")
    b.cp_hl()
    b.jp_z("BM_NO")
    b.scf()
    b.ret()

    # BW_NAME: "<name> is home". The line is trimmed of IS HOME, the name
    # resolved as `GO TO` resolves one, and found among the case's people.
    b.label("BW_NAME")
    b.call("BT_TRIM")
    b.jp_c("BW_WHEN")
    b.xor_a()
    b.call("WHO_PHRASE")
    b.ld_a_mem_label("WHO_WORDS")
    b.or_a()
    b.jp_z("BW_WHEN")
    b.call("WHO_SEEKN")              # a name, and not an address
    b.or_a()
    b.jp_z("BN_NOBODY")
    b.cp_n(2)
    b.jp_nc("BN_TIE")
    b.call("BT_FIND")
    b.cp_n(NONE)
    b.jp_z("BN_CANT")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.push_hl()
    b.ld_de_label("NAMEROOM")
    b.add_hl_de()
    b.ld_a_hl()
    b.ld_hl_label("HERE")
    b.cp_hl()
    b.pop_hl()
    b.jp_nz("BN_ATDOOR")             # not at their door: no turn, no shift said
    b.ld_de_label("NAMEHOME")
    b.add_hl_de()
    b.ld_a_hl()
    b.ld_mem_label_a("BT_SHIFT")
    b.ld_a_n(2)
    b.ld_mem_label_a("BT_KIND")
    if away_label is not None:
        # The card's check, if it knows the person: their document, resolved
        # as `ASK` resolves it.
        b.ld_hl_mem_label("WHO_TITLE")
        b.call("TS_RESOLVE")
        b.jr_c("BN_ROTA")
        b.ld_hl_mem_label("IOBUF", 6)
        b.ld_mem_label_hl("TS_WHO")
        b.ld_a_n(3)
        b.ld_mem_label_a("BT_KIND")
        b.label("BN_ROTA")
    b.call("BW_MET")
    b.jp_nc("BW_GO")
    b.call("OB_RESET")
    b.ld_hl_mem_label("WHO_TITLE")
    b.call("OB_STR")
    b.ld_hl_label("BT_ATHOME")
    b.call("OB_STR")
    b.jp("BW_SAY")
    b.label("BN_ATDOOR")
    b.ld_hl_label("BT_ATDOOR")
    b.call("PRWRAP")
    b.call("PRNL")
    b.jp("NOTURN")
    b.label("BN_NOBODY")
    b.call("WHO_NOBODY")
    b.jp("NOTURN")
    b.label("BN_TIE")
    b.call("WHO_TIE")
    b.jp("NOTURN")
    b.label("BN_CANT")
    b.call("OB_RESET")
    b.ld_hl_label("BT_CANTSAY")
    b.call("OB_STR")
    b.ld_hl_mem_label("WHO_TITLE")
    b.call("OB_STR")
    b.ld_hl_label("BT_ISHOME")
    b.call("OB_STR")
    b.jp("BW_SAY")

    # BT_TRIM: carry set unless the line ends in `IS HOME` as a word pair
    # after at least a verb; then INPLEN is the line without them.
    b.label("BT_TRIM")
    b.ld_a_mem_label("INPLEN")
    b.ld_hl_label("INPBUF")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()                    # one past the last character
    b.ld_b_a()
    b.label("BTT_LP")
    b.ld_a_b()
    b.or_a()
    b.jp_z("BTT_NO")
    b.dec_hl()
    b.ld_a_hl()
    b.cp_n(ord(" "))
    b.jr_nz("BTT_GOT")
    b.dec_b()
    b.jr("BTT_LP")
    b.label("BTT_GOT")               # HL the last character, B the length
    b.ld_a_b()
    b.cp_n(9)                        # a verb, a space, and IS HOME
    b.jp_c("BTT_NO")
    b.ld_mem_label_a("BT_LEN")
    b.ld_de_nn(6)
    b.or_a()
    b.sbc_hl_de()                    # where IS starts
    b.dec_hl()
    b.ld_a_hl()
    b.cp_n(ord(" "))
    b.jp_nz("BTT_NO")                # not a word of its own
    b.inc_hl()
    b.ld_de_label("BT_ISHOMEKEY")
    b.ld_b_n(7)
    b.label("BTT_CMP")
    b.ld_a_hl()
    b.call("UPCASE")
    b.ld_c_a()
    b.ld_a_de()
    b.cp_c()
    b.jp_nz("BTT_NO")
    b.inc_hl()
    b.inc_de()
    b.djnz("BTT_CMP")
    b.ld_a_mem_label("BT_LEN")
    b.sub_n(7)
    b.ld_mem_label_a("INPLEN")
    b.or_a()
    b.ret()
    b.label("BTT_NO")
    b.scf()
    b.ret()

    # BT_FIND: WHO_TITLE among the case's people -> A the row, or NONE.
    b.label("BT_FIND")
    if not world.names:
        b.ld_a_n(NONE)
        b.ret()
        return
    b.ld_ix_label("WHO_NAMES")
    b.ld_b_n(len(world.names))
    b.ld_c_n(0)
    b.label("BF_LP")
    b.push_bc()
    b.push_ix()
    b.ld_hl_ixd(0)
    b.ld_de_mem_label("WHO_TITLE")
    b.call("STREQ")
    b.pop_ix()
    b.pop_bc()
    b.jr_z("BF_YES")
    b.ld_de_nn(buildwho.ROW)
    b.add_ix_de()
    b.inc_c()
    b.djnz("BF_LP")
    b.ld_a_n(NONE)
    b.ret()
    b.label("BF_YES")
    b.ld_a_c()
    b.ret()


def _emit_ring_lesson(b: EZ80Builder) -> None:
    """RING_LESSON: the first time the player stands on a room with doors,
    one line - a home is knocked on, not entered - and the second bit of
    `LESSON` says it has been said. Called at the end of `DESCRIBE`, so it
    follows the room and what is lying in it."""
    b.label("RING_LESSON")
    b.call("DOORHERE")
    b.ret_z()                        # no doors on this room
    b.ld_a_mem_label("LESSON")
    b.and_n(libtime.RING_TAUGHT)
    b.ret_nz()
    b.ld_a_mem_label("LESSON")
    b.or_n(libtime.RING_TAUGHT)
    b.ld_mem_label_a("LESSON")
    b.ld_hl_label("BL_RING")
    b.call("PRWRAP")
    b.jp("PRNL")


def _emit_bell(b: EZ80Builder) -> None:
    """BELL_RING: called after every tick. On a multiple of 32 it says the
    teaching line the first time - and the cue for the room after, which is
    the two shifts round a template. It does not set `TR_SAID`: the bell
    changes no state, so a journey or a wait says it and carries on."""
    b.label("BELL_RING")
    b.ld_a_mem_label("CLOCK")
    b.and_n(libtime.CHANGEOVER_TURNS - 1)
    b.ret_nz()
    b.ld_a_mem_label("LESSON")
    b.and_n(libtime.BELL_TAUGHT)     # the other bit is the ring's
    b.jr_nz("BR_CUE")
    b.ld_a_mem_label("LESSON")
    b.or_n(libtime.BELL_TAUGHT)
    b.ld_mem_label_a("LESSON")
    b.ld_hl_label("BL_TEACH")
    b.call("PRWRAP")
    b.jp("PRNL")

    b.label("BR_CUE")
    b.call("TIMEOFDAY")
    b.ld_a_mem_label("TD_HOUR")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.ld_de_label("HOURSHIFT")
    b.add_hl_de()
    b.ld_a_hl()
    b.ld_mem_label_a("BT_ON")
    b.add_a_n(len(libpresence.SHIFTS) - 1)   # the shift before, round three
    b.cp_n(len(libpresence.SHIFTS))
    b.jr_c("BR_OFF")
    b.sub_n(len(libpresence.SHIFTS))
    b.label("BR_OFF")
    b.ld_mem_label_a("BT_OFF")
    b.ld_a_mem_label("HERE")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.ld_de_label("BELLKIND")
    b.add_hl_de()
    b.ld_a_hl()                      # the room's kind, which indexes BL_CUES
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.push_hl()
    b.pop_de()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_de()                    # nine bytes a kind: three pointers
    b.ex_de_hl()
    b.ld_ix_label("BL_CUES")
    b.add_ix_de()
    b.call("OB_RESET")
    b.ld_hl_ixd(0)
    b.call("OB_STR")
    b.ld_a_mem_label("BT_ON")
    b.call("BR_SHIFT")
    b.call("OB_STR")
    b.ld_hl_ixd(3)
    b.call("OB_STR")
    b.ld_a_mem_label("BT_OFF")
    b.call("BR_SHIFT")
    b.call("OB_STR")
    b.ld_hl_ixd(6)
    b.call("OB_STR")
    b.jp("OB_PRINT")

    # BR_SHIFT: A a shift -> HL its title.
    b.label("BR_SHIFT")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.push_hl()
    b.pop_de()
    b.add_hl_hl()
    b.add_hl_de()
    b.ld_de_label("BL_SHP")
    b.add_hl_de()
    b.jp("LDPTR")
