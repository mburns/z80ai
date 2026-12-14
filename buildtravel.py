"""
`GO TO`: travel by destination, on the device. `libtravel` is the reference.

    DO_GOTO   the verb: `GO <direction>`, or `GO TO` a place
    GT_ROOMS  the phrase against every room's name
    GT_DOORS  ... one word against every ring's door marks
    TR_ROUTE  the shortest route, breadth first by the exit bytes
    TR_STEP   the walk: a step and a rule pass a room, stopping where a
              rule prints or moves the player
    EN_STEP   whom one step on the stair passes, from `ENCTAB`
    EN_SAY    ... said on arrival

A destination is resolved by the name machinery `buildwho` already has:
`WHO_PHRASE` reads the place out of the line - dropping the `TO` - and
every room's name is normalised and fitted by `WHO_MATCH` and listed by
`WHO_ADD` exactly as a person's title is, so `go to level` is a tie asked
back and `go to judicial` is a room. Then a door's mark, then a person
through `WHO_SEEK`, whose door is the room. Nothing is read off the card.

The walk is the step moves and nothing else: each room entered is `HERE`
and one `RULES_RUN` - a pass and a tick - so the clock is charged what
walking charges, and the last room's pass is the `TURN` every command
ends on. `TR_SAID` is set by `A_PRINT` and `A_GOTO`; the walk stops on it.
"""

from __future__ import annotations

import libinterview
import libtravel
import libworld
from libez80 import EZ80Builder
from libworld import DIRECTIONS, MAX_WORD_LEN, NONE, NOWHERE, World

#: An `ENCTAB` row: the `WHO_NAMES` row a person must be known by (0 for a
#: shift or the porters), the title, the turn of the day, how many turns,
#: the lowest and highest level, and how it is said.
ENC_ROW = 3 + 3 + 1 + 1 + 1 + 1 + 1

MESSAGES: dict[str, str] = {
    "GS_WHERE": "Go where? GO TO a level, a department, a door or a name.",
    "GS_THERE": libtravel.THERE,
    "GS_APOS": "'s door, ",
    "GS_THEDOOR": "The door ",
    "GS_ISHERE": " is here on the ring. KNOCK ",
    "GS_TOCALL": " to call.",
    "GS_NOWAY": "There is no way there from here.",
    "GS_NOPLACE": "You do not know anywhere or anybody called '",
    "GS_PASSED": libtravel.PASSED,
    **{f"GS_TAIL{i}": tail for i, tail in enumerate(libtravel.TAILS)},
}


def emit_routines(b: EZ80Builder, world: World) -> None:
    """Everything above. `buildif.emit_world_routines` calls this."""
    libtravel.check_levels(world)
    _emit_verb(b, world)
    _emit_rooms(b, world)
    _emit_doors(b, world)
    _emit_roles(b, world)
    _emit_route(b, world)
    _emit_walk(b, world)
    _emit_encounter(b, world)


def emit_tables(b: EZ80Builder, world: World) -> None:
    """`LEVELTAB`, a landing's level a room, and `ENCTAB`."""
    b.label("LEVELTAB")
    for room in range(len(world.rooms)):
        b.db(libtravel.stair_level(world, room))
    table = libtravel.rows(world)
    b.label("ENCTAB")
    for index, row in enumerate(table):
        if row.name is None:
            b.d24(0)
            b.fixup_word(f"ENC_T{index}")
        else:
            b.fixup_word(f"WHO_R{row.name}")
            b.fixup_word(f"WHO_T{row.name}")
        for value in (row.tod, row.turns, row.lo, row.hi, row.tail):
            b.db(value)
    for index, row in enumerate(table):
        if row.name is None:
            b.label(f"ENC_T{index}")
            b.ascii(row.title)
            b.db(0)
    if world.roles:
        # The words as typed to `GO TO`, whole, and as `SPLIT` keeps them for
        # `ASK`; what a role is (room, the flag that moves it, and the room it
        # moves to); and what `ASK` says of each.
        for label, cut in (("ROLEW", None), ("ROLEA", MAX_WORD_LEN)):
            b.label(label)
            for index, role in enumerate(world.roles):
                word = role.word[:cut]
                b.db(len(word))
                b.ascii(word)
                b.db(index)
            b.db(0)
        b.label("ROLETAB")
        for role in world.roles:
            b.db(role.room, role.flag, role.flag_room)
        b.label("ROLELINES")
        for index in range(len(world.roles)):
            b.fixup_word(f"ROLE_L{index}")
        for index, role in enumerate(world.roles):
            b.label(f"ROLE_L{index}")
            b.ascii(libinterview.role_ask(role))
            b.db(0)
    for label, text in MESSAGES.items():
        b.label(label)
        b.ascii(text)
        b.db(0)


def emit_ram(b: EZ80Builder, world: World) -> None:
    """Scratch. The parents a route is found with are a byte a room, and so
    is the queue - which the route is then written over, since the search
    is done with it by then. None of it is overlay."""
    for name in ("GT_R", "GT_DIR", "TR_DEST", "TR_PREV", "TR_NEXT", "TR_LEN",
                 "TR_IDX", "TR_SAID", "TR_CUR", "TR_T", "TR_QH", "TR_QT",
                 "EN_LIM", "EN_FROM", "EN_LEVEL", "EN_DOWN",
                 "EN_SDOWN", "EN_TAIL"):
        b.label(name)
        b.db(0)
    for name in ("TR_EXITS", "EN_TITLE"):
        b.label(name)
        b.d24(0)
    b.label("TR_PARENT")
    b.ds(len(world.rooms))
    b.label("TR_QUEUE")
    b.label("TR_PATH")
    b.ds(len(world.rooms))


def _emit_verb(b: EZ80Builder, world: World) -> None:
    """DO_GOTO: `GO NORTH` is `NORTH`; anything else is a place. With `TO`
    a place is tried first and a direction word only if nothing is called
    that, so `go to down deep stair` is the room. GT_DIR is the direction,
    or `NOWHERE`. Nothing that goes nowhere is a turn."""
    b.label("DO_GOTO")
    b.ld_a_n(NOWHERE)
    b.ld_mem_label_a("GT_DIR")
    b.ld_a_mem_label("W2LEN")
    b.or_a()
    b.jp_z("GT_WHERE")
    b.ld_hl_label("VERBS")
    b.ld_de_label("W2")
    b.ld_a_mem_label("W2LEN")
    b.call("LOOKUP")
    b.jr_c("GT_PLACE")
    b.cp_n(len(DIRECTIONS))
    b.jr_nc("GT_PLACE")
    b.ld_mem_label_a("GT_DIR")
    b.call("GT_HASTO")
    b.jr_z("GT_PLACE")
    b.label("GT_DIRGO")
    b.ld_a_mem_label("GT_DIR")
    b.ld_mem_label_a("VERB")
    b.jp("DO_GO")

    # GT_HASTO: zero flag when the word after the verb is TO.
    b.label("GT_HASTO")
    b.ld_a_mem_label("INPLEN")
    b.ld_b_a()
    b.ld_hl_label("INPBUF")
    b.call("WP_SKIPSP")
    b.call("WP_SKIPWD")
    b.call("WP_SKIPSP")
    b.ld_a_b()
    b.cp_n(2)
    b.jr_c("GTH_NO")
    b.ld_a_hl()
    b.call("UPPER")
    b.cp_n(ord("T"))
    b.ret_nz()
    b.inc_hl()
    b.ld_a_hl()
    b.call("UPPER")
    b.cp_n(ord("O"))
    b.ret_nz()
    b.ld_a_b()
    b.cp_n(2)
    b.ret_z()                        # TO ends the line
    b.inc_hl()
    b.ld_a_hl()
    b.cp_n(ord(" "))
    b.ret()
    b.label("GTH_NO")
    b.ld_a_n(1)
    b.or_a()                         # not zero: no TO
    b.ret()

    b.label("GT_PLACE")
    b.xor_a()
    b.call("WHO_PHRASE")
    b.ld_a_mem_label("WHO_WORDS")
    b.or_a()
    b.jp_z("GT_WHERE")
    b.call("GT_FIND")
    b.or_a()
    b.jp_z("GT_NOBODY")
    b.cp_n(2)
    b.jp_nc("GT_TIE")
    b.ld_a_mem_label("WHO_ROOM")
    b.cp_n(NONE)
    b.jp_nz("GT_GO")
    b.call("WHO_WHERE")              # "Nobody can tell you where ... lives."
    b.jp("NOTURN")

    b.label("GT_TIE")                # WHO_PLACE says somebody or somewhere
    b.call("ASKAPPEND")
    b.call("WHO_TIE")
    b.ld_a_n(1)
    b.call("TIE_ARM")                # its answer is a place, to be fitted so
    b.jp("NOTURN")                   # a question back is not a turn

    # GT_FIND: WHO_BUF as a place -> A how many it fits, as `destination`:
    # a room's name, then one word as a door's mark, then a name or an
    # address. Also what an answer to a tie is tried with.
    b.label("GT_FIND")
    b.call("GT_ROOMS")
    b.or_a()
    b.ret_nz()
    if world.doors or world.roles:
        b.ld_a_mem_label("WHO_WORDS")
        b.cp_n(1)
        b.jr_nz("GF_NAMES")
        if world.doors:
            b.call("GT_DOORS")
            b.or_a()
            b.ret_nz()
        if world.roles:
            b.call("GT_ROLES")
            b.or_a()
            b.ret_nz()
    b.label("GF_NAMES")
    b.jp("WHO_SEEK")

    b.label("GT_NOBODY")
    b.ld_a_mem_label("GT_DIR")
    b.cp_n(NOWHERE)
    b.jp_nz("GT_DIRGO")              # nowhere called that: the direction
    b.call("ASKAPPEND")
    b.call("OB_RESET")
    b.ld_hl_label("GS_NOPLACE")
    b.call("OB_STR")
    b.ld_hl_label("WHO_BUF")
    b.call("OB_STR")
    b.ld_hl_label("WS_NAMEQ")
    b.call("OB_STR")
    b.call("OB_PRINT")
    b.jp("NOTURN")

    # Already there. If it was a door that was asked for - by its mark, an
    # address, or its household's name - the door's mark and what to do
    # about it: "Eric Morris's door, 430A, is here on the ring. KNOCK 430A
    # to call." `libtravel.already_there`.
    b.label("GT_THERE")
    if world.doors:
        b.ld_a_mem_label("WHO_DOOR_ID")
        b.cp_n(NONE)
        b.jr_z("GT_THERE0")
        b.call("OB_RESET")
        b.call("DOORHERE")
        b.ld_a_mem_label("WHO_DOOR_ID")
        b.call("DOORSUBJ")
        b.push_hl()
        b.ld_de_nn(0)
        b.or_a()
        b.sbc_hl_de()
        b.pop_hl()
        b.jr_z("GTT_BARE")
        b.call("OB_STR")
        b.ld_hl_label("GS_APOS")
        b.call("OB_STR")
        b.call("OB_WORD")
        b.ld_a_n(ord(","))
        b.call("OB_PUT")
        b.jr("GTT_TAIL")
        b.label("GTT_BARE")
        b.ld_hl_label("GS_THEDOOR")
        b.call("OB_STR")
        b.call("OB_WORD")
        b.label("GTT_TAIL")
        b.ld_hl_label("GS_ISHERE")
        b.call("OB_STR")
        b.call("OB_WORD")
        b.ld_hl_label("GS_TOCALL")
        b.call("OB_STR")
        b.call("OB_PRINT")
        b.jp("NOTURN")
    else:
        b.jp("GT_THERE0")
    for label, message in (("GT_WHERE", "GS_WHERE"), ("GT_THERE0", "GS_THERE"),
                           ("GT_NOWAY", "GS_NOWAY")):
        b.label(label)
        b.ld_hl_label(message)
        b.call("PRWRAP")
        b.call("PRNL")
        b.jp("NOTURN")


def _emit_rooms(b: EZ80Builder, world: World) -> None:
    """GT_ROOMS: WHO_BUF against every room's name -> A, how many fit best,
    the first in WHO_ROOM and WHO_TITLE, as `WHO_FIND` leaves a person."""
    b.label("GT_ROOMS")
    b.xor_a()
    b.ld_mem_label_a("WHO_COUNT")
    b.ld_mem_label_a("WHO_KIND")
    b.inc_a()
    b.ld_mem_label_a("WHO_PLACE")
    # The room the player is in goes first, so a tie names it if it fits.
    b.ld_a_mem_label("HERE")
    b.ld_mem_label_a("GT_R")
    b.call("GTR_ONE")
    b.xor_a()
    b.ld_mem_label_a("GT_R")
    b.label("GTR_LP")
    b.ld_a_mem_label("GT_R")
    b.ld_hl_label("HERE")
    b.cp_hl()
    b.jr_z("GTR_NEXT")               # that was first
    b.call("GTR_ONE")
    b.label("GTR_NEXT")
    b.ld_a_mem_label("GT_R")
    b.inc_a()
    b.ld_mem_label_a("GT_R")
    b.cp_n(len(world.rooms))
    b.jr_c("GTR_LP")
    b.ld_a_mem_label("WHO_COUNT")
    b.ret()

    # GTR_ONE: the phrase against room GT_R's name, listed if it fits. A room
    # is not a door: WHO_D says so, which `GT_THERE` reads.
    b.label("GTR_ONE")
    b.ld_a_mem_label("GT_R")
    b.call("ROOMROW")
    b.call("LDPTR")                  # the room's name
    b.call("WHO_QUICK")
    b.ret_c()
    b.ld_de_label("WHO_TBUF")
    b.call("WHO_NORM")
    b.call("WHO_MATCH")
    b.or_a()
    b.ret_z()
    b.ld_c_a()
    b.ld_a_mem_label("GT_R")
    b.call("ROOMROW")
    b.call("LDPTR")
    b.ld_mem_label_hl("WHO_T")
    b.ld_a_mem_label("GT_R")
    b.ld_mem_label_a("WHO_R")
    b.ld_a_n(NONE)
    b.ld_mem_label_a("WHO_D")
    b.ld_a_c()
    b.jp("WHO_ADD")


def _emit_doors(b: EZ80Builder, world: World) -> None:
    """GT_DOORS: one word against the door marks of every room that has
    any -> A, how many rooms have one, each listed by the room's name."""
    if not world.doors:
        return
    b.label("GT_DOORS")
    b.xor_a()
    b.ld_mem_label_a("WHO_COUNT")
    b.ld_mem_label_a("WHO_KIND")
    b.inc_a()
    b.ld_mem_label_a("WHO_PLACE")
    # A door on this ring is no tie: it is here, and said to be.
    b.call("DOORHERE")
    b.jr_z("GTD_ALL")
    b.ld_de_label("WHO_BUF")
    b.ld_a_mem_label("WHO_LEN")
    b.call("LOOKUP")
    b.jr_c("GTD_ALL")
    b.ld_c_a()
    b.ld_a_mem_label("HERE")
    b.ld_mem_label_a("GT_R")
    b.ld_a_c()
    b.call("GTD_HIT")
    b.ld_a_mem_label("WHO_COUNT")
    b.ret()
    b.label("GTD_ALL")
    b.xor_a()
    b.ld_mem_label_a("GT_R")
    b.label("GTD_LP")
    b.ld_a_mem_label("GT_R")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()                    # x16, the DOORTAB stride
    b.ld_de_label("DOORTAB")
    b.add_hl_de()
    b.call("LDPTR")                  # the room's word table, or 0
    b.ld_de_nn(0)
    b.or_a()
    b.sbc_hl_de()
    b.jr_z("GTD_NEXT")
    b.ld_de_label("WHO_BUF")
    b.ld_a_mem_label("WHO_LEN")
    b.call("LOOKUP")
    b.jr_c("GTD_NEXT")
    b.call("GTD_HIT")
    b.label("GTD_NEXT")
    b.ld_a_mem_label("GT_R")
    b.inc_a()
    b.ld_mem_label_a("GT_R")
    b.cp_n(len(world.rooms))
    b.jr_c("GTD_LP")
    b.ld_a_mem_label("WHO_COUNT")
    b.ret()

    # GTD_HIT: a `LOOKUP` hit of WHO_BUF - A its id, HL past its word - on
    # room GT_R, listed by the room's name, with its mark for `GT_THERE`.
    b.label("GTD_HIT")
    b.ld_mem_label_a("WHO_D")
    b.ld_a_mem_label("WHO_LEN")
    b.inc_a()
    b.ld_de_nn(0)
    b.ld_e_a()
    b.or_a()
    b.sbc_hl_de()
    b.ld_mem_label_hl("WHO_W")
    b.ld_a_mem_label("GT_R")
    b.ld_mem_label_a("WHO_R")
    b.call("ROOMROW")
    b.call("LDPTR")
    b.ld_mem_label_hl("WHO_T")
    b.ld_a_n(libworld.FULL)
    b.jp("WHO_ADD")


def _emit_roles(b: EZ80Builder, world: World) -> None:
    """GT_ROLES: one word against `ROLEW` -> A, 1 if it is a role, listed by
    the name of the room it is in - the one `Role.at` says with these
    flags - and 0 if not; `libtravel.destination`. And ASK_NOROLE, which
    `ASK` jumps to for a name nobody has: a role says its place's command,
    a word that is not one is `ASK_NOBODY` as ever."""
    if not world.roles:
        return
    b.label("GT_ROLES")
    b.xor_a()
    b.ld_mem_label_a("WHO_COUNT")
    b.ld_mem_label_a("WHO_KIND")
    b.inc_a()
    b.ld_mem_label_a("WHO_PLACE")
    b.ld_hl_label("ROLEW")
    b.ld_de_label("WHO_BUF")
    b.ld_a_mem_label("WHO_LEN")
    b.call("LOOKUP")
    b.jr_c("GTRO_NO")
    b.call("RO_ROW")                 # HL the role's row
    b.ld_a_hl()
    b.ld_c_a()                       # its room, unless a flag moves it
    b.inc_hl()
    b.ld_a_hl()
    b.cp_n(NONE)
    b.jr_z("GTRO_ROOM")
    b.push_hl()
    b.ld_hl_label("FLAGS")
    b.ld_de_nn(0)
    b.ld_e_a()
    b.add_hl_de()
    b.ld_a_hl()
    b.pop_hl()
    b.or_a()
    b.jr_z("GTRO_ROOM")
    b.inc_hl()
    b.ld_a_hl()
    b.ld_c_a()
    b.label("GTRO_ROOM")
    b.ld_a_c()
    b.ld_mem_label_a("WHO_R")
    b.call("ROOMROW")
    b.call("LDPTR")
    b.ld_mem_label_hl("WHO_T")
    b.ld_a_n(NONE)
    b.ld_mem_label_a("WHO_D")
    b.ld_a_n(libworld.FULL)
    b.call("WHO_ADD")
    b.ld_a_mem_label("WHO_COUNT")
    b.ret()
    b.label("GTRO_NO")
    b.xor_a()
    b.ret()

    # RO_ROW: A a role -> HL its `ROLETAB` row, three bytes.
    b.label("RO_ROW")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.push_hl()
    b.pop_de()
    b.add_hl_hl()
    b.add_hl_de()
    b.ld_de_label("ROLETAB")
    b.add_hl_de()
    b.ret()

    b.label("ASK_NOROLE")
    b.ld_hl_label("ROLEA")
    b.ld_de_label("W2")
    b.ld_a_mem_label("W2LEN")
    b.call("LOOKUP")
    b.jp_c("ASK_NOBODY")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.push_hl()
    b.pop_de()
    b.add_hl_hl()
    b.add_hl_de()                    # x3, a pointer a role
    b.ld_de_label("ROLELINES")
    b.add_hl_de()
    b.call("LDPTR")
    b.call("PRWRAP")
    b.call("PRNL")
    b.jp("TURN")


def _emit_route(b: EZ80Builder, world: World) -> None:
    """TR_ROUTE: HERE to TR_DEST -> carry when there is no way, else the
    rooms entered in TR_PATH and how many in TR_LEN. Breadth first, the
    exits in table order, which is `libtravel.route`."""
    b.label("TR_ROUTE")
    b.ld_hl_label("TR_PARENT")
    b.ld_b_n(len(world.rooms))       # a byte a room, and no more
    b.ld_a_n(NOWHERE)
    b.label("TRR_CLR")
    b.ld_hl_a()
    b.inc_hl()
    b.djnz("TRR_CLR")
    b.ld_a_mem_label("HERE")
    b.call("TR_PARP")
    b.ld_hl_a()                      # the start is its own parent
    b.ld_mem_label_a("TR_QUEUE")
    b.xor_a()
    b.ld_mem_label_a("TR_QH")
    b.inc_a()
    b.ld_mem_label_a("TR_QT")

    b.label("TRR_POP")
    b.ld_a_mem_label("TR_QH")
    b.ld_hl_label("TR_QT")
    b.cp_hl()
    b.jp_z("TRR_FAIL")               # the queue ran dry
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.ld_de_label("TR_QUEUE")
    b.add_hl_de()
    b.inc_a()
    b.ld_mem_label_a("TR_QH")
    b.ld_a_hl()
    b.ld_mem_label_a("TR_CUR")
    b.ld_hl_label("TR_DEST")
    b.cp_hl()
    b.jp_z("TRR_FOUND")
    b.call("ROOMROW")
    b.ld_de_nn(6)
    b.add_hl_de()
    b.ld_mem_label_hl("TR_EXITS")
    b.ld_b_n(len(DIRECTIONS))
    b.label("TRR_EXIT")
    b.push_bc()
    b.ld_hl_mem_label("TR_EXITS")
    b.ld_a_hl()
    b.inc_hl()
    b.ld_mem_label_hl("TR_EXITS")
    b.cp_n(NOWHERE)
    b.jr_z("TRR_ENEXT")
    b.ld_mem_label_a("TR_T")
    b.call("TR_PARP")
    b.ld_a_hl()
    b.cp_n(NOWHERE)
    b.jr_nz("TRR_ENEXT")             # seen
    b.ld_a_mem_label("TR_CUR")
    b.ld_hl_a()
    b.ld_a_mem_label("TR_QT")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.inc_a()
    b.ld_mem_label_a("TR_QT")
    b.ld_de_label("TR_QUEUE")
    b.add_hl_de()
    b.ld_a_mem_label("TR_T")
    b.ld_hl_a()
    b.label("TRR_ENEXT")
    b.pop_bc()
    b.djnz("TRR_EXIT")
    b.jp("TRR_POP")

    # Found: count the steps back to HERE, then write them in from the end.
    b.label("TRR_FOUND")
    b.ld_c_n(0)
    b.ld_a_mem_label("TR_DEST")
    b.label("TRR_COUNT")
    b.ld_hl_label("HERE")
    b.cp_hl()
    b.jr_z("TRR_FILL")
    b.inc_c()
    b.call("TR_PARP")
    b.ld_a_hl()
    b.jr("TRR_COUNT")
    b.label("TRR_FILL")
    b.ld_a_c()
    b.ld_mem_label_a("TR_LEN")
    b.ld_a_mem_label("TR_DEST")
    b.label("TRR_PUT")
    b.ld_hl_label("HERE")
    b.cp_hl()
    b.jr_z("TRR_DONE")
    b.dec_c()
    b.ld_b_a()
    b.ld_hl_nn(0)
    b.ld_a_c()
    b.ld_l_a()
    b.ld_de_label("TR_PATH")
    b.add_hl_de()
    b.ld_a_b()
    b.ld_hl_a()
    b.call("TR_PARP")
    b.ld_a_hl()
    b.jr("TRR_PUT")
    b.label("TRR_DONE")
    b.or_a()
    b.ret()
    b.label("TRR_FAIL")
    b.scf()
    b.ret()

    # TR_PARP: A a room -> HL its byte in TR_PARENT. Keeps A and C.
    b.label("TR_PARP")
    b.push_de()
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.ld_de_label("TR_PARENT")
    b.add_hl_de()
    b.pop_de()
    b.ret()


def _emit_walk(b: EZ80Builder, world: World) -> None:
    """GT_GO: to WHO_ROOM, a room at a time. Every room but the last is a
    step and a rule pass here; the last is described, with whoever was
    passed, and its pass is the `TURN` the command ends on - so a journey
    of N rooms is N turns, as N steps are."""
    b.label("GT_GO")
    b.ld_a_mem_label("WHO_ROOM")
    b.ld_mem_label_a("TR_DEST")
    b.ld_hl_label("HERE")
    b.cp_hl()
    b.jp_z("GT_THERE")
    b.call("TR_ROUTE")
    b.jp_c("GT_NOWAY")
    b.xor_a()
    b.ld_mem_label_a("TR_IDX")
    b.ld_a_n(len(libtravel.rows(world)))
    b.ld_mem_label_a("EN_LIM")       # nobody passed yet

    b.label("TR_STEP")
    b.ld_a_mem_label("TR_IDX")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.ld_de_label("TR_PATH")
    b.add_hl_de()
    b.ld_a_hl()
    b.ld_mem_label_a("TR_NEXT")
    b.ld_a_mem_label("HERE")
    b.ld_mem_label_a("TR_PREV")
    b.ld_a_mem_label("TR_NEXT")
    b.ld_mem_label_a("HERE")
    b.call("EN_STEP")
    b.ld_a_mem_label("TR_IDX")
    b.inc_a()
    b.ld_mem_label_a("TR_IDX")
    b.ld_hl_label("TR_LEN")
    b.cp_hl()
    b.jr_z("TR_LAST")
    b.xor_a()
    b.ld_mem_label_a("TR_SAID")
    b.call("RULES_RUN")
    b.ld_a_mem_label("TR_SAID")
    b.or_a()
    b.jr_z("TR_STEP")

    # Something happened on this landing: the walk stops where it did. A
    # rule that moved the player has described where to already.
    b.and_n(2)
    b.jp_nz("NOTURN")
    b.call("DESCRIBE")
    b.jp("NOTURN")

    b.label("TR_LAST")
    b.ld_a_mem_label("EN_LIM")
    b.cp_n(len(libtravel.rows(world)))
    b.call_nz("EN_SAY")              # somebody was passed
    b.call("DESCRIBE")
    b.jp("TURN")


def _emit_encounter(b: EZ80Builder, world: World) -> None:
    """EN_STEP: whom the step from TR_PREV to HERE passes, if it is on the
    stair and nobody has been passed yet - the first live `ENCTAB` row, a
    person only once known. A hit zeroes EN_LIM, so the line is the first
    sighting in time. `libtravel.sighting`. EN_SAY says it."""
    table = libtravel.rows(world)
    b.label("EN_STEP")
    b.ld_a_mem_label("EN_LIM")
    b.or_a()
    b.ret_z()                        # somebody has been passed already
    if not table:
        b.ret()
    else:
        b.ld_a_mem_label("TR_PREV")
        b.call("EN_LEVELOF")
        b.or_a()
        b.ret_z()
        b.ld_mem_label_a("EN_FROM")
        b.ld_a_mem_label("HERE")
        b.call("EN_LEVELOF")
        b.or_a()
        b.ret_z()
        b.ld_mem_label_a("EN_LEVEL")
        b.ld_hl_label("EN_FROM")
        b.cp_hl()
        b.ld_a_n(0)
        b.jr_c("ENS_UP")
        b.inc_a()                    # deeper than the last landing: down
        b.label("ENS_UP")
        b.ld_mem_label_a("EN_DOWN")
        b.call("TIMEOFDAY")
        b.ld_ix_label("ENCTAB")
        b.ld_b_n(len(table))
        b.label("ENS_LP")
        b.push_bc()
        b.ld_a_ixd(6)
        b.ld_c_a()
        b.ld_a_mem_label("TD_TOD")
        b.sub_c()
        b.jr_nc("ENS_TOD")
        b.add_a_n(libworld.DAY)      # since the change, round the day
        b.label("ENS_TOD")
        b.ld_c_a()
        b.ld_a_ixd(7)
        b.ld_b_a()
        b.ld_a_c()
        b.cp_b()
        b.jp_nc("ENS_NEXT")          # over, or not yet
        b.ld_a_ixd(8)
        b.ld_b_a()
        b.ld_a_mem_label("EN_LEVEL")
        b.cp_b()
        b.jp_c("ENS_NEXT")           # above them
        b.ld_a_ixd(9)
        b.ld_b_a()
        b.ld_a_mem_label("EN_LEVEL")
        b.cp_b()
        b.jr_z("ENS_IN")
        b.jp_nc("ENS_NEXT")          # below them
        b.label("ENS_IN")
        b.ld_hl_ixd(0)
        b.ld_de_nn(0)
        b.or_a()
        b.sbc_hl_de()
        b.jr_z("ENS_HIT")            # a shift, or the porters
        b.push_ix()
        b.push_hl()
        b.pop_ix()
        b.call("WHO_KNOWN")
        b.pop_ix()
        b.jp_nc("ENS_NEXT")          # a person not yet known is not named
        b.label("ENS_HIT")
        b.ld_hl_ixd(3)
        b.ld_mem_label_hl("EN_TITLE")
        b.ld_a_ixd(10)
        b.ld_mem_label_a("EN_TAIL")
        b.ld_a_mem_label("EN_DOWN")
        b.ld_mem_label_a("EN_SDOWN")
        b.xor_a()
        b.ld_mem_label_a("EN_LIM")   # the first sighting in time is the one
        b.pop_bc()
        b.ret()
        b.label("ENS_NEXT")
        b.ld_de_nn(ENC_ROW)
        b.add_ix_de()
        b.pop_bc()
        b.dec_b()
        b.jp_nz("ENS_LP")
        b.ret()

    b.label("EN_LEVELOF")
    b.ld_hl_nn(0)
    b.ld_l_a()
    b.ld_de_label("LEVELTAB")
    b.add_hl_de()
    b.ld_a_hl()
    b.ret()

    # EN_SAY: "On the stair you passed First Shift, coming on."
    b.label("EN_SAY")
    b.call("OB_RESET")
    b.ld_hl_label("GS_PASSED")
    b.call("OB_STR")
    b.ld_hl_mem_label("EN_TITLE")
    b.call("OB_STR")
    b.ld_a_mem_label("EN_TAIL")
    b.cp_n(libtravel.PORTERS)
    b.jr_nz("ESY_TAIL")
    b.ld_a_mem_label("EN_SDOWN")     # which way the player was going then
    b.or_a()
    b.ld_a_n(libtravel.PORTERS)
    b.jr_nz("ESY_TAIL")              # going down, they come up
    b.inc_a()
    b.label("ESY_TAIL")
    for index in range(len(libtravel.TAILS)):
        b.cp_n(index)
        b.ld_hl_label(f"GS_TAIL{index}")
        b.jr_z("ESY_PUT")
    b.label("ESY_PUT")
    b.call("OB_STR")
    b.jp("OB_PRINT")
