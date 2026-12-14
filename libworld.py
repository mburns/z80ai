"""
A world small enough to hold in SRAM, and the tables an eZ80 walks it with.

The oracle answers questions *about* a corpus on a card. This is the other
half of issue #62: somewhere you are, which changes when you say so. The two
are deliberately different machines - see `data/silo/README.md` - and the
difference starts here, with a world that is resident rather than read.

## Why resident

`buildwikibin`'s card costs about 4,600 bytes of I/O and 370,000 instructions
to answer one question, which is fine for a question and hopeless for a step.
An Interactive Fiction takes a turn every few seconds and most turns are
`NORTH`. A move has to be free, and the only way it is free is if nothing about
it touches the card.

So the world is tables in the image and one small mutable overlay in RAM:

    rooms      name, description, six exits          fixed stride, in the image
    things     name, description, starting place     fixed stride, in the image
    where[]    thing -> where it is now              one byte each, in RAM
    flags[]    one bit a proposition                 in RAM

Only `where` and `flags` change, which is what makes a saved game small: the
image is the same on every card, so a save is the overlay and nothing else.

## Sizes, which are not the problem

A room is 8 bytes of table plus its text, a thing 5 plus its text. Three
hundred rooms and two hundred things is 4,400 bytes of table - against 388 KB
of free SRAM the accumulator does not want. Prose dominates, and #67 already
measured that a card holds far more of it than anybody will write.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import NamedTuple, TypeVar

import libnames

_T = TypeVar("_T")

#: The directions a room can lead in, in table order. Six is what a silo needs
#: - four around, two along the stair - and each is one byte in a room's row,
#: so adding a seventh costs every room a byte whether it leads anywhere.
DIRECTIONS: tuple[str, ...] = ("NORTH", "SOUTH", "EAST", "WEST", "UP", "DOWN")

#: Short forms a player actually types. Mapped here rather than in the parser
#: so that a world with different geography can rename them.
ALIASES: dict[str, str] = {
    "N": "NORTH", "S": "SOUTH", "E": "EAST", "W": "WEST",
    "U": "UP", "D": "DOWN",
}

#: The longest word the parser will hold, and therefore the longest a thing can
#: be named. Here rather than in `buildif` for the same reason `ALIASES` is: it
#: is a fact about the vocabulary a world may use, which an author has to obey
#: while writing one and `World.check` is what tells them so.
MAX_WORD_LEN = 12

#: The longest line the console reads, and therefore the longest a thing's
#: `subject` may be: consulting one copies it into the same `INPBUF` a player
#: types into, so anything longer would be a question truncated mid-word.
MAX_INPUT_LEN = 60

#: No exit that way. 255 rooms is the limit a one-byte room id implies, and a
#: world that wants more wants a different overlay rather than a wider table.
NOWHERE = 0xFF

#: Where a thing is when the player has it, rather than in a room.
CARRIED = 0xFE

#: No gate on a line of dialogue, and no flag set by speaking it. `NOWHERE`
#: bounds rooms and this bounds the two optional fields of a line, which are
#: the only bytes in any table that are allowed to be absent.
NONE = 0xFF

#: Words the splitter drops between the ones that mean something, so `ASK
#: MARNES ABOUT ALLISON` reaches the same slots as `ASK MARNES ALLISON`.
#: `ABOUT` is also where a name before it ends and a name after it begins,
#: which is why it is first: `buildif` gives it an id of its own. `UNTIL`
#: is the last, so that `WAIT UNTIL THE CHANGEOVER` is `WAIT CHANGEOVER`.
NOISE_WORDS: tuple[str, ...] = ("ABOUT", "THE", "A", "AN", "TO", "AT", "FOR",
                                "UNTIL")

#: The most corpus people one world names (`World.names`). Image, not
#: overlay - a name costs a save file nothing - but every one is a title
#: the resolver normalises on every name typed, so it is bounded.
MAX_NAMES = 32

#: How many people a tie question lists before it says "or somebody else".
MAX_TIE = 4

#: What a casebook `Note` is to `SUSPECTS`: a suspect's motive (one a
#: suspect, and the row that makes them one), their alibi, or a record that
#: names them. `NOTES` lists all three alike.
MOTIVE, ALIBI, RECORD = 0, 1, 2
#: The longest line either listing composes, which is the device's
#: composing buffer (`buildwho.OUT_LEN`).
NOTE_LEN = 255
#: What the two say when there is nothing to list, and what `SUSPECTS`
#: says of a motive or an alibi not yet held.
NOTES_EMPTY = "Your notebook is empty. What the documents you pick up say is noted here."
SUSPECTS_UNKNOWN = "You do not know who the persons of interest are yet."
NONE_HELD = "none held"

#: What an `Answer` is asked. `NIGHT` is `ASK <person> ABOUT THE NIGHT`;
#: `ABOUT + k` is `ASK <person> ABOUT <World.names[k]>`, for the first
#: `ABOUT_NAMES` names; `SHOWN` is `SHOW <thing> TO <person>`. Each of the
#: first eight is a bit of the person's `HEARD` byte, which is what makes a
#: question asked twice one they remember.
NIGHT, ABOUT = 0, 1
ABOUT_NAMES = 7
SHOWN = ABOUT + ABOUT_NAMES
#: `TOPIC + k` is `ASK <person> ABOUT <World.interview_words[k]>`: a motive the
#: Judicial file names, by a word of it. Past `SHOWN`, so a topic is not a bit
#: of `HEARD` and is answered the same every time it is asked.
TOPIC = SHOWN + 1
#: The word after `ABOUT` that asks where somebody was. `THE` before it is
#: noise, so `ASK MORRIS ABOUT THE NIGHT` and `ASK MORRIS ABOUT NIGHT` are
#: one question.
NIGHT_WORD = "NIGHT"
#: What a person says before the answer to a question asked twice.
ASKED_ALREADY = "'You asked me that already.' "
#: What a person of the case says to a question nobody wrote them an answer
#: to, in a world with no card to answer it; and what anybody shown a
#: document that does not name them says. Neither has a name in it, so the
#: killer says them in the same words as everybody else.
SHRUG = "'I could not tell you about that.'"
NOT_MINE = "They look it over and hand it back. 'That is nothing to do with me.'"

#: How well a typed name fits a title: the whole name, or one word of it.
FULL, PART = 2, 1


@dataclass
class Room:
    name: str
    description: str
    #: direction -> room index. Missing means no exit that way.
    exits: dict[str, int] = field(default_factory=dict)


@dataclass
class Thing:
    name: str
    description: str
    #: Room index it starts in, or CARRIED.
    at: int
    #: Whether the player can pick it up. A door is scenery; a key is not.
    portable: bool = True
    #: What this thing is a reference to, in the archive's own words - the
    #: line `CONSULT` types at the terminal on the player's behalf.
    #:
    #: This is the whole of the join between the two programs. The card holds
    #: ten thousand people and the world can carry none of them; what it can
    #: carry is a *name*, on a ledger or a work order or a death notice, and a
    #: thing with a subject is that piece of paper. Without one, `CONSULT`
    #: says the screen has nothing to say about it - which is also the answer
    #: for a wrench.
    subject: str | None = None


@dataclass
class Topic:
    """Something that can be asked about, of the archive or of a person.

    One table for both, which is the point rather than a saving. A player who
    reads the incident report about the cistern pump and a player who asks the
    deputy about it have learned the same thing, and a world that recorded
    those separately would need every rule written twice.

    `docs` are article ids on the card. They are ids rather than titles because
    `buildwikibin` is handed a document count and never sees the index - see
    `resolve_topics`, which is where a title becomes a number.
    """

    #: What the author calls it. Never printed; it names the index in errors.
    name: str
    #: What a player may type. Uppercased into the topic word table.
    words: list[str]
    #: Article titles on the card that are about this. `resolve_topics`
    #: turns them into `docs`, and refuses one the card does not hold.
    titles: list[str] = field(default_factory=list)
    #: Article ids on the card that are about this, for the merged build.
    docs: list[int] = field(default_factory=list)
    #: What asking costs in attention. Most topics cost nothing.
    heat: int = 0
    #: What the archive says instead of the article while the topic is
    #: sealed. `None` uses `World.seal`. A sealed topic still marks itself
    #: asked and still costs its heat: the sealing is what was learned.
    censor: str | None = None
    #: Whether the topic starts sealed. `None` means "if it has censor text",
    #: which is what every world written before `A_SEAL` existed meant.
    sealed: bool | None = None
    #: What the archive says instead of the article while the topic is
    #: *altered* - the record as the Voice would have it read. In the image
    #: rather than on the card, for the same reason a seal is: a false record
    #: that could be found by searching for it would not be a false record.
    #: `A_ALTER` turns it on and `A_TRUTH` turns it off; a topic without one
    #: cannot be altered, and `check` says so.
    alter: str | None = None

    @property
    def starts_sealed(self) -> bool:
        return self.censor is not None if self.sealed is None else self.sealed


@dataclass
class Person:
    """Somebody standing in a room, who can be asked about a topic.

    Not a `Thing` with `portable=False`. A thing that cannot be carried is
    scenery and is listed as "You can see screen."; a person is listed by
    standing there, is asked rather than taken, and moves under `A_SEND`
    rather than `A_MOVE`. Sharing the table would have saved eight bytes and
    cost every message that mentions one.
    """

    name: str
    description: str
    #: Room index they start in.
    at: int
    #: What they say about a topic no line covers. The refuse class again:
    #: `IF.md` sets out why a confident answer to an unwritten question is
    #: worse than a deflection, and a person has the same failure a parser
    #: does. Every person needs one, so it is not optional.
    default: str


@dataclass
class Line:
    """One thing one person says about one topic.

    Rows are scanned in order and the first whose gate is satisfied wins, so
    the author writes the most specific line first. That ordering is the whole
    of the conditional-dialogue mechanism: there is no condition list here,
    because a line that needed one is a rule.
    """

    person: int
    topic: int
    text: str
    #: A flag that must be set for this line to be the one spoken, or `NONE`.
    gate: int = NONE
    #: A flag speaking it sets, or `NONE`. This is how a conversation teaches
    #: the world something - `C_ASKED` records that a topic came up, and this
    #: records that a particular person answered it.
    sets: int = NONE


@dataclass
class Door:
    """A dwelling's door on a corridor room: knocked on, never gone through.

    The silo has 2,088 opened dwellings and a room id is one byte, so a
    dwelling cannot be a room. It does not need to be. What a player wants
    from a flat is the name beside the door, and a door is that name and a
    sentence, in the image, with no overlay at all - nothing about a door
    ever changes, which is why it is not a `Thing`.

    `name` is what the player types, one word of at most `MAX_WORD_LEN`,
    unique within its room and not beyond: every floor has a `600A`, and
    `KNOCK` looks only at the doors of the room the player is standing in.
    """

    room: int
    name: str
    #: What knocking says. The whole sentence: the compiler writes it from
    #: the corpus, and the engine prints it.
    text: str
    #: Who answers when the door is *asked* - the title of the household's
    #: article on the card, resolved on the device through the name index.
    #: `None` is an empty flat: nobody answers. A door that can be asked is
    #: how ten thousand people on the card become people who talk.
    subject: str | None = None


@dataclass
class Name:
    """A corpus person the world can be told about by name, and where they
    live. Image, never overlay: nothing about a name changes.

    A name typed whole - `Lisa V. Morris`, or `Lisa Morris` for a title of
    that shape - resolves from anywhere. One word of it, `Morris`, resolves
    only once the player has met them (stands where their door is) or read
    about them (one of `flags` is set; a case sets the flag a document
    raises when it is picked up). No flags means known from the start. So
    "the people the player knows" is derived from the overlay the game
    already keeps, and costs it nothing.

    The household on every door in the room the player stands in is
    resolved the same way and needs no row here: those are the names beside
    the doors, which is what meeting somebody means on a ring.
    """

    title: str
    #: Index into `World.doors`: where they live, and so where `KNOCK`,
    #: `ASK` and `ACCUSE` reach them. None for somebody with no flat.
    door: int | None = None
    flags: tuple[int, ...] = ()
    #: Their shift, as `C_SHIFT` numbers it, and the room they work in -
    #: what `libtravel` reads to say whom the player passed on the stair.
    #: Written at build time from the corpus, so the device reads no card
    #: to know it. None for somebody with no shift or no workplace here.
    shift: int | None = None
    work: int | None = None


@dataclass(frozen=True)
class Role:
    """A place by what it is for: `GO TO ARCHIVIST` goes to Judicial, and
    `ASK ARCHIVIST` says that nobody here is called that and where to go.
    Image, all of it: a case writes its roles from where it put its documents,
    so a role costs no overlay and says nothing a document does not.

    With `flag` set - a document the player has picked up - the role is
    `flag_room` instead: the gate is where the gate log is kept, and once
    the log is held it is the level the log names.
    """

    #: One word, upper case: what the player types.
    word: str
    #: Where it is: an index into `World.rooms`.
    room: int
    #: A flag that, once set, moves the role to `flag_room`; or `NONE`.
    flag: int = NONE
    flag_room: int = NONE

    def at(self, flags: tuple[int, ...]) -> int:
        """The room this role is in, given the flags set."""
        if self.flag != NONE and flags[self.flag]:
            return self.flag_room
        return self.room


@dataclass(frozen=True)
class Note:
    """One line of the casebook: what a document says about somebody, shown
    once the player holds it. Image, never overlay - whether it shows is
    read off `FLAGS`, which the overlay already keeps.

    Every line stands alone. Nothing pairs a claim with the record that
    breaks it: putting the two side by side is the player's work, and a
    notebook that did it would be pointing at the killer.
    """

    #: Index into `World.names`: whose heading the line goes under.
    who: int
    text: str
    #: The flag that must be set for this line to show.
    seen: int
    #: `MOTIVE`, `ALIBI` or `RECORD`.
    kind: int = RECORD
    #: A motive's few words, for `SUSPECTS`.
    short: str | None = None

    def line(self) -> str:
        """The line as `NOTES` prints it, under its person's heading."""
        return f"- {self.text}."


@dataclass(frozen=True)
class Answer:
    """What one of `World.names` says, at their door, to one question.

    `Line`'s shape for the people of a case: rows scanned in order, the
    first whose gate is set is the one said, and saying it may set a flag.
    Image, all of it. The one thing it adds to the overlay is `HEARD`, a
    byte a name, so that a question asked twice is answered "You asked me
    that already" - and that changes what is printed, never what happens.
    """

    #: Index into `World.names`: who answers. They answer at their door.
    who: int
    #: `NIGHT`, `ABOUT + k`, or `SHOWN`.
    ask: int
    text: str
    #: For `SHOWN`, the thing shown; `NONE` otherwise.
    thing: int = NONE
    #: A flag that must be set for this to be the answer, or `NONE`.
    gate: int = NONE
    #: A flag saying it sets, or `NONE` - what the goal and the planner read.
    sets: int = NONE


class Who(NamedTuple):
    """A typed name resolved: the title, and their door (index into
    `World.doors`) or None.

    An address (`addr`) is a door and not a person: its title is the
    household if the door is on the player's ring and empty otherwise, since
    saying who lives behind a door from another floor is not an address's
    to tell."""

    title: str
    door: int | None
    addr: bool = False


def name_words(text: str) -> list[str]:
    """`libnames.normalize`'s words: what the device compares, word by word."""
    key = libnames.normalize(text)
    return key.split(" ") if key else []


def match_name(title: str, typed: str) -> int:
    """`FULL` if `typed` is the whole title - or `First Last` of `First M.
    Last` - `PART` if it is one word and the title's first or last, else 0.
    `WHO_MATCH` on the device, which `tests/test_names_as_nouns.py` holds
    to this."""
    t, p = name_words(title), name_words(typed)
    if not p:
        return 0
    if p == t or (len(t) == 3 and len(t[1]) == 1 and p == [t[0], t[2]]):
        return FULL
    if len(p) == 1 and len(t) >= 2 and p[0] in (t[0], t[-1]):
        return PART
    return 0


#: `phrase_of`'s third part: the name after the first word that is not
#: noise - `SHOW LOG TO MORRIS`, where that word is the thing shown.
AFTER_THING = 2


#: What a name typed as a possessive of a door ends in: `ERIC MORRIS'S DOOR`
#: is `ERIC MORRIS`, and the door is the one their name is beside.
POSSESSIVE_DOOR = "'S DOOR"


def phrase_span(line: str, part: int, verbed: bool = True
                ) -> tuple[str, tuple[int, int]]:
    """`phrase_of`'s words, upper-cased and not yet normalised, and where
    they start and end in `line` - the span a tie's answer is written over.
    `verbed` is whether the first word is a verb, which is dropped; an
    answer to a tie has none."""
    kept: list[tuple[str, int, int]] = []
    current = 0
    # On 0x20 alone, as the device splits: a tab or a non-breaking space is
    # part of a word, and normalising then drops it.
    start = 0
    words = []
    for word in line.split(" "):
        if word:
            words.append((word.upper(), start, start + len(word)))
        start += len(word) + 1
    for word, first, last in words[1:] if verbed else words:
        if word == "ABOUT":
            if current == 0:
                current = 1
                if part == 0:
                    break
                kept = []
            continue
        if word in NOISE_WORDS and not kept:
            continue
        if part == AFTER_THING and current == 0:
            current = AFTER_THING        # the thing, which is not the name
            continue
        if current == part:
            kept.append((word, first, last))
    text = " ".join(word for word, _, _ in kept)
    if len(text) > len(POSSESSIVE_DOOR) and text.endswith(POSSESSIVE_DOOR):
        text = text[:-len(POSSESSIVE_DOOR)]
    return text, (kept[0][1], kept[-1][2]) if kept else (0, 0)


def phrase_of(line: str, part: int, verbed: bool = True) -> str:
    """The name a command holds, normalised: everything after the verb up
    to `ABOUT` (part 0), or after it (part 1), or after the first word
    that is not noise (`AFTER_THING`). Leading noise words are dropped -
    `GO TO MORRIS`, `ASK THE MORRIS` - and the rest kept, since a middle
    initial can be `A`. A trailing `'S DOOR` is dropped. `WHO_PHRASE` on
    the device."""
    return libnames.normalize(phrase_span(line, part, verbed)[0])


def names_level(line: str) -> bool:
    """Whether the line says `ON LEVEL`, as two words one after the other.
    `430A ON LEVEL 47` begins with a mark this ring may have a door for, and
    it is the address that is meant, so a verb does not find its door by the
    first word then. `AD_ONLEVEL` on the device."""
    return " ON LEVEL " in " " + " ".join(w.upper() for w in line.split(" ") if w) + " "


_RING_LEVEL = re.compile(r"Level (\d+)(?![0-9A-Za-z])")


def ring_level(name: str) -> str | None:
    """The digits after `Level ` that a ring's name begins with, as written
    - a level is compared as text, so `47` is not `047` - or None for a room
    that is not named for a level. What an address's level is held to."""
    found = _RING_LEVEL.match(name)
    return found.group(1) if found else None


def address_forms(typed: str) -> list[tuple[str | None, str]]:
    """The ways a normalised phrase can be an address, as (level, mark) in
    the order they are tried, a level being None for `this ring`:

        47 430 A   47 430A   LEVEL 47 430A     the mark after a level
        430A ON LEVEL 47                       ... or before it
        430 A                                  the words run together

    A mark is the words after the level with the spaces taken out, which is
    how `430 A` is `430A`. One word is never an address: `430A` is a door
    mark, and `GO TO` and the verbs already read it as one. `AD_TRY` on the
    device, held to this by `tests/test_names_fuzz.py`."""
    words = name_words(typed)
    if words[:1] == ["LEVEL"] and len(words) > 2:
        words = words[1:]
    if len(words) < 2:
        return []
    forms: list[tuple[str | None, str]] = []
    if words[0].isdigit():
        forms.append((words[0], "".join(words[1:])))
    if len(words) >= 4 and words[-3:-1] == ["ON", "LEVEL"] and words[-1].isdigit():
        forms.append((words[-1], "".join(words[:-3])))
    forms.append((None, "".join(words)))
    return forms


def tie_question(typed: str, titles: list[str], count: int,
                 place: bool = False) -> str:
    """What the device asks when a name fits more than one person - or,
    with `place`, more than one room: the first `MAX_TIE` of them, and "or
    somebody else" (or "somewhere else") past that."""
    asked = " ".join(w.capitalize() for w in name_words(typed))
    if count > len(titles):
        other = "somewhere" if place else "somebody"
        return f"Which {asked}: {', '.join(titles)} or {other} else?"
    return f"Which {asked}: {', '.join(titles[:-1])} or {titles[-1]}?"


def ranked(candidates: list[tuple[int, str, _T]]) -> tuple[int, list[_T]]:
    """`(fit, title, what)` candidates in the order found -> how many fit
    best, and the first `MAX_TIE` of them. A worse fit than the best is
    dropped, and a title already listed is the same one found twice:
    `WHO_ADD` on the device, which only remembers the ones it lists, for
    people (`World.resolve`) and places (`libtravel`) alike."""
    best = max((kind for kind, _, _ in candidates), default=0)
    listed: list[str] = []
    found: list[_T] = []
    count = 0
    for kind, title, what in candidates:
        if kind != best or title.upper() in listed:
            continue
        if len(found) < MAX_TIE:
            listed.append(title.upper())
            found.append(what)
        count = min(255, count + 1)
    return count, found


#: Condition opcodes. Every condition in a rule must hold, which is the point:
#: `data/silo/README.md` sets out that a graph path composes and then stops at
#: conjunction, and a list of conditions ANDed together is the smallest thing
#: that does not.
C_AT = 0        # the player is in room `arg`
C_HAVE = 1      # the player is carrying thing `arg`
C_HERE = 2      # thing `arg` is in the room the player is in
C_FLAG = 3      # flag `arg` is set
C_NFLAG = 4     # flag `arg` is clear
C_CARRYING = 5  # the player is carrying at least `arg` things
C_ASKED = 6     # topic `arg` has been asked about, of the archive or a person
C_HEAT = 7      # attention stands at `arg` or above
C_WITH = 8      # person `arg` is in the room the player is in
C_TURN = 9      # the clock stands at `arg` or above: `arg` turns taken, up to 65,535
C_LOGGED = 10   # the archive's log holds `arg` questions or more, this game or before
C_SEALED = 11   # topic `arg` is sealed at the archive
C_ALTERED = 12  # topic `arg` is served altered at the archive
C_SHIFT = 13    # shift `arg` is on duty now: 0 First, 1 Second, 2 Third

#: Time of day, read off the clock rather than kept beside it. A turn is a
#: quarter of an hour, so a shift is 32 turns and a day 96: seed 7's
#: walkthrough of 132 commands sees four shift changes, which is what makes
#: a household sometimes out when its door is knocked on. A power of two,
#: because the device turns turns into hours with two shifts right.
TURNS_PER_HOUR = 4
#: Turns in a day, after which the shifts come round again.
DAY = 24 * TURNS_PER_HOUR
#: The hour on the clock at turn zero: First Shift coming on.
START_HOUR = 6
#: The hour each shift comes on duty, in `C_SHIFT` order, and how long it
#: lasts. The corpus has three shifts and `shift_is` says whose is whose;
#: the night one is 2200 to 0600, which is what the duty list always said.
SHIFT_STARTS: tuple[int, ...] = (6, 14, 22)
SHIFT_HOURS = 8


#: Where the device's clock stops. Time of day stops with it: 65,535 turns
#: is 682 days of quarter hours, and the hour on the wall stays where it
#: was. `hour_of` and `day_of` stop there too. `explore(cycle=True)` does
#: not - it keeps only the turn modulo the day once past the last deadline,
#: so it cannot know when 65,535 arrives - and the difference needs a game
#: 65,535 commands long to show.
CLOCK_TOP = 0xFFFF


def hour_of(turn: int) -> int:
    """The hour on the silo's clock after `turn` turns, 0 to 23."""
    return (START_HOUR + min(turn, CLOCK_TOP) // TURNS_PER_HOUR) % 24


def day_of(turn: int) -> int:
    """Whole days since midnight before the game opened."""
    return (START_HOUR * TURNS_PER_HOUR + min(turn, CLOCK_TOP)) // DAY


def on_duty(hour: int) -> int:
    """The shift working at `hour`, as `C_SHIFT` numbers them."""
    return next(index for index, start in enumerate(SHIFT_STARTS)
                if (hour - start) % 24 < SHIFT_HOURS)


def shift_of(turn: int) -> int:
    """The shift on duty after `turn` turns."""
    return on_duty(hour_of(turn))

#: Action opcodes. `A_MOVE` and `A_SEND` take two bytes because each names
#: something and a destination; everything else takes one.
A_SET = 0       # set flag `arg`
A_CLEAR = 1     # clear flag `arg`
A_PRINT = 2     # print message `arg`
A_GOTO = 3      # move the player to room `arg`
A_MOVE = 4      # move thing `arg` to `arg2`
A_HEAT = 5      # add `arg` to attention, saturating at 255
A_COOL = 6      # take `arg` off attention, floored at 0
A_SEND = 7      # move person `arg` to room `arg2`
#: The Voice's four. A seal and an alteration are both things the archive
#: does *to the record* rather than to the world, and both have an undo,
#: because a world where the archive can only close is one the player can
#: only lose - the same reason `A_COOL` exists beside `A_HEAT`.
A_SEAL = 8      # seal topic `arg`
A_UNSEAL = 9    # unseal topic `arg`
A_ALTER = 10    # serve topic `arg` altered
A_TRUTH = 11    # serve topic `arg` as written

CONDITION_NAMES = {C_AT: "AT", C_HAVE: "HAVE", C_HERE: "HERE", C_FLAG: "FLAG",
                   C_NFLAG: "NFLAG", C_CARRYING: "CARRYING", C_ASKED: "ASKED",
                   C_HEAT: "HEAT", C_WITH: "WITH", C_TURN: "TURN",
                   C_LOGGED: "LOGGED", C_SEALED: "SEALED", C_ALTERED: "ALTERED",
                   C_SHIFT: "SHIFT"}
ACTION_NAMES = {A_SET: "SET", A_CLEAR: "CLEAR", A_PRINT: "PRINT",
                A_GOTO: "GOTO", A_MOVE: "MOVE", A_HEAT: "HEAT",
                A_COOL: "COOL", A_SEND: "SEND", A_SEAL: "SEAL",
                A_UNSEAL: "UNSEAL", A_ALTER: "ALTER", A_TRUTH: "TRUTH"}


@dataclass
class Rule:
    """`when all of these, do all of those`, checked after every turn.

    Flat on purpose. There is no `or`, no nesting and no arithmetic beyond a
    count, because the question this answers is what the *smallest* step past
    a path buys - and the answer turns out to be three of the four things a
    path cannot express rather than all four. See `IF.md`.
    """

    #: (opcode, argument) pairs, all of which must hold.
    when: list[tuple[int, int]]
    #: (opcode, argument, argument) triples. The second argument is 0 unless
    #: the opcode is `A_MOVE`.
    then: list[tuple[int, int, int]]
    #: Fire at most once. Most rules are events rather than standing facts,
    #: and a rule that printed its message every turn would be a bug that
    #: looks like a design decision.
    once: bool = True


@dataclass(frozen=True)
class Reach:
    """What `World.reach` found, which is a ceiling rather than a description.

    Every field is a superset of what a player can really bring about - see
    `World.reach` for the three ways it errs upward and why that direction is
    the useful one.
    """

    #: Rooms the player can stand in.
    rooms: frozenset[int]
    #: Things that can be in the player's hands.
    held: frozenset[int]
    #: Things that can be in a room the player can stand in.
    present: frozenset[int]
    #: Flags that can be set.
    flags: frozenset[int]
    #: Rules that can fire. Anything outside this is dead code with a story
    #: attached, which is the bug this whole analysis exists to find.
    rules: frozenset[int]


@dataclass
class World:
    rooms: list[Room]
    things: list[Thing]
    #: Room the player starts in.
    start: int = 0
    #: Which room the archive terminal stands in, or None for a world with no
    #: card behind it. `buildwikibin` is what puts one there; the standalone
    #: `buildif` binary has no card to consult and says so.
    terminal: int | None = None
    #: Rules, checked in order after every turn that did something.
    rules: list[Rule] = field(default_factory=list)
    #: Messages rules print, by index.
    messages: list[str] = field(default_factory=list)
    #: How many one-bit propositions the world reserves. Costs one byte per
    #: eight and nothing else, so the number is a guess that can be generous.
    flags: int = 64
    #: What can be asked about, of the archive or of a person.
    topics: list[Topic] = field(default_factory=list)
    #: Who is standing about to be asked.
    people: list[Person] = field(default_factory=list)
    #: What they say, most specific first.
    lines: list[Line] = field(default_factory=list)
    #: Doors on corridor rooms, which are knocked on rather than entered.
    doors: list[Door] = field(default_factory=list)
    #: What the world is won by: a condition list in the same shape as
    #: `Rule.when`. `solve` is what makes it more than documentation - a goal
    #: no reachable state satisfies is a game that cannot be finished, and
    #: that is a build-time question rather than a playtesting one.
    goal: list[tuple[int, int]] = field(default_factory=list)
    #: What the card files are called: `SILO1.SAV` to `SILO9.SAV` for the
    #: slots and `SILO.LOG` for the archive's log. Four characters at most so
    #: that a slot digit and an extension still make an 8.3 name.
    save_name: str = "SILO"
    #: What the archive prints for a sealed topic that carries no `censor`
    #: text of its own. One sentence for the whole world, because a seal is
    #: the archive being *consistent* about what it will not say.
    seal: str = "RECORD SEALED. THIS ACCESS HAS BEEN LOGGED."
    #: Who did it: a person's name, or the household title on a door. `ACCUSE
    #: <name>` compares against this once and only once - the genre's one
    #: shot - and sets `won` or `lost`, which are flags the rules and the
    #: goal read like any other. The engine does not gate an accusation on
    #: evidence; an author who wants the clues found first puts them in the
    #: goal beside `won`, and the generator proves they are enough.
    culprit: str | None = None
    won: int | None = None
    lost: int | None = None
    win_text: str = "That is the whole of it, and nobody in the room says otherwise."
    lose_text: str = ("The deputy shakes his head. You had one accusation, and "
                      "that was it.")
    #: Corpus people the world can be told about by name (see `Name`). Not
    #: in `stamp`: a name is image, and adding one moves no overlay byte.
    names: list[Name] = field(default_factory=list)
    #: Whether a journey may say it passed one of `names` on the stair. Off
    #: unless the case opts in: a sighting comes from the person's real
    #: shift, and a case whose documents were not checked against that
    #: shift could have the stair contradict them (`libtravel`).
    sightings: bool = False
    #: Whether the narrator says the bell rang: one line on the turn a shift
    #: changes, and a fuller one the first time (`libtime`). Off unless the
    #: world opts in, because a changeover falls every 32 turns and a
    #: transcript pinned byte for byte would grow a line at each. Costs one
    #: overlay byte, which records that the lesson was given.
    bells: bool = False
    #: Whether the narrator says, the first time the player stands on a room
    #: with doors on it, that a home is knocked on and not entered
    #: (`libtime.RING_TEACHING`). The second bit of the overlay byte `bells`
    #: costs, so it needs `bells`, and a world with no door has no room to
    #: say it in.
    ring_lesson: bool = False
    #: What `NOTES` and `SUSPECTS` can say, grouped by `Note.who` (see
    #: `Note`). Image: derived at build time from a case's clue table, and
    #: shown by the flags its documents set, so not in `stamp` either.
    casebook: list[Note] = field(default_factory=list)
    #: The flag that makes the circle known - the Judicial file, picked up -
    #: before which `SUSPECTS` lists nobody. None in a world with no case.
    known_by: int | None = None
    #: What the people of a case say when asked about the night or a name,
    #: or shown a document (see `Answer`), most specific first.
    interview: list[Answer] = field(default_factory=list)
    #: The words an interview answers to besides `NIGHT`: `TOPIC + k` is
    #: word `k`. Image.
    interview_words: list[str] = field(default_factory=list)
    #: Places by what they are for, which `GO TO` and `ASK` take as a word.
    roles: list[Role] = field(default_factory=list)

    @property
    def heard_bytes(self) -> int:
        """`HEARD`: a byte a name, the questions each has been asked - only
        in a world with an interview, so every other world's overlay is the
        size it was."""
        return len(self.names) if self.interview else 0

    def interviewed(self) -> list[int]:
        """The names with an answer, in order: the people `ASK` and `SHOW`
        reach at their doors. A case's victim has one, about the night - they
        are dead, and the household is the one to ask - and nothing else, so
        whoever answers the victim's door answers as a household, from the card."""
        return sorted({a.who for a in self.interview})

    def interview_ask(self, word: str) -> int | None:
        """The question `word` (upper case, as `SPLIT` leaves it) asks of
        somebody with answers - `NIGHT` or a `TOPIC` - or None for any other."""
        if word == NIGHT_WORD:
            return NIGHT
        if word in self.interview_words:
            return TOPIC + self.interview_words.index(word)
        return None

    def role(self, word: str) -> Role | None:
        """The role `word` (upper case) names, if the world has one."""
        return next((r for r in self.roles if r.word == word), None)

    def role_asked(self, word: str) -> Role | None:
        """The role a verb's one word (`SPLIT` keeps twelve letters, so
        `QUARTERMASTE`) is for, if the world has one."""
        return next((r for r in self.roles if r.word[:MAX_WORD_LEN] == word), None)

    def notes(self, flags: tuple[int, ...]) -> list[str]:
        """What `NOTES` prints with `flags` set, a list entry a screen line:
        every motive, alibi and record the documents held say, each on its
        own line under the person it is about. Never anything not yet
        picked up, and never which lines disagree."""
        lines: list[str] = []
        last = None
        for note in self.casebook:
            if not flags[note.seen]:
                continue
            if note.who != last:
                lines.append(f"{self.names[note.who].title}:")
                last = note.who
            lines.append(note.line())
        return lines or [NOTES_EMPTY]

    def suspects(self, flags: tuple[int, ...]) -> list[str]:
        """What `SUSPECTS` prints once the circle is known: a line a suspect
        - everybody with a motive row - in one shape for all of them: the
        motive and the first alibi held. No count of what names them and no
        verdict: a record that names only the killer would be one, and the
        records are under `NOTES` for the player to compare."""
        if self.known_by is None or not flags[self.known_by]:
            return [SUSPECTS_UNKNOWN]
        lines = []
        for motive in (n for n in self.casebook if n.kind == MOTIVE):
            theirs = [n for n in self.casebook if n.who == motive.who and flags[n.seen]]
            alibi = next((n.text for n in theirs if n.kind == ALIBI), NONE_HELD)
            lines.append(self.suspect_line(
                self.names[motive.who].title,
                motive.short if flags[motive.seen] and motive.short else NONE_HELD,
                alibi))
        return lines

    @staticmethod
    def suspect_line(title: str, motive: str, alibi: str) -> str:
        """One suspect, as `SUSPECTS` prints them."""
        return f"{title}: motive {motive}; alibi {alibi}."

    def knows(self, name: Name, here: int, flags: tuple[int, ...]) -> bool:
        """Whether one word of `name` is enough: met, or read about."""
        if name.door is not None and self.doors[name.door].room == here:
            return True
        return not name.flags or any(flags[f] for f in name.flags)

    def address(self, typed: str, here: int) -> int | None:
        """The door a typed address names, as an index into `doors`, or None.

        `47 430 A` is the door marked `430A` on the room called `Level 47,
        ...`; with no level it is a door of the room the player is in. The
        first door found, rooms in the order `DOORTAB` lays them out. An
        address says nothing the documents do not print: a door on any ring
        is as findable as `GO TO 430A` already makes it.
        """
        for level, mark in address_forms(typed):
            for index, door in sorted(enumerate(self.doors), key=lambda x: x[1].room):
                if door.name.upper() != mark:
                    continue
                on = (door.room == here if level is None
                      else ring_level(self.rooms[door.room].name) == level)
                if on:
                    return index
        return None

    def resolve(self, typed: str, here: int, flags: tuple[int, ...],
                addresses: bool = True) -> tuple[int, list[Who]]:
        """Who a typed name means, standing in `here` with `flags` set: how
        many people it fits, and the first `MAX_TIE` of them.

        An address (`47 430 A`) is one door, found before any name is. The
        households on this room's doors come next, then `names`; a
        whole-name fit beats a one-word fit; one person found twice - on a
        door and in `names` - counts once. `WHO_FIND` on the device, and
        the order it lists a tie in.
        """
        if addresses:
            found = self.address(typed, here)
            if found is not None:
                door = self.doors[found]
                title = (door.subject or "") if door.room == here else ""
                return 1, [Who(title, found, True)]
        candidates: list[tuple[int, str, Who]] = []
        for index, door in enumerate(self.doors):
            if door.room == here and door.subject is not None:
                kind = match_name(door.subject, typed)
                if kind:
                    candidates.append((kind, door.subject,
                                       Who(door.subject, index)))
        for name in self.names:
            kind = match_name(name.title, typed)
            if kind == PART and not self.knows(name, here, flags):
                continue
            if kind:
                candidates.append((kind, name.title, Who(name.title, name.door)))
        return ranked(candidates)

    def where_said(self, who: Who) -> str:
        """What the device says of somebody whose door is not here."""
        if who.door is None:
            return f"Nobody can tell you where {who.title} lives."
        door = self.doors[who.door]
        if who.addr:
            return f"{door.name.upper()} is on {self.rooms[door.room].name}."
        return (f"{who.title} lives at {door.name.upper()}, "
                f"{self.rooms[door.room].name}.")

    @property
    def stamp(self) -> int:
        """Two bytes that say which world a save file belongs to.

        The overlay is a run of bytes with no names in it, so a save from a
        world with the same number of things and flags loads into another
        without complaint and puts the player somewhere that does not exist.
        This is the shape of the overlay and of the tables the rules index,
        hashed - deliberately *not* the prose, because editing a room
        description must not invalidate every saved game.
        """
        shape = (len(self.rooms), len(self.things), self.flags, len(self.rules),
                 len(self.topics), len(self.people), len(self.messages),
                 len(self.lines), self.overlay_bytes)
        stamp = 0
        for value in shape:
            stamp = (stamp * 31 + value) & 0xFFFF
        return stamp

    def check(self) -> None:
        """Refuse a world that cannot be walked, before anything is emitted.

        Every one of these is a mistake that produces a playable-looking game
        with a room nobody can leave or a thing nobody can find, which is the
        kind of bug an author discovers ten minutes in rather than at build
        time.
        """
        self._check_shape()
        self._check_rules()
        self._check_impossible()
        if self.ring_lesson and not (self.bells and self.doors):
            raise ValueError("the ring lesson is a bit of the bell's byte, "
                             "and is said at a door: it needs bells and doors")

    def _check_shape(self) -> None:
        if not self.rooms:
            raise ValueError("a world needs at least one room")
        if len(self.rooms) >= NOWHERE:
            raise ValueError(
                f"{len(self.rooms)} rooms, and a room id is one byte with "
                f"{NOWHERE:#x} reserved for 'no exit'")
        if not 0 <= self.start < len(self.rooms):
            raise ValueError(f"the game starts in room {self.start}, which "
                             f"is not one of {len(self.rooms)}")
        if not (1 <= len(self.save_name) <= 4 and self.save_name.isalnum()
                and self.save_name.isascii() and self.save_name.isupper()):
            raise ValueError(f"save_name {self.save_name!r} is not one to four "
                             f"upper-case letters or digits, so a slot digit "
                             f"and .SAV would not make an 8.3 filename")

        for index, room in enumerate(self.rooms):
            for direction, target in room.exits.items():
                if direction not in DIRECTIONS:
                    raise ValueError(
                        f"{room.name!r} leads {direction!r}, which is not one "
                        f"of {', '.join(DIRECTIONS)}")
                if not 0 <= target < len(self.rooms):
                    raise ValueError(
                        f"{room.name!r} leads {direction} to room {target}, "
                        f"which does not exist")
                if target == index:
                    raise ValueError(f"{room.name!r} leads {direction} to "
                                     f"itself")

        for thing in self.things:
            if thing.at != CARRIED and not 0 <= thing.at < len(self.rooms):
                raise ValueError(f"{thing.name!r} starts in room {thing.at}, "
                                 f"which does not exist")

        self._check_names()

    def _check_names(self) -> None:
        """A thing's name against what the parser can actually match.

        `SPLIT` takes two words and no more and stops copying either at
        `MAX_WORD_LEN`, so a thing whose name is two words or thirteen
        characters is one the player cannot name. Nothing said so until this
        existed, and the failure is a quiet one twice over: the build succeeds,
        and `DESCRIBE` then lists the thing in the room every turn - so the
        player is told they can see something, types its name, and is told the
        game does not know the word.

            > take identification
            I do not know the word 'IDENTIFICATI'.

        The truncation in that reply is `SP_ONE` stopping at twelve, which is
        the only evidence on the screen that the world was built wrong rather
        than the player spelling it wrong.
        """
        names = [t.name.upper() for t in self.things]
        if len(set(names)) != len(names):
            raise ValueError("two things share a name, and the parser resolves "
                             "a noun to exactly one")

        for thing in self.things:
            if len(thing.name.split()) != 1:
                raise ValueError(
                    f"{thing.name!r} is not one word, and a command is a verb "
                    f"and at most one noun")
            if len(thing.name) > MAX_WORD_LEN:
                raise ValueError(
                    f"{thing.name!r} is {len(thing.name)} characters and the "
                    f"parser holds {MAX_WORD_LEN}, so it would be matched "
                    f"against {thing.name.upper()[:MAX_WORD_LEN]!r} and never "
                    f"found")
            if thing.subject is not None and not thing.subject.strip():
                raise ValueError(
                    f"{thing.name!r} has an empty subject, which the terminal "
                    f"cannot tell from having none - leave it None")
            if thing.subject is not None and len(thing.subject) > MAX_INPUT_LEN:
                raise ValueError(
                    f"{thing.name!r} names a subject of {len(thing.subject)} "
                    f"characters and the console reads {MAX_INPUT_LEN}, so it "
                    f"would reach the archive cut off mid-word")
            # Deliberately *not* refused when `terminal is None`. One `World`
            # is built twice - once standalone, once carried by the oracle -
            # and only the second has a card, so a subject unreadable in the
            # first is not a mistake. The standalone binary says there is no
            # terminal here, which is true of every room in it.

        self._check_people(set(names))
        self._check_topics()
        self._check_lines()
        self._check_doors(set(names) | {p.name.upper() for p in self.people})
        self._check_name_list()
        self._check_casebook()
        self._check_interview()
        self._check_case()
        self._check_rules()

        for op, arg in self.goal:
            if op not in CONDITION_NAMES:
                raise ValueError(f"the goal has no condition {op}")
            self._check_arg(-1, CONDITION_NAMES[op], op, arg)

    def _check_name_list(self) -> None:
        """Bounded, one row a person, a door that exists, flags in range."""
        if len(self.names) > MAX_NAMES:
            raise ValueError(f"{len(self.names)} names, and a world holds at "
                             f"most {MAX_NAMES}: each is normalised on every "
                             f"name typed")
        seen: set[str] = set()
        for name in self.names:
            if not name_words(name.title) or len(name.title) > MAX_INPUT_LEN:
                raise ValueError(f"name {name.title!r} has no letters or is "
                                 f"longer than {MAX_INPUT_LEN}")
            if name.title.upper() in seen:
                raise ValueError(f"{name.title!r} is named twice")
            seen.add(name.title.upper())
            if name.door is not None and not 0 <= name.door < len(self.doors):
                raise ValueError(f"{name.title!r} lives behind door "
                                 f"{name.door}, which does not exist")
            if len(name.flags) > 255:
                raise ValueError(f"{name.title!r} is read about in "
                                 f"{len(name.flags)} flags, and that is a byte")
            for flag in name.flags:
                if not 0 <= flag < self.flags:
                    raise ValueError(f"{name.title!r} is known by flag {flag}, "
                                     f"and the world reserves {self.flags}")
            if name.shift is not None and not 0 <= name.shift < len(SHIFT_STARTS):
                raise ValueError(f"{name.title!r} works shift {name.shift}, and "
                                 f"the silo works {len(SHIFT_STARTS)}")
            if name.work is not None and not 0 <= name.work < len(self.rooms):
                raise ValueError(f"{name.title!r} works in room {name.work}, "
                                 f"which does not exist")

    def _check_casebook(self) -> None:
        """Grouped by person, every row shown by a real flag, one motive a
        suspect with its few words, and every line short enough to compose:
        the device prints a heading each time `who` changes, so a person
        split across the table would be headed twice, and it reads the
        flag a row names, so `NONE` would be a byte past the flags."""
        if self.known_by is not None and not 0 <= self.known_by < self.flags:
            raise ValueError(f"the circle is known by flag {self.known_by}, "
                             f"and the world reserves {self.flags}")
        for before, note in zip([None, *self.casebook], self.casebook, strict=False):
            if not 0 <= note.who < len(self.names):
                raise ValueError(f"a note is about name {note.who}, and the "
                                 f"world names {len(self.names)}")
            if before is not None and note.who < before.who:
                raise ValueError(f"the casebook is not grouped by person: "
                                 f"{note.text!r} comes after name {before.who}")
            if note.seen == NONE or not 0 <= note.seen < self.flags:
                raise ValueError(f"{note.text!r} is shown by flag {note.seen}, "
                                 f"and the world reserves {self.flags}")
            if note.kind not in (MOTIVE, ALIBI, RECORD):
                raise ValueError(f"{note.text!r} is of no kind {note.kind}")
            if (note.kind == MOTIVE) != (note.short is not None) or note.short == "":
                raise ValueError(f"{note.text!r}: a motive, and only a motive, "
                                 f"has a few words for SUSPECTS")
            if not note.text or len(note.line()) > NOTE_LEN:
                raise ValueError(f"{note.text!r} is empty or its line is "
                                 f"longer than {NOTE_LEN}")
        for motive in (n for n in self.casebook if n.kind == MOTIVE):
            theirs = [n for n in self.casebook if n.who == motive.who]
            if sum(n.kind == MOTIVE for n in theirs) > 1:
                raise ValueError(f"{self.names[motive.who].title!r} has two motives")
            alibis = [n.text for n in theirs if n.kind == ALIBI] + [NONE_HELD]
            longest = self.suspect_line(
                self.names[motive.who].title, max(motive.short or "", NONE_HELD, key=len),
                max(alibis, key=len))
            if len(longest) > NOTE_LEN:
                raise ValueError(f"{longest!r} is longer than {NOTE_LEN}")

    def _check_interview(self) -> None:
        """Somebody with a door to be asked at, a question that exists,
        flags in range, a line short enough to compose with "You asked me
        that already" in front of it, and no answer an earlier ungated one
        for the same question shadows - the mistake `_check_lines` refuses
        in dialogue, for the same reason."""
        seen: set[tuple[int, int, int, int]] = set()
        for number, a in enumerate(self.interview):
            where = f"answer {number}"
            if not 0 <= a.who < len(self.names) or self.names[a.who].door is None:
                raise ValueError(f"{where} is said by name {a.who}, who has no "
                                 f"door to be asked at")
            if not NIGHT <= a.ask < TOPIC + len(self.interview_words):
                raise ValueError(f"{where} answers no question {a.ask}")
            if ABOUT <= a.ask < SHOWN and a.ask - ABOUT >= len(self.names):
                raise ValueError(f"{where} is about name {a.ask - ABOUT}, and "
                                 f"the world names {len(self.names)}")
            if (a.ask == SHOWN) != (0 <= a.thing < len(self.things)):
                raise ValueError(f"{where}: a document shown, and only that, "
                                 f"names a thing")
            for name, flag in (("gate", a.gate), ("sets", a.sets)):
                if flag != NONE and not 0 <= flag < self.flags:
                    raise ValueError(f"{where} {name}s flag {flag}, and the "
                                     f"world reserves {self.flags}")
            # A question can be asked twice, and is answered with "You asked
            # me that already" in front; a document shown never is.
            room = NOTE_LEN - (len(ASKED_ALREADY) if a.ask < SHOWN else 0)
            if not a.text or len(a.text) > room:
                raise ValueError(f"{where} is empty or longer than {room}")
            if {(a.who, a.ask, a.thing, NONE), (a.who, a.ask, a.thing, a.gate)} & seen:
                raise ValueError(f"{where} comes after an answer to the same "
                                 f"question behind the same gate or none, which "
                                 f"always wins")
            seen.add((a.who, a.ask, a.thing, a.gate))
        if self.interview and any(w.upper() == NIGHT_WORD
                                  for t in self.topics for w in t.words):
            raise ValueError(f"a topic is called {NIGHT_WORD!r}, which the "
                             f"people of the case answer first")
        words = [NIGHT_WORD, *self.interview_words]
        things = {t.name.upper() for t in self.things}
        for word in self.interview_words:
            if (word != word.upper() or not 0 < len(word) <= MAX_WORD_LEN
                    or " " in word or word in NOISE_WORDS or word in things):
                raise ValueError(f"{word!r} cannot be a word an interview answers "
                                 f"to: one upper-case word of at most {MAX_WORD_LEN}, "
                                 f"not noise and not a thing")
        # `ASK X ABOUT <word>` reads a topic before a door or a person, so a
        # word that is also somebody's name or a door's mark would silently
        # take their place.
        spoken = {w[:MAX_WORD_LEN].upper() for n in self.names for w in name_words(n.title)}
        marks = {d.name.upper() for d in self.doors}
        for word in self.interview_words:
            if word in spoken or word in marks:
                raise ValueError(f"{word!r} is a topic and also a name or a door, "
                                 f"which asking about it would shadow")
        if len(set(words)) != len(words) or TOPIC + len(self.interview_words) > NONE:
            raise ValueError(f"the words an interview answers to are not one each: {words}")
        self._check_roles()

    def _check_roles(self) -> None:
        """A role is one word, a room that exists and, if a flag moves it, a flag
        and a room; and no two are one word."""
        seen: set[str] = set()
        for role in self.roles:
            # `GO TO` reads the whole phrase, so a role may be longer than a
            # word the parser keeps; `ASK` fits the twelve letters it has.
            if (role.word != role.word.upper() or " " in role.word
                    or not 0 < len(role.word) <= MAX_INPUT_LEN or role.word in NOISE_WORDS):
                raise ValueError(f"role {role.word!r} is not one upper-case word of "
                                 f"at most {MAX_INPUT_LEN}")
            if role.word[:MAX_WORD_LEN] in {w[:MAX_WORD_LEN] for w in seen}:
                raise ValueError(f"two roles are one word to ASK: {role.word!r}")
            if role.word in seen:
                raise ValueError(f"two roles are called {role.word!r}")
            seen.add(role.word)
            rooms = [role.room] + ([role.flag_room] if role.flag != NONE else [])
            if any(not 0 <= r < len(self.rooms) for r in rooms):
                raise ValueError(f"role {role.word!r} is in a room that does not exist")
            if role.flag != NONE and not 0 <= role.flag < self.flags:
                raise ValueError(f"role {role.word!r} moves on flag {role.flag}, and "
                                 f"the world reserves {self.flags}")

    def _check_people(self, thing_names: set[str]) -> None:
        """Rooms that exist, names that are one person's and nobody else's."""
        if len(self.people) >= NOWHERE:
            raise ValueError(f"{len(self.people)} people, and a person id is "
                             f"one byte with {NONE:#x} reserved for 'none'")
        seen: set[str] = set()
        for person in self.people:
            if not 0 <= person.at < len(self.rooms):
                raise ValueError(f"{person.name!r} stands in room {person.at},"
                                 f" which does not exist")
            name = person.name.upper()
            if name in seen:
                raise ValueError(f"two people are called {person.name!r}, and "
                                 f"ASK resolves a name to exactly one")
            # A word that is both is not ambiguous to the machine - TAKE reads
            # the noun table and ASK reads this one - but it is ambiguous to
            # the player, who has no way to know which table they are in.
            if name in thing_names:
                raise ValueError(f"{person.name!r} is both a person and a "
                                 f"thing, and a player cannot tell which")
            if len(person.name.split()) != 1 or len(person.name) > MAX_WORD_LEN:
                raise ValueError(
                    f"{person.name!r} is not one word of at most "
                    f"{MAX_WORD_LEN} characters, so `ASK` can never resolve "
                    f"it - the same limit a thing's name has")
            seen.add(name)
            if not person.default:
                raise ValueError(f"{person.name!r} has no default line, so a "
                                 f"topic nobody wrote gets silence")

    def _check_topics(self) -> None:
        """One word, one topic. The word table resolves it to exactly one."""
        if len(self.topics) >= NOWHERE:
            raise ValueError(f"{len(self.topics)} topics, and a topic id is "
                             f"one byte with {NONE:#x} reserved")
        words: dict[str, str] = {}
        for topic in self.topics:
            if not topic.words:
                raise ValueError(f"topic {topic.name!r} has no words, so "
                                 f"nothing a player types can reach it")
            if not 0 <= topic.heat <= 255:
                raise ValueError(f"topic {topic.name!r} costs {topic.heat} "
                                 f"attention, and that is one byte")
            for what, text in (("censor", topic.censor), ("alter", topic.alter)):
                if text is not None and not text.strip():
                    raise ValueError(f"topic {topic.name!r} has an empty "
                                     f"{what} text, which the archive would "
                                     f"print as a blank line - leave it None")
            if not self.seal.strip():
                raise ValueError("the world's seal text is empty")
            for word in topic.words:
                upper = word.upper()
                if len(word.split()) != 1 or len(word) > MAX_WORD_LEN:
                    raise ValueError(
                        f"topic {topic.name!r} can be reached by {word!r}, "
                        f"which is not one word of at most {MAX_WORD_LEN} "
                        f"characters and so can never be typed")
                if upper in words:
                    raise ValueError(
                        f"{word!r} names both {words[upper]!r} and "
                        f"{topic.name!r}, and a word resolves to one topic")
                words[upper] = topic.name

    def _check_lines(self) -> None:
        """Every index, and every line that can never be the one spoken."""
        seen: set[tuple[int, int, int]] = set()
        for number, line in enumerate(self.lines):
            if not 0 <= line.person < len(self.people):
                raise ValueError(f"line {number} is spoken by person "
                                 f"{line.person}, who does not exist")
            if not 0 <= line.topic < len(self.topics):
                raise ValueError(f"line {number} is about topic {line.topic}, "
                                 f"which does not exist")
            for name, flag in (("gate", line.gate), ("sets", line.sets)):
                if flag != NONE and not 0 <= flag < self.flags:
                    raise ValueError(f"line {number} {name}s flag {flag}, and "
                                     f"the world reserves {self.flags}")
            key = (line.person, line.topic, line.gate)
            if key in seen:
                # The scan takes the first match, so the second is dead text.
                raise ValueError(
                    f"line {number} repeats person {line.person} on topic "
                    f"{line.topic} behind the same gate, and the scan takes "
                    f"the first - the second can never be spoken")
            seen.add(key)
            if line.gate == NONE:
                continue
            # An ungated line before a gated one shadows it for the same
            # reason, and is the mistake that actually gets made.
            if (line.person, line.topic, NONE) in seen:
                raise ValueError(
                    f"line {number} is gated behind flag {line.gate} but an "
                    f"ungated line for person {line.person} on topic "
                    f"{line.topic} comes first and always wins")

    def _check_doors(self, taken: set[str]) -> None:
        """A room that exists, a word the parser can hold, one door a word.

        Unique within a room and not across the world, on purpose: the word
        table `KNOCK` scans is the room's own, so `600A` on every floor is
        the design rather than a collision. A door word that is also a thing
        or a person is refused, because `EXAMINE` tries the nouns first and
        the door would be unreachable by the verb that should reach it.
        """
        per_room: dict[int, set[str]] = {}
        for door in self.doors:
            if not 0 <= door.room < len(self.rooms):
                raise ValueError(f"door {door.name!r} is on room {door.room}, "
                                 f"which does not exist")
            word = door.name.upper()
            if len(door.name.split()) != 1 or len(door.name) > MAX_WORD_LEN:
                raise ValueError(
                    f"door {door.name!r} is not one word of at most "
                    f"{MAX_WORD_LEN} characters, so nobody can knock on it")
            if word in taken:
                raise ValueError(f"door {door.name!r} is also a thing or a "
                                 f"person, and EXAMINE would find that first")
            here = per_room.setdefault(door.room, set())
            if word in here:
                raise ValueError(f"two doors on {self.rooms[door.room].name!r} "
                                 f"are marked {door.name!r}")
            here.add(word)
            if not door.text.strip():
                raise ValueError(f"door {door.name!r} says nothing when "
                                 f"knocked on")
            if door.subject is not None and not (
                    door.subject.strip() and len(door.subject) <= MAX_INPUT_LEN):
                raise ValueError(f"door {door.name!r} has a subject that is "
                                 f"empty or longer than {MAX_INPUT_LEN}, "
                                 f"which the card could not be asked for")
        for room, words in per_room.items():
            if len(words) > 255:
                raise ValueError(f"{len(words)} doors on "
                                 f"{self.rooms[room].name!r}, and a door's id "
                                 f"within its room is one byte")

    def _check_case(self) -> None:
        """A culprit who can be accused, and two flags to record the verdict."""
        if self.culprit is None:
            if self.won is not None or self.lost is not None:
                raise ValueError("won and lost flags without a culprit: nothing "
                                 "can set them")
            return
        accusable = ({p.name.upper() for p in self.people}
                     | {d.subject.upper() for d in self.doors
                        if d.subject is not None})
        if self.culprit.upper() not in accusable:
            raise ValueError(f"the culprit {self.culprit!r} is neither a person "
                             f"here nor a household behind a door, so nobody "
                             f"could ever accuse them")
        if self.won is None or self.lost is None:
            raise ValueError("a culprit needs a won flag and a lost flag")
        for name, flag in (("won", self.won), ("lost", self.lost)):
            if not 0 <= flag < self.flags:
                raise ValueError(f"the {name} flag is {flag}, and the world "
                                 f"reserves {self.flags}")
        if self.won == self.lost:
            raise ValueError("won and lost are the same flag")
        if not self.win_text.strip() or not self.lose_text.strip():
            raise ValueError("an accusation has to be answered in words")

    def _check_rules(self) -> None:
        """Every argument, against what it indexes.

        A rule with a bad argument is the worst kind of bug this can have: it
        fires on the wrong thing, or never, and the game merely feels wrong.
        """
        for number, rule in enumerate(self.rules):
            if not rule.when:
                raise ValueError(f"rule {number} has no conditions, so it "
                                 f"fires on the first turn and every turn")
            for op, arg in rule.when:
                if op not in CONDITION_NAMES:
                    raise ValueError(f"rule {number}: no condition {op}")
                self._check_arg(number, CONDITION_NAMES[op], op, arg)
            for op, arg, arg2 in rule.then:
                if op not in ACTION_NAMES:
                    raise ValueError(f"rule {number}: no action {op}")
                self._check_arg(number, ACTION_NAMES[op], op, arg, arg2)

    def _check_impossible(self) -> None:
        """Rules that can never fire, exactly first and then approximately.

        The two passes are different kinds of claim and are kept apart for
        that reason. A contradiction is arithmetic - `AT 3` and `AT 5` are one
        byte compared against two values and the comparison cannot pass twice
        - and is worth naming precisely. `dead_rules` is a search over an
        over-approximation, so it says less and says it about more.
        """
        portable = sum(1 for t in self.things if t.portable)
        for number, rule in enumerate(self.rules):
            rooms = {arg for op, arg in rule.when if op == C_AT}
            if len(rooms) > 1:
                raise ValueError(
                    f"rule {number} needs the player in rooms "
                    f"{sorted(rooms)} at once")
            set_flags = {arg for op, arg in rule.when if op == C_FLAG}
            clear_flags = {arg for op, arg in rule.when if op == C_NFLAG}
            if both := set_flags & clear_flags:
                raise ValueError(f"rule {number} needs flag {min(both)} both "
                                 f"set and clear")
            carried = {arg for op, arg in rule.when if op == C_HAVE}
            here = {arg for op, arg in rule.when if op == C_HERE}
            if both := carried & here:
                thing = self.things[min(both)]
                raise ValueError(
                    f"rule {number} needs {thing.name!r} carried and in the "
                    f"room, and a thing is in one place")
            for op, arg in rule.when:
                if op == C_CARRYING and arg > portable:
                    raise ValueError(
                        f"rule {number}: CARRYING {arg}, and only {portable} "
                        f"of {len(self.things)} things can be picked up")

        for number, why in self.dead_rules():
            raise ValueError(f"rule {number} can never fire: {why}")

    def _check_arg(self, number: int, name: str, op: int, arg: int,
                   arg2: int = 0) -> None:
        rooms, things = len(self.rooms), len(self.things)
        where = "the goal" if number < 0 else f"rule {number}"
        if (name in ("AT", "GOTO") and not 0 <= arg < rooms):
            raise ValueError(f"{where}: {name} {arg}, and there are "
                             f"{rooms} rooms")
        if name in ("HAVE", "HERE", "MOVE") and not 0 <= arg < things:
            raise ValueError(f"{where}: {name} {arg}, and there are "
                             f"{things} things")
        if name == "MOVE" and not (0 <= arg2 < rooms or arg2 == CARRIED):
            raise ValueError(f"{where}: MOVE to {arg2}, which is neither "
                             f"a room nor CARRIED")
        if name in ("FLAG", "NFLAG", "SET", "CLEAR") and not 0 <= arg < self.flags:
            raise ValueError(f"{where}: {name} {arg}, and the world "
                             f"reserves {self.flags} flags")
        if name == "PRINT" and not 0 <= arg < len(self.messages):
            raise ValueError(f"{where}: PRINT {arg}, and there are "
                             f"{len(self.messages)} messages")
        if name == "CARRYING" and not 0 <= arg <= things:
            raise ValueError(f"{where}: CARRYING {arg}, and there are "
                             f"only {things} things to carry")
        if (name in ("ASKED", "SEALED", "ALTERED", "SEAL", "UNSEAL", "ALTER",
                     "TRUTH") and not 0 <= arg < len(self.topics)):
            raise ValueError(f"{where}: {name} {arg}, and there are "
                             f"{len(self.topics)} topics")
        if name == "ALTER" and self.topics[arg].alter is None:
            raise ValueError(f"{where}: ALTER {arg}, and topic "
                             f"{self.topics[arg].name!r} has no altered "
                             f"text to serve")
        if name in ("WITH", "SEND") and not 0 <= arg < len(self.people):
            raise ValueError(f"{where}: {name} {arg}, and there are "
                             f"{len(self.people)} people")
        if name == "SEND" and not 0 <= arg2 < rooms:
            raise ValueError(f"{where}: SEND to room {arg2}, which does "
                             f"not exist")
        if name in ("HEAT", "COOL") and not 0 <= arg <= 255:
            raise ValueError(f"{where}: {name} {arg}, and attention is "
                             f"one byte")
        if name == "HEAT" and op == C_HEAT and arg == 0:
            # Heat is never negative, so `HEAT 0` holds on the first turn and
            # every turn - the same mistake as a rule with no conditions.
            raise ValueError(f"{where}: HEAT 0 always holds, so the rule "
                             f"fires before the player has done anything")
        if name == "TURN" and not 1 <= arg <= 65535:
            # Zero for the same reason as HEAT 0, and 65,535 because the
            # clock saturates there: a deadline the clock can never reach is
            # a rule that can never fire, and `dead_rules` would not see it.
            raise ValueError(f"{where}: TURN {arg}, and the clock counts "
                             f"from 1 to 65535")
        if name == "SHIFT" and not 0 <= arg < len(SHIFT_STARTS):
            raise ValueError(f"{where}: SHIFT {arg}, and the silo works "
                             f"{len(SHIFT_STARTS)} shifts, from 0")
        if name == "LOGGED" and not 1 <= arg <= 255:
            raise ValueError(f"{where}: LOGGED {arg}, and the log is counted "
                             f"from 1 to 255")

    @property
    def overlay_bytes(self) -> int:
        """RAM the world needs to be *mutable*, which is the whole save file.

        One byte a thing for where it is, one a flag, one a one-shot rule that
        has already fired, one for the room the player is in, and one for the
        clock - which is in the overlay because a restore that reset it would
        hand the player every deadline back.

        A byte a flag rather than a bit. Bits would be eight times smaller and
        need a shift and a mask at four call sites; a world binary has half a
        megabyte of SRAM spare, so the trade is not close - and a restore that
        replayed every event the player had already seen would be the bug that
        packing them saved sixty bytes to earn.
        """
        return (1 + max(1, len(self.things)) + self.flags
                + max(1, len(self.rules))
                + max(1, len(self.topics))     # ASKED, one byte a topic
                + 1                            # HEAT
                + 3                            # CLOCK, 16 bits in a 24-bit cell
                + 2 * max(1, len(self.topics))  # SEALED, ALTERED
                + 1                            # ACCUSED
                + int(self.bells)              # LESSON
                + max(1, len(self.people))     # PWHERE
                + self.heard_bytes)            # HEARD

    @property
    def asked_bytes(self) -> int:
        """`ASKED`, which is the one part of the overlay that only grows.

        Named separately because it is the piece a save file must not lose and
        a rule must not touch. `A_CLEAR` can put a flag back; nothing clears a
        topic. A mystery is fair only if what the player has been told stays
        told, and monotone state is how that is enforced rather than promised.
        """
        return max(1, len(self.topics))

    def reachable(self, start: int | None = None) -> set[int]:
        """Rooms reachable from the start, for the check nobody runs by hand."""
        first = self.start if start is None else start
        seen, queue = {first}, [first]
        while queue:
            room = self.rooms[queue.pop()]
            for target in room.exits.values():
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
        return seen

    # --- what a player can get to, which is not the same as what exists ------

    def reach(self) -> Reach:
        """Everything a player could ever bring about, over-approximated.

        The one property that matters is the direction of the error: this set
        is a **superset** of what is really attainable, so a rule outside it is
        certainly dead and a rule inside it is only probably live. That is the
        useful direction. An analysis that under-approximated would report
        locked doors that are not locked, which an author would learn to
        ignore, and an analysis that claimed to be exact would be lying - the
        turn loop's state space is every arrangement of every thing.

        Three deliberate over-approximations, each of which drops a way the
        world can go *backwards*:

        - `A_CLEAR` is ignored, so a flag once settable stays settable.
        - `C_NFLAG` always holds, because every flag is clear on turn one and
          a rule may fire then. This is why an `NFLAG` condition can never be
          what makes a rule dead.
        - a thing is treated as being everywhere it could ever be at once,
          rather than in one place at a time.
        - a flag a line of dialogue sets counts as settable, without asking
          whether that person can be found or that gate opened.

        The fixpoint is monotone under all four, so it terminates.

        That fourth one was not optional. `A_SET` inside a rule is not the
        only way a flag goes up any more - `Line.sets` is how a conversation
        teaches the world something - and without it this analysis condemned
        every rule in `worlds_mystery` that reads what somebody said. An
        over-approximation that has not been told about a mechanism does not
        degrade gracefully; it reports the mechanism as dead.
        """
        rooms = self.reachable()
        # Where each thing might be. `CARRIED` is a place like any other here,
        # which is what lets `A_MOVE thing CARRIED` feed `C_HAVE`.
        at: list[set[int]] = [{thing.at} for thing in self.things]
        flags: set[int] = {line.sets for line in self.lines
                           if line.sets != NONE}
        # The accusation sets one of two flags, and a player can make it on
        # turn one - so both are settable, in the safe direction this
        # analysis errs in.
        if self.culprit is not None:
            assert self.won is not None and self.lost is not None
            flags |= {self.won, self.lost}
        fired: set[int] = set()

        while True:
            held = {t for t, places in enumerate(at)
                    if CARRIED in places
                    or (self.things[t].portable and places & rooms)}
            present = {t for t, places in enumerate(at) if places & rooms}
            before = (len(rooms), sum(len(p) for p in at), len(flags),
                      len(fired))

            for number, rule in enumerate(self.rules):
                if number in fired:
                    continue
                if not all(self._holds(op, arg, rooms, held, present, flags)
                           for op, arg in rule.when):
                    continue
                fired.add(number)
                for op, arg, arg2 in rule.then:
                    if op == A_SET:
                        flags.add(arg)
                    elif op == A_GOTO:
                        rooms |= self.reachable(arg)
                    elif op == A_MOVE:
                        at[arg].add(arg2)

            after = (len(rooms), sum(len(p) for p in at), len(flags),
                     len(fired))
            if after == before:
                return Reach(frozenset(rooms), frozenset(held),
                             frozenset(present), frozenset(flags),
                             frozenset(fired))

    def _holds(self, op: int, arg: int, rooms: set[int], held: set[int],
               present: set[int], flags: set[int]) -> bool:
        if op == C_AT:
            return arg in rooms
        if op == C_HAVE:
            return arg in held
        if op == C_HERE:
            return arg in present
        if op == C_FLAG:
            return arg in flags
        if op == C_CARRYING:
            return len(held) >= arg
        # `C_NFLAG`, and `C_ASKED`, `C_HEAT`, `C_WITH`, `C_TURN`, `C_SHIFT`
        # and `C_LOGGED` with it. The fall-through is not laziness about the
        # new ones: this analysis is a ceiling and every one of them is
        # something a player can bring about by typing - any topic can be
        # raised, attention only climbs when it is, a person stands in a room,
        # the clock reaches any deadline given enough `LOOK`s, every shift
        # comes round within a day of them, and the log grows with every
        # question. Answering `True` keeps the error pointing upward, which
        # is the property `reach` rests on.
        #
        # `explore` is where these are decided exactly, at the cost of an
        # actual state search. The two are not rivals: this one is total and
        # cheap and can only be wrong in the safe direction, and that one is
        # exact and can produce a walkthrough. See `explore`.
        return True

    def dead_rules(self) -> list[tuple[int, str]]:
        """Rules no play of this world can ever fire, and the reason.

        This is the locked-key bug in the only form it can be seen in: a key
        behind the door it opens is not a wrong table entry, it is a rule whose
        conditions never all hold, and nothing about the emitted binary says
        so. The game runs, and the ending is simply never reached.
        """
        got = self.reach()
        dead = []
        for number, rule in enumerate(self.rules):
            if number in got.rules:
                continue
            why = next((self._why_not(op, arg, got) for op, arg in rule.when
                        if not self._holds(op, arg, set(got.rooms),
                                           set(got.held), set(got.present),
                                           set(got.flags))),
                       "its conditions cannot hold together")
            dead.append((number, why))
        return dead

    def _why_not(self, op: int, arg: int, got: Reach) -> str:
        if op == C_AT:
            return f"room {arg} ({self.rooms[arg].name!r}) cannot be reached"
        if op == C_HAVE:
            thing = self.things[arg]
            if not thing.portable:
                return f"thing {arg} ({thing.name!r}) is not portable"
            return f"thing {arg} ({thing.name!r}) cannot be picked up"
        if op == C_HERE:
            return (f"thing {arg} ({self.things[arg].name!r}) is never in a "
                    f"room that can be reached")
        if op == C_FLAG:
            return f"flag {arg} is never set"
        return (f"{arg} things cannot be carried at once; only "
                f"{len(got.held)} can ever be picked up")
    # --- fair play, as a build-time question ----------------------------------

    def explore(self, max_states: int = 200_000,
                horizon: int | None = None, cycle: bool = False) -> Search:
        """Every state a player can reach, and the shortest way to each.

        `reachable` walks the map. This walks the *game*: a state is where the
        player is, what everything is holding, which flags are set, which
        rules have fired, what has been asked and how much attention that has
        cost. Every command is an edge.

        A fair-play mystery makes a promise the author cannot keep by reading
        their own source - that the ending can be reached, and that every clue
        it rests on can be found first. This is the machine that checks it.
        Both `solve` and `unseen` are readings of what it returns.

        ## And `reach`, which is the other half

        `reach` answers a neighbouring question and the two are not rivals.
        It is a monotone fixpoint - total, cheap, and wrong only ever in the
        safe direction, so a rule it calls dead is certainly dead. This is
        exact, and pays an exponential search for it.

        The division that follows is worth stating plainly. `dead_rules` is
        the check to run on every build, because it always terminates and
        never cries wolf. This is the one to run when a world has a *goal*,
        because an over-approximation cannot prove a game winnable and cannot
        produce the sequence of commands that wins it - and a walkthrough is
        the only artefact here that can be replayed through the emulator and
        checked against the binary, which is what `test_the_mystery_can_be_won`
        does.

        **It models the device rather than an idealisation of it.** Rules are
        one pass a turn, not a fixpoint, because `RULES_RUN` walks the table
        once and a rule made true by a later rule does not fire until the next
        turn. `LOOK` is therefore a move: it is the turn that costs nothing and
        lets a cascade finish, and a walkthrough that needs one will contain
        one.

        Attention is clamped at the largest threshold any condition tests,
        which is exact rather than approximate - nothing in the world can tell
        one value above that from another - and is what keeps the space finite.
        The clock is clamped the same way and for the same reason, so a world
        with no deadline in it has a clock that never leaves zero and a state
        count that does not move. A world with a deadline at turn N multiplies
        its space by about N, which is the price of asking whether the goal
        can be reached *in time* rather than at all.

        ## Shifts, which a clamp cannot hold

        `C_SHIFT` reads a cycle, and a cycle has no point above which the
        world is blind. Two ways to model it were measured on
        `worlds_mystery` with Walk keeping First Shift in IT
        (`tools/shiftcost.py`), against 92,064 states in 2.3s without:

            the cycle as state     past 2,500,000 states at 116s, refused;
                                   about 92,064 x 96 if it finished
            horizon 8 turns           11,066 states in 0.3s
            horizon 24 turns       1,018,960 states in 70s
            horizon 32 turns       1,755,472 states in 114s

        So the default is the second: `reach` stays the ceiling it already
        is - every shift comes round, so `C_SHIFT` never makes a rule dead -
        and the exact search is bounded at `horizon` turns, one shift if a
        shift-reading world names none. Inside the horizon it is exact; the
        `Search` it returns records the cut in `cut_at`, so its `solve`'s
        `None` and everything `unseen` lists mean "not within `horizon`
        turns" and nothing stronger - `Search.unreached` is the phrase, and
        `buildif.fair_play` reports it. `libplan` is the instrument past that: it steps,
        and stepping a cycle costs nothing. `cycle=True` asks for the first
        anyway - the clock counting round the day past the last deadline,
        exact and complete, for a world small enough to pay 96 times over.
        """
        if horizon is None and not cycle and self.reads_shift():
            horizon = SHIFT_HOURS * TURNS_PER_HOUR
        cap = self._heat_cap()
        clock_cap = self._clock(horizon)
        log_cap = self._logged_cap()
        start = _State(
            here=self.start, at_terminal=False,
            where=tuple(t.at for t in self.things),
            flags=(0,) * self.flags,
            fired=(0,) * len(self.rules),
            asked=(0,) * len(self.topics),
            heat=0,
            pwhere=tuple(p.at for p in self.people),
            # -1 so that the opening pass reads zero, since `_settle` ticks
            # before it reads. No state the search keeps ever holds it.
            turn=-1,
            sealed=tuple(int(t.starts_sealed) for t in self.topics),
            altered=(0,) * len(self.topics),
            heard=(0,) * self.heard_bytes)

        # The start is a turn: the program describes the room and then runs
        # the rules before it reads the first line.
        seen_msgs: set[int] = set()
        spoken: set[int] = set()
        start = self._settle(start, cap, seen_msgs, clock_cap)

        # A command's result before the rules run is where most of the
        # repetition is: the same room, holding and flags are reached by
        # many orders of the same commands, and each arrival used to pay a
        # full rule pass before the duplicate check could see it. Settling
        # is a pure function of that state, so it is done once per distinct
        # one. On `worlds_mystery` that is 125,377 passes in place of
        # 668,705, and the pass was 60% of the search.
        settled: dict[_State, _State] = {}

        parents: dict[_State, tuple[_State, str] | None] = {start: None}
        order: list[_State] = [start]
        queue = [start]
        cut_at: int | None = None
        while queue:
            state = queue.pop(0)
            if horizon is not None and state.turn >= horizon:
                cut_at = horizon         # the edge of the bounded search
                continue
            for command, successor in self._moves(state, cap, seen_msgs,
                                                  spoken, clock_cap, log_cap,
                                                  settled):
                if successor in parents:
                    continue
                if len(parents) >= max_states:
                    raise RuntimeError(
                        f"more than {max_states:,} states, so this is not "
                        f"the instrument for this world - raise max_states "
                        f"if you mean it, and know it grows with 2^flags")
                parents[successor] = (state, command)
                order.append(successor)
                queue.append(successor)

        return Search(world=self, parents=parents, states=order,
                      printed=seen_msgs, spoken=spoken, cut_at=cut_at)

    # --- the exact model, one command at a time ---------------------------------

    def start_state(self) -> _State:
        """The state the game opens in, after the opening rule pass.

        `explore` builds the same thing; this is it on its own, for a caller
        that wants to *step* rather than search - `libplan`, which builds a
        walkthrough and checks each command against the model as it goes.
        """
        state = _State(
            here=self.start, at_terminal=False,
            where=tuple(t.at for t in self.things),
            flags=(0,) * self.flags,
            fired=(0,) * len(self.rules),
            asked=(0,) * len(self.topics),
            heat=0,
            pwhere=tuple(p.at for p in self.people),
            turn=-1,
            sealed=tuple(int(t.starts_sealed) for t in self.topics),
            altered=(0,) * len(self.topics),
            heard=(0,) * self.heard_bytes)
        return self._settle(state, self._heat_cap(), set(), self._clock())

    def step(self, state: _State, command: str) -> _State | None:
        """The state after `command`, or None if it is not a legal turn here.

        Exactly what `explore` would have followed, so a walkthrough built
        step by step is one `explore` would have found - the same rule pass,
        the same clamps. Commands are the names `explore` uses: `down`,
        `take badge`, `ask marnes about allison`, `use`, `archive pump`,
        `leave`, `accuse jahns`, `look`.
        """
        moves = dict(self._moves(state, self._heat_cap(), set(), set(),
                                 self._clock(), self._logged_cap()))
        if command in moves:
            return moves[command]
        words = command.split(" ")
        if words[0].upper() == "GO":
            # Travel, which `explore` does not enumerate either: a journey
            # is the step moves along a route, each its own turn, so every
            # state it reaches is one `explore` reaches by walking.
            import libtravel  # libtravel imports this module
            return libtravel.go(self, state, command, moves)
        if words[0].upper() in ("ASK", "SHOW") and self.interview:
            # An interview: `SHOW` by name or door word, and every `ASK` a
            # person of the case answers. `explore` follows a `SHOW` that
            # sets a flag by its door word, and no `ASK`: an answer changes
            # `HEARD` and nothing else.
            import libinterview  # libinterview imports this module
            reply = libinterview.reply(self, state, command)
            if reply is None or reply.after is None:
                return None
            return self._settle(reply.after, self._heat_cap(), set(), self._clock())
        if words[0].upper() == "WAIT":
            # The same turns as `look` repeated: `explore` has them.
            import libtime  # libtime imports this module
            return libtime.wait_state(self, state, command)
        return self._accuse_by_name(state, command, moves)

    def _accuse_by_name(self, state: _State, command: str,
                        moves: dict[str, _State]) -> _State | None:
        """`accuse <name>`, which `explore` does not enumerate - a name is
        another way of saying a door it already follows - but which `step`
        must take, so a walkthrough or a player that names somebody is held
        to the same model. Legal where the device would act: one person,
        whose door is in this room - and then it *is* that door's
        accusation, the household compared and an empty flat refused, so a
        name can never mean more than the door it resolves to."""
        words = [w for w in command.split(" ") if w]
        if not words or words[0].upper() != "ACCUSE" or not phrase_of(command, 0):
            return None
        count, found = self.resolve(phrase_of(command, 0), state.here,
                                    state.flags)
        if count != 1 or found[0].door is None \
                or self.doors[found[0].door].room != state.here:
            return None
        return moves.get(f"accuse {self.doors[found[0].door].name.lower()}")

    def satisfied(self, state: _State, conditions: list[tuple[int, int]]) -> bool:
        """Whether every condition holds in `state`."""
        return all(self._holds_in(state, op, arg) for op, arg in conditions)

    def droppable(self) -> set[int]:
        """Things whose being *put down somewhere* any rule can notice.

        The reduction that makes the search finish, and it is sound rather
        than a sample. Dropping a thing changes exactly three conditions:
        `C_HAVE` goes false, `C_CARRYING` falls, and `C_HERE` goes true. The
        first two can only stop a rule firing, never start one - so the only
        way putting something down can *open* anything is through a `C_HERE`
        that names it.

        For every other thing, which floor it is lying on is a distinction the
        rule language cannot make, and modelling it multiplies the state space
        by the number of rooms per object for nothing. `worlds_mystery` has no
        `C_HERE` at all, which takes it from over 200,000 states to a few
        thousand.

        The one thing this gives up is a world where *not* holding something
        matters - a rule with `HAVE` in it that the player would rather did
        not fire. That is exotic, it is stated here rather than buried, and
        `explore` can be given a world with a `C_HERE` on the thing to model
        it.
        """
        observed = {arg for rule in self.rules for op, arg in rule.when
                    if op == C_HERE}
        observed |= {arg for op, arg in self.goal if op == C_HERE}
        return observed

    def _heat_cap(self) -> int:
        """The largest attention any condition asks about.

        Above it the world is blind, so the search need not count higher - and
        must not, or a rule that adds one every turn makes the space infinite.
        """
        thresholds = [arg for rule in self.rules for op, arg in rule.when
                      if op == C_HEAT]
        thresholds += [arg for op, arg in self.goal if op == C_HEAT]
        return max(thresholds, default=0)

    def _clock_cap(self) -> int:
        """The latest turn any condition asks about; the clock stops there.

        Exact for the same reason `_heat_cap` is: no condition can tell turn
        N+1 from turn N once every deadline has passed. Zero when nothing
        reads the clock, which is what keeps every existing world's state
        space the size it was.
        """
        deadlines = [arg for rule in self.rules for op, arg in rule.when
                     if op == C_TURN]
        deadlines += [arg for op, arg in self.goal if op == C_TURN]
        return max(deadlines, default=0)

    def reads_shift(self) -> bool:
        """Whether any rule or the goal reads the time of day."""
        return any(op == C_SHIFT for rule in self.rules for op, _ in rule.when) \
            or any(op == C_SHIFT for op, _ in self.goal)

    def _clock(self, horizon: int | None = None) -> _Clock:
        """How the search counts turns: clamped at the last deadline, and
        past it either round the day or, with a `horizon`, exactly up to
        that and no further. See `explore` on why there are two."""
        cap = self._clock_cap()
        if horizon is not None:
            return _Clock(max(cap, horizon), 0)
        return _Clock(cap, DAY if self.reads_shift() else 0)

    def _logged_cap(self) -> int:
        """The most questions any condition counts; the log stops there.

        The search starts the log at zero, which is a fresh card. A card that
        already holds a log from an earlier game starts higher, and what that
        opens is exactly what `C_LOGGED` is for - so a rule keyed on it is
        one `explore` reaches by asking, and one the device may also fire on
        the opening pass. Both are what the author meant.
        """
        counts = [arg for rule in self.rules for op, arg in rule.when
                  if op == C_LOGGED]
        counts += [arg for op, arg in self.goal if op == C_LOGGED]
        return max(counts, default=0)

    def _moves(self, state: _State, cap: int, printed: set[int],
               spoken: set[int], clock_cap: _Clock | None = None, log_cap: int = 0,
               settled: dict[_State, _State] | None = None
               ) -> list[tuple[str, _State]]:
        """Every command that is legal here, and where it leads.

        `settled` is `explore`'s memo of what the rule pass makes of each
        pre-pass state. `step` takes one command and passes none.
        """
        out: list[tuple[str, _State]] = []

        def turn(name: str, changed: _State) -> None:
            if settled is None:
                out.append((name, self._settle(changed, cap, printed, clock_cap)))
                return
            after = settled.get(changed)
            if after is None:
                after = settled[changed] = self._settle(changed, cap, printed,
                                                        clock_cap)
            out.append((name, after))

        if state.at_terminal:
            # The classifier is listening, so the word table is not. This is
            # `ATTERM` and it is the whole of the switch.
            turn("leave", state._replace(at_terminal=False))
            for index, topic in enumerate(self.topics):
                asked = _set(state.asked, index, 1)
                turn(f"archive {topic.words[0].lower()}",
                     state._replace(asked=asked,
                                    heat=min(cap, state.heat + topic.heat),
                                    logged=min(log_cap, state.logged + 1)))
            return out

        # A turn that does nothing but let the rules run. Not padding: rules
        # are one pass, so a cascade of two needs two turns and this is the
        # cheaper one.
        turn("look", state)

        for direction, target in self.rooms[state.here].exits.items():
            turn(direction.lower(), state._replace(here=target))

        for index, thing in enumerate(self.things):
            if thing.portable and state.where[index] == state.here:
                turn(f"take {thing.name}",
                     state._replace(where=_set(state.where, index, CARRIED)))
            elif state.where[index] == CARRIED and index in self.droppable():
                turn(f"drop {thing.name}",
                     state._replace(where=_set(state.where, index,
                                               state.here)))

        for pid, person in enumerate(self.people):
            if state.pwhere[pid] != state.here:
                continue
            for tid, topic in enumerate(self.topics):
                line = self._line_for(pid, tid, state.flags)
                if line is not None:
                    spoken.add(line)
                flags = state.flags
                if line is not None and self.lines[line].sets != NONE:
                    flags = _set(flags, self.lines[line].sets, 1)
                turn(f"ask {person.name} about {topic.words[0].lower()}",
                     state._replace(asked=_set(state.asked, tid, 1),
                                    flags=flags))

        if self.terminal is not None and state.here == self.terminal:
            turn("use", state._replace(at_terminal=True))

        # A document shown to somebody at their door, where the answer sets
        # a flag; every other `SHOW` is a turn that changes nothing, which
        # `look` already is.
        if self.interview and any(a.sets != NONE for a in self.interview):
            import libinterview  # libinterview imports this module
            for command, changed in libinterview.shows(self, state):
                turn(command, changed)

        # The accusation, once. Anyone with a name can be accused from
        # anywhere; a door only from the room it is on.
        if self.culprit is not None and not state.accused:
            assert self.won is not None and self.lost is not None
            names = [(p.name, p.name) for p in self.people]
            names += [(d.name, d.subject) for d in self.doors
                      if d.room == state.here and d.subject is not None]
            for word, name in names:
                guilty = name.upper() == self.culprit.upper()
                flag = self.won if guilty else self.lost
                turn(f"accuse {word.lower()}",
                     state._replace(accused=1, flags=_set(state.flags, flag, 1)))

        return out

    def _line_for(self, person: int, topic: int,
                  flags: tuple[int, ...]) -> int | None:
        """The row that would be spoken, or None for the person's default."""
        for index, line in enumerate(self.lines):
            if line.person != person or line.topic != topic:
                continue
            if line.gate == NONE or flags[line.gate]:
                return index
        return None

    def _settle(self, state: _State, cap: int,
                printed: set[int], clock_cap: _Clock | None = None,
                said: list[tuple[int, int]] | None = None) -> _State:
        """One pass of the rule table, which is what a turn actually costs.

        The clock reads as the number of commands already taken: the opening
        pass sees zero and the pass after the N-th command sees N. The device
        ticks `CLOCK` after its pass; this ticks at the top of the next one,
        which is the same reading at every point a rule or the goal looks -
        and it is the goal that decides it, because `solve` reads the state
        this returns, and a tick after the pass would have the goal seeing
        one turn more than the rules did. `test_clock.py` holds the two to it.

        `said` collects every `A_PRINT` and `A_GOTO` that fires, as
        `(op, arg)` in the order the device prints them - which a journey
        stops on (`libtravel`): a rule that moves the player has said
        something, even to the room they were already in.
        """
        clock = clock_cap or _Clock()
        state = state._replace(turn=clock.tick(state.turn))
        for number, rule in enumerate(self.rules):
            if rule.once and state.fired[number]:
                continue
            if not all(self._holds_in(state, op, arg) for op, arg in rule.when):
                continue
            for op, arg, arg2 in rule.then:
                if op in (A_PRINT, A_GOTO) and said is not None:
                    said.append((op, arg))
                state = self._apply(state, op, arg, arg2, cap, printed)
            state = state._replace(fired=_set(state.fired, number, 1))
        return state

    def _holds_in(self, state: _State, op: int, arg: int) -> bool:
        if op == C_AT:
            return state.here == arg
        if op == C_HAVE:
            return state.where[arg] == CARRIED
        if op == C_HERE:
            return state.where[arg] == state.here
        if op == C_FLAG:
            return bool(state.flags[arg])
        if op == C_NFLAG:
            return not state.flags[arg]
        if op == C_CARRYING:
            return sum(1 for w in state.where if w == CARRIED) >= arg
        if op == C_ASKED:
            return bool(state.asked[arg])
        if op == C_HEAT:
            return state.heat >= arg
        if op == C_WITH:
            return state.pwhere[arg] == state.here
        if op == C_TURN:
            return state.turn >= arg
        if op == C_SHIFT:
            # Exact whichever way the clock is counted: clamped turns are
            # only ever clamped in a world that reads no shift, and a
            # wrapped one keeps its remainder modulo the day.
            return shift_of(state.turn) == arg
        if op == C_LOGGED:
            return state.logged >= arg
        if op == C_SEALED:
            return bool(state.sealed[arg])
        if op == C_ALTERED:
            return bool(state.altered[arg])
        raise ValueError(f"no condition {op}")

    def _apply(self, state: _State, op: int, arg: int, arg2: int, cap: int,
               printed: set[int]) -> _State:
        if op == A_SET:
            return state._replace(flags=_set(state.flags, arg, 1))
        if op == A_CLEAR:
            return state._replace(flags=_set(state.flags, arg, 0))
        if op == A_PRINT:
            printed.add(arg)
            return state
        if op == A_GOTO:
            return state._replace(here=arg)
        if op == A_MOVE:
            return state._replace(where=_set(state.where, arg, arg2))
        if op == A_HEAT:
            return state._replace(heat=min(cap, state.heat + arg))
        if op == A_COOL:
            return state._replace(heat=max(0, state.heat - arg))
        if op == A_SEND:
            return state._replace(pwhere=_set(state.pwhere, arg, arg2))
        if op == A_SEAL:
            return state._replace(sealed=_set(state.sealed, arg, 1))
        if op == A_UNSEAL:
            return state._replace(sealed=_set(state.sealed, arg, 0))
        if op == A_ALTER:
            return state._replace(altered=_set(state.altered, arg, 1))
        if op == A_TRUTH:
            return state._replace(altered=_set(state.altered, arg, 0))
        raise ValueError(f"no action {op}")


class _Clock(NamedTuple):
    """How the model's clock ticks: up to `cap` exactly, and past it either
    stopped, or - with a `cycle` - round the day, keeping the turn's
    remainder so that a shift reads the same as it would unclamped."""

    cap: int = 0
    cycle: int = 0

    def tick(self, turn: int) -> int:
        turn += 1
        if turn <= self.cap:
            return turn
        if not self.cycle:
            return self.cap
        return self.cap + (turn - self.cap) % self.cycle


class _State(NamedTuple):
    """Everything a turn can change, hashable so the search can visit it once.

    This is the overlay and nothing else, with `at_terminal` for `ATTERM` -
    which is not saved on the device, because standing up is what a restore
    does anyway.
    """

    here: int
    at_terminal: bool
    where: tuple[int, ...]
    flags: tuple[int, ...]
    fired: tuple[int, ...]
    asked: tuple[int, ...]
    heat: int
    pwhere: tuple[int, ...]
    #: Turns taken, clamped at the latest deadline any condition reads.
    turn: int = 0
    #: Questions the archive has logged, clamped the same way. Not overlay:
    #: the device re-counts it from the file, which is the truth.
    logged: int = 0
    #: Which topics the archive is sealing, and which it is serving altered.
    sealed: tuple[int, ...] = ()
    altered: tuple[int, ...] = ()
    #: Whether the one accusation has been made.
    accused: int = 0
    #: `HEARD`: a byte a name, a bit a question asked of them. Empty in a
    #: world with no interview. What it changes is a line of text, never
    #: what can happen next, so `explore` does not enumerate the questions
    #: that set it and its states all have it clear.
    heard: tuple[int, ...] = ()


def _set(values: tuple[int, ...], index: int, value: int) -> tuple[int, ...]:
    """One element changed, since a state has to stay hashable."""
    if values[index] == value:
        return values
    return (*values[:index], value, *values[index + 1:])


@dataclass
class Search:
    """What `World.explore` found, and the three questions asked of it."""

    world: World
    parents: dict[_State, tuple[_State, str] | None]
    states: list[_State]
    #: Message indices some reachable state prints.
    printed: set[int]
    #: Line indices some reachable state speaks.
    spoken: set[int]
    #: The horizon the search stopped at, if it stopped any state there.
    #: None means it ran out of states on its own and every answer below is
    #: exact; a number means "not reached" is only "not within this many
    #: turns", and `unreached` says it that way.
    cut_at: int | None = None

    @property
    def unreached(self) -> str:
        """How to say "not found": unreachable, or not within the horizon."""
        if self.cut_at is None:
            return "unreachable"
        return f"not reached within {self.cut_at} turns"

    def solve(self) -> list[str] | None:
        """The shortest sequence of commands that satisfies the goal.

        `None` means the goal is unreachable, which is the bug this exists to
        find: a game that looks finished, plays for an hour and cannot be won
        - when `cut_at` is None. When a horizon cut the search it means only
        that no walkthrough finishes within `cut_at` turns; `unreached` says
        which. A world with no goal is not solvable-or-not, so it returns `[]`.
        """
        if not self.world.goal:
            return []
        for state in self.states:
            if all(self.world._holds_in(state, op, arg)
                   for op, arg in self.world.goal):
                return self._path(state)
        return None

    def _path(self, state: _State) -> list[str]:
        commands: list[str] = []
        while True:
            step = self.parents[state]
            if step is None:
                return list(reversed(commands))
            state, command = step
            commands.append(command)

    def unseen(self) -> dict[str, list[str]]:
        """Authored content no reachable state can show.

        The practical fair-play bug is not an unwinnable game - that one gets
        noticed. It is a clue behind a door that never opens, which reads to
        the player as the author having been unfair when they were only wrong.

        With `cut_at` set, "no reachable state" is "no state within `cut_at`
        turns": a rule on a shift that has not come round yet is listed here
        and is not dead. `unreached` is the word for it, and `dead_rules` is
        the check that can call a rule dead.
        """
        world = self.world
        visited = {s.here for s in self.states}
        held = {i for s in self.states for i, w in enumerate(s.where)
                if w == CARRIED}
        stood = {w for s in self.states for w in s.pwhere}
        return {
            "rooms": [r.name for i, r in enumerate(world.rooms)
                      if i not in visited],
            "things": [t.name for i, t in enumerate(world.things)
                       if t.portable and i not in held],
            "messages": [world.messages[i][:40]
                         for i in range(len(world.messages))
                         if i not in self.printed],
            "lines": [f"{world.people[ln.person].name} on "
                      f"{world.topics[ln.topic].name}"
                      for i, ln in enumerate(world.lines)
                      if i not in self.spoken],
            "people": [p.name for i, p in enumerate(world.people)
                       if p.at not in visited and p.at not in stood],
            # A rule no reachable state fires is the quietest authoring bug
            # there is: it has no error, no output and nothing to notice. The
            # rule that was supposed to charge for reading a sealed record was
            # one of these, and this is what found it.
            "rules": [f"rule {i}" for i in range(len(world.rules))
                      if not any(s.fired[i] for s in self.states)],
        }


def resolve_topics(world: World, titles: list[str]) -> None:
    """Turn every topic's article titles into the ids the card knows.

    `Topic.docs` are numbers because `buildwikibin.build` is handed a document
    count and never sees the index. Somebody has to bridge that, and doing it
    here means the world is the only thing that knows both - a build that
    resolved titles itself would need the index passed through three call
    sites that have no other use for it.

    Titles are matched case-insensitively and an unknown one is an error
    rather than a topic that quietly marks nothing: a mistyped title is
    exactly the bug that makes a clue unfindable, and it is invisible at play
    time because the archive still answers.
    """
    index = {title.upper(): doc for doc, title in enumerate(titles)}
    for topic in world.topics:
        docs = []
        for title in topic.titles:
            doc = index.get(title.upper())
            if doc is None:
                raise ValueError(
                    f"topic {topic.name!r} names the article {title!r}, "
                    f"which is not on this card")
            docs.append(doc)
        topic.docs = docs
