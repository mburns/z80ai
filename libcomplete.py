"""
What the line editor completes, and what it says when asked: the reference.

    Tab         the word begun, from what the player already knows
    ?  WHAT     what makes sense here, listed; not a turn
    Up arrow    the last line sent, back on the line
    unknown     "Did you mean KNOCK?" for a verb a letter or two off
    HELP <verb> that verb's forms, with an example

`buildcomplete` is the device. This is what it is held to - `tests/test_complete.py`
runs random keystrokes through both - so every rule here is written to be copied
by an assembly routine: a table, a prefix, a counter.

## Fair play is the sources

Every candidate comes from one of eleven sources, and a source offers only what the
player can already see or has already been told:

    DOORW    the marks on the doors of this room
    HOUSE    the households whose names are beside them
    NAMES    `World.names` the player has met or read about (`World.knows`)
    PLACE    every room, which `GO TO` already resolves without being told
    DOC      what is carried
    HERE     what is lying in this room
    NIGHT    the word an interview answers to
    VERB     the words of the game
    PEOPLE   people of the world standing in this room
    ROLE     the words a place goes by (`World.roles`), which `GO TO` takes
    TOPIC    the motives the Judicial file names, once it is held

Nothing here reads the casebook, the culprit or a flag that is not `knows`'s,
but one: a motive is offered as a word to ask about once the file that prints
it is held (`World.known_by`).
A name whose door is in this room is the household beside it; a name the player
has read about is offered once a document naming them is held, which is the rule
`KNOCK <surname>` already answers to. The circle is never listed as a circle.

## The context is the words before the one begun

After the verb, the words typed are scanned for a separator - `ABOUT` or `TO` -
and for leading noise (`THE`), and what is left is the *phrase*: the text after the
last of those, which is what a candidate must begin. Which sources apply is the
verb's row of `CONTEXTS`, and its second list applies after a separator, so
`ASK 1000A ABOUT <tab>` offers other things than `ASK <tab>` does.
"""

from __future__ import annotations

from dataclasses import dataclass

import libworld
from libagon import AGON_CR, AGON_TAB, AGON_UP
from libworld import CARRIED, World

#: Where a candidate comes from. The ids are what the device's lists hold.
DOORW, HOUSE, NAMES, PLACE, DOC, HERE, NIGHT, VERB, PEOPLE, ROLE, TOPIC = range(11)
#: Ends a list of sources.
END = 0xFF

NAME_SOURCES = (DOORW, HOUSE, NAMES)

#: The verb words that take something, and what they take: the sources before a
#: separator, and after one. A verb that is not here completes nothing.
#:
#: `ASK` after `ABOUT` is the night, a household or a name, which is the shape
#: `ASK 1000A ABOUT THE NIGHT` and `ASK 1000A ABOUT LISA MORRIS` have.
CONTEXTS: tuple[tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...]], ...] = (
    (("KNOCK", "ACCUSE"), NAME_SOURCES, NAME_SOURCES),
    (("ASK", "TALK"), (*NAME_SOURCES, PEOPLE), (NIGHT, TOPIC, HOUSE, NAMES, PEOPLE)),
    (("GO",), (PLACE, ROLE, DOORW), (PLACE, ROLE, DOORW)),
    (("SHOW",), (DOC,), NAME_SOURCES),
    (("TAKE", "GET"), (HERE,), (HERE,)),
    (("DROP", "PUT"), (DOC,), (DOC,)),
    (("EXAMINE", "X", "READ"), (HERE, DOC, DOORW), (HERE, DOC, DOORW)),
    (("USE", "CONSULT"), (DOC,), (DOC,)),
    (("HELP",), (VERB,), (VERB,)),
)

#: Words that end one phrase and begin the next. `ABOUT` and `TO` are also noise.
SEPARATORS = ("ABOUT", "TO")

#: The words offered after nothing, and the words `Did you mean` suggests. Long
#: forms only: `L` and `X` are shortcuts for somebody who knows them.
VERBS = ("LOOK", "TAKE", "DROP", "INVENTORY", "EXAMINE", "USE", "CONSULT", "ASK",
         "SHOW", "KNOCK", "ACCUSE", "GO", "NOTES", "SUSPECTS", "TIME", "WAIT",
         "WHAT", "HELP", "SAVE", "RESTORE", "QUIT",
         "NORTH", "SOUTH", "EAST", "WEST", "UP", "DOWN")

#: What `WHAT` lists, a section each: its label, and where it is listed from.
SECTIONS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("You can see: ", (HERE,)),
    ("You carry: ", (DOC,)),
    ("Doors here: ", (DOORW,)),
    ("People here: ", (HOUSE, PEOPLE)),
    ("People you know: ", (NAMES,)),
)
WHAT_HINT = "HELP and a verb says how it is used. Tab finishes a word."

#: The longest candidate, and the longest line the editor keeps.
CAND_MAX = 63
LINE_MAX = libworld.MAX_INPUT_LEN
#: Matches a list prints before it says there are more, and where it wraps.
LIST_MAX = 20
LIST_WIDTH = 76
MORE = "..."
#: The most characters a verb is allowed to be off by, by how long the word is.
SHORT_WORD = 3

TAB, UP, CR = AGON_TAB, AGON_UP, AGON_CR


def upper(text: str) -> str:
    """ASCII upper case only, as the device's `UPPER` does: `ë` stays `ë`."""
    return "".join(c.upper() if "a" <= c <= "z" else c for c in text)


@dataclass(frozen=True)
class Scene:
    """What the player's overlay says: where they are, what flags are set, and
    where everything is."""

    here: int
    flags: tuple[int, ...]
    where: tuple[int, ...]
    pwhere: tuple[int, ...] = ()


def usable(world: World, source: int) -> bool:
    """Whether the world has anything this source could ever offer. A source
    that cannot is left out of the device's lists altogether."""
    return {
        DOORW: bool(world.doors), HOUSE: bool(world.doors), NAMES: bool(world.names),
        PLACE: bool(world.rooms), DOC: bool(world.things), HERE: bool(world.things),
        NIGHT: bool(getattr(world, "interview", False)), VERB: True,
        PEOPLE: bool(world.people), ROLE: bool(world.roles),
        TOPIC: bool(world.interview_words) and world.known_by is not None,
    }[source]


def contexts(world: World, verb_words: set[str]) -> list[tuple[tuple[str, ...],
                                                              tuple[int, ...],
                                                              tuple[int, ...]]]:
    """`CONTEXTS` for this world: the verbs it has, the sources it can use."""
    out = []
    for words, before, after in CONTEXTS:
        have = tuple(w for w in words if w in verb_words)
        if have:
            out.append((have, tuple(s for s in before if usable(world, s)),
                        tuple(s for s in after if usable(world, s))))
    return out


def verbs(verb_words: set[str]) -> list[str]:
    """The words offered after nothing, in the order the device lists them."""
    return [v for v in VERBS if v in verb_words]


def candidates(world: World, scene: Scene, source: int,
               verb_words: set[str]) -> list[str]:
    """Everything one source offers here, in the order the device walks it."""
    here, flags = scene.here, scene.flags
    out: list[str] = []
    if source == DOORW:
        out = [upper(d.name) for d in world.doors if d.room == here]
    elif source == HOUSE:
        out = [d.subject for d in world.doors if d.room == here and d.subject is not None]
    elif source == NAMES:
        for name in world.names:
            if not world.knows(name, here, flags):
                continue
            # The household beside the door is the same person, offered there.
            if name.door is not None and world.doors[name.door].room == here:
                subject = world.doors[name.door].subject
                if subject is not None and upper(subject) == upper(name.title):
                    continue
            out.append(name.title)
    elif source == PLACE:
        out = [room.name for room in world.rooms]
    elif source == DOC:
        out = [t.name for i, t in enumerate(world.things) if scene.where[i] == CARRIED]
    elif source == HERE:
        out = [t.name for i, t in enumerate(world.things) if scene.where[i] == here]
    elif source == NIGHT:
        out = [libworld.NIGHT_WORD]
    elif source == ROLE:
        out = [r.word for r in world.roles]
    elif source == TOPIC:
        if world.known_by is not None and flags[world.known_by]:
            out = list(world.interview_words)
    elif source == VERB:
        out = verbs(verb_words)
    elif source == PEOPLE:
        out = [upper(p.name) for i, p in enumerate(world.people) if scene.pwhere[i] == here]
    return [c[:CAND_MAX] for c in out]


def parse(world: World, verb_words: set[str], line: str) -> tuple[tuple[int, ...], str] | None:
    """The sources a Tab on `line` draws on, and the phrase begun - or None
    when the verb takes nothing. `CP_PARSE` on the device."""
    table = {w: (before, after)
             for words, before, after in contexts(world, verb_words) for w in words}
    n = len(line)

    def skip(i: int) -> int:
        while i < n and line[i] == " ":
            i += 1
        return i

    def word_end(i: int) -> int:
        while i < n and line[i] != " ":
            i += 1
        return i

    i = skip(0)
    end = word_end(i)
    if end == n:                     # the verb itself is being typed
        return (VERB,), line[i:]
    # The device keeps a word to twelve letters and a longer one fits nothing.
    verb = upper(line[i:end])
    if len(verb) > libworld.MAX_WORD_LEN or verb not in table:
        return None
    stage = 0
    start = i = skip(end)
    while True:
        i = skip(i)
        end = word_end(i)
        if end == n:
            break
        word = upper(line[i:end])
        if len(word) <= libworld.MAX_WORD_LEN and word in SEPARATORS:
            stage = 1
            start = skip(end)
        elif (len(word) <= libworld.MAX_WORD_LEN and word in libworld.NOISE_WORDS
              and start == i):
            start = skip(end)
        i = skip(end)
    return table[verb][stage], line[start:]


def matches(world: World, scene: Scene, sources: tuple[int, ...], phrase: str,
            verb_words: set[str]) -> list[str]:
    """Every candidate the phrase begins, whatever its case, in order."""
    want = upper(phrase)
    return [c for s in sources for c in candidates(world, scene, s, verb_words)
            if upper(c).startswith(want)]


def common(found: list[str]) -> str:
    """The longest prefix every match shares, spelt as the first spells it."""
    first = found[0]
    n = len(first)
    for other in found[1:]:
        n = min(n, len(other))
        i = 0
        while i < n and upper(first[i]) == upper(other[i]):
            i += 1
        n = i
    return first[:n]


def listing(items: list[str], col: int = 0) -> str:
    """Items two spaces apart, wrapped before `LIST_WIDTH`, at most `LIST_MAX`
    and then `...`. `CP_ITEM` on the device. Starts at column `col`; the first
    item takes no separator."""
    out = ""
    first = True
    shown = items[:LIST_MAX] + ([MORE] if len(items) > LIST_MAX else [])
    for item in shown:
        if not first:
            if col + 2 + len(item) > LIST_WIDTH:
                out += "\r\n"
                col = 0
            else:
                out += "  "
                col += 2
        out += item
        col += len(item)
        first = False
    return out


def what(world: World, scene: Scene, verb_words: set[str]) -> str:
    """Everything `WHAT` prints, as the screen shows it."""
    out = ""
    for label, sources in SECTIONS:
        sources = tuple(s for s in sources if usable(world, s))
        found = matches(world, scene, sources, "", verb_words)
        if found:
            out += label + listing(found, len(label)) + "\r\n"
    return out + WHAT_HINT + "\r\n"


def distance(a: str, b: str) -> int:
    """Edit distance: a letter inserted, deleted or changed, or two neighbouring
    letters swapped, is one each. `DWON` is a letter from `DOWN`, which is the
    slip that is made. `CP_DIST` on the device."""
    before: list[int] = []
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        now = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            now[j] = min(row[j] + 1, now[j - 1] + 1, row[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                now[j] = min(now[j], before[j - 2] + 1)
        before, row = row, now
    return row[-1]


def did_you_mean(word: str, verb_words: set[str]) -> str | None:
    """The verb nearest `word`, if one is within a letter (a word of four or
    fewer) or two, the first of any that tie. `CP_DYM` on the device."""
    word = upper(word)[:libworld.MAX_WORD_LEN]
    limit = 1 if len(word) <= SHORT_WORD else 2
    best: str | None = None
    best_distance = 255
    for verb in verbs(verb_words):
        d = distance(word, verb)
        if d <= limit and d < best_distance:
            best, best_distance = verb, d
    return best


class Editor:
    """The line editor as the device runs it: keys in, characters out.

    Each `key` returns what the screen is sent, which is how a test compares the
    device to this without parsing a screen.
    """

    def __init__(self, world: World, scene: Scene, verb_words: set[str]) -> None:
        self.world = world
        self.scene = scene
        self.verb_words = verb_words
        self.line = ""
        self.last = ""
        self.again = False

    def key(self, k: str) -> str:
        code = ord(k)
        if code == TAB:
            return self.tab()
        self.again = False           # any other key starts the next Tab afresh
        if code == UP:
            return self.recall()
        if code == CR:
            if self.line:
                self.last = self.line
            self.line = ""
            return "\r\n"
        if code in (8, 127):
            if not self.line:
                return ""
            self.line = self.line[:-1]
            return "\b \b"
        if code < 32 or len(self.line) >= LINE_MAX:
            return ""
        self.line += k
        return k

    def recall(self) -> str:
        if not self.last:
            return ""
        erase = "\b \b" * len(self.line)
        self.line = self.last
        return erase + self.line

    def tab(self) -> str:
        was, self.again = self.again, False
        context = parse(self.world, self.verb_words, self.line)
        if context is None:
            return ""
        sources, phrase = context
        found = matches(self.world, self.scene, sources, phrase, self.verb_words)
        if not found:
            return ""
        out = self.fill(found, phrase)
        if len(found) == 1:
            return out
        self.again = True
        if was:
            out += "\r\n" + listing(found) + "\r\n" + "> " + self.line
        return out

    def fill(self, found: list[str], phrase: str) -> str:
        """Append what every match shares past the phrase, as much as fits, and
        a space after the only match when all of it did."""
        room = max(0, LINE_MAX - len(self.line))
        extra = common(found)[len(phrase):]
        if "a" <= self.line[:1] <= "z":      # typed in lower case: filled the same
            extra = "".join(c.lower() if "A" <= c <= "Z" else c for c in extra)
        added = extra[:room]
        if len(found) == 1 and len(added) == len(extra) and room > len(added):
            added += " "
        self.line += added
        return added


#: The door and thing an example names, whatever the world: a door of no ring a
#: case builds, and a thing no case has, since the player may not have found it.
EXAMPLE_DOOR = "9000A"
EXAMPLE_THING = "the pen"

#: `HELP <verb>`: the words a text answers to, and the text. `{door}` and `{thing}`
#: are the fixed examples above; `{place}` is filled from the world, so an example
#: is something that works there - a room name is on any ring and any map, which is
#: why no example names a person: that would be a name the player has not been told.
HELP: tuple[tuple[tuple[str, ...], str], ...] = (
    (("LOOK", "L"), "LOOK (or L) says where you are and what you can see. Example: LOOK"),
    (("TAKE", "GET"), "TAKE or GET a thing that is here. Example: TAKE {thing}"),
    (("DROP", "PUT"), "DROP or PUT down a thing you carry. Example: DROP {thing}"),
    (("INVENTORY", "I"), "INVENTORY (or I) lists what you carry. Example: INVENTORY"),
    (("EXAMINE", "X", "READ"),
     "EXAMINE (or X, READ) a thing, or a door here. Example: EXAMINE {thing}"),
    (("NORTH", "SOUTH", "EAST", "WEST", "UP", "DOWN", "N", "S", "E", "W", "U", "D"),
     "NORTH, SOUTH, EAST, WEST, UP and DOWN go that way, and N S E W U D are the "
     "short forms. Example: DOWN"),
    (("GO",), "GO a direction, or GO TO a level, a department, a door (by its mark, or "
              "its address as 47 430A) or a name to walk there in one command. "
              "Example: GO TO {place}"),
    (("KNOCK",), "KNOCK on a door here, or on somebody by name; a door elsewhere is "
                 "named by its address, as 47 430A. Example: KNOCK {door}"),
    (("ASK", "TALK"),
     "ASK a door, a person or a name ABOUT a topic, a thing, a door or a name. "
     "Example: ASK {door} ABOUT {thing}"),
    (("ACCUSE",), "ACCUSE a door or a name, once, right or wrong. Example: ACCUSE {door}"),
    (("SHOW",), "SHOW a thing you carry to somebody at their door. "
                "Example: SHOW {thing} TO {door}"),
    (("USE", "CONSULT"), "USE a terminal, and CONSULT a thing you carry to look up what "
                         "it names. Example: CONSULT {thing}"),
    (("NOTES",), "NOTES lists what the documents you have picked up say, by person. "
                 "Not a turn. Example: NOTES"),
    (("SUSPECTS",), "SUSPECTS lists each person of interest once you know who they are, "
                    "with their motive and alibi. Not a turn. Example: SUSPECTS"),
    (("TIME",), "TIME says the time of day. Not a turn. Example: TIME"),
    (("WAIT",), "WAIT UNTIL an hour such as 0600, the changeover, or a person is home. "
                "Example: WAIT UNTIL 0600"),
    (("SAVE", "RESTORE", "LOAD"), "SAVE and RESTORE (or LOAD) keep and bring back a game, "
                                  "in a slot 1 to 9. Example: SAVE 1"),
    (("WHAT", "?"), "WHAT (or ?) lists what you can see, carry, knock on or ask here, "
                    "and costs no turn. Example: WHAT"),
    (("HELP",), "HELP lists the commands, and HELP and a verb says how that verb is "
                "used. Example: HELP KNOCK"),
    (("QUIT", "Q"), "QUIT ends the game. Example: QUIT"),
)


def help_topics(world: World, verb_words: set[str]) -> list[tuple[tuple[str, ...], str]]:
    """`HELP` for this world: the topics whose verbs it has, examples filled in."""
    place = world.rooms[0].name if world.rooms else "the stair"
    out = []
    for words, text in HELP:
        have = tuple(w for w in words if w in verb_words)
        if have:
            text = text.format(door=EXAMPLE_DOOR, thing=EXAMPLE_THING, place=place)
            if "GO" in words and world.roles:
                text += f" Some places go by their work: {', '.join(r.word for r in world.roles)}."
            if "ASK" in words and world.interview_words:
                text += " Once you have read what Judicial wrote, ASK about a motive in it."
            out.append((have, text))
    return out
