"""
An interview, not a lookup: what the people of a case say at their doors.

    > ask morris about the night
    'I was on post from 2200 to 0600,' says Lisa V. Morris. 'It is on the
    duty list.'

    > show log to morris
    Lisa V. Morris reads the entry twice. 'Level 107, 0310, through, down.
    No return logged before 0600. A gate log says who went through a gate.
    It does not say why.'

`ASK <door | name> ABOUT <door | name | thing>` asks the card (the
testimony, `libtestimony`) about anybody. The people a case names answer
some questions out of the image first (`World.interview`, rows of
`libworld.Answer`): where they were on the night, what they were to the
victim, and what they make of a document held up to them with `SHOW
<thing> TO <person>`. A question asked twice is answered "You asked me
that already", which is `HEARD`, a byte a person in the overlay.

`buildinterview.py` is the device; this is the reference it is held to,
and `World.step` reads it, so `explore` and `libplan` play what the device
plays. It models the standalone game: a question a person of the case has
no answer to is a shrug there, where a merged binary asks the card.

## Fair play

Every answer is a function of the documents the player holds. A claim is
said once the document that records it has been picked up (its gate), and
the same deflection before that whoever is asked; a document shown is
answered in one form of words for its kind, said by everybody it names,
and `NOT_MINE` by everybody it does not. So nothing said at a door tells
the player more than the documents in their hands, and the case's proof
(`cases._check_interview`) refuses one where it would.
"""

from __future__ import annotations

from typing import NamedTuple

import libworld
from libworld import (
    ABOUT,
    ASKED_ALREADY,
    CARRIED,
    MAX_WORD_LEN,
    NOISE_WORDS,
    NONE,
    NOT_MINE,
    SHOWN,
    SHRUG,
    World,
    _set,
    _State,
)

#: What the device says, beside `buildif.MESSAGES`, for the refusals the
#: interview reaches; `buildif` emits these words, and the test holds the
#: reference to them.
SHOW_WHOM = "Show it to whom?"
NO_DOORS = "There is nobody here to show it to."
ASK_FORM = "Ask whom about what? ASK a door, a person or a name ABOUT something."


class Reply(NamedTuple):
    """What the game says, and the state after it before the rule pass -
    or None for a command that is not a turn (a tie asked back)."""

    text: str
    after: _State | None


def split3(line: str) -> tuple[str, str, str]:
    """`SPLIT` on the device: the first three words that are not noise,
    upper-cased, each cut at `MAX_WORD_LEN` - the rest of a long word is
    the next word, as `SP_ONE` leaves it."""
    words: list[str] = []
    for raw in line.split(" "):
        while raw:
            words.append(raw[:MAX_WORD_LEN].upper())
            raw = raw[MAX_WORD_LEN:]
    kept = [w for w in words if w not in NOISE_WORDS][:3]
    return (*kept, "", "", "")[:3]  # type: ignore[return-value]


def interviewee(world: World, title: str) -> int | None:
    """The name with answers whose title this is (`IV_WHO`), or None."""
    for who in world.interviewed():
        if world.names[who].title.upper() == title.upper():
            return who
    return None


def answer_row(world: World, flags: tuple[int, ...], who: int, ask: int,
               thing: int = NONE, about: str | None = None) -> int | None:
    """The first row that answers: this person, this question, its gate
    set. `about` is the title asked about, for an `ABOUT` row."""
    for index, a in enumerate(world.interview):
        if a.who != who or (a.gate != NONE and not flags[a.gate]):
            continue
        if about is not None:
            if ABOUT <= a.ask < SHOWN and \
                    world.names[a.ask - ABOUT].title.upper() == about.upper():
                return index
        elif a.ask == ask and a.thing == thing:
            return index
    return None


def say(world: World, state: _State, row: int) -> Reply:
    """A row said: "You asked me that already" if the question is one the
    person has been asked, the text, `HEARD` marked and the flag set."""
    a = world.interview[row]
    heard = state.heard
    prefix = ""
    if a.ask < SHOWN:
        bit = 1 << a.ask
        if heard[a.who] & bit:
            prefix = ASKED_ALREADY
        heard = _set(heard, a.who, heard[a.who] | bit)
    flags = state.flags if a.sets == NONE else _set(state.flags, a.sets, 1)
    return Reply(prefix + a.text, state._replace(heard=heard, flags=flags))


def door_here(world: World, here: int, word: str) -> int | None:
    """`DOORID`: the door marked `word` in this room."""
    for index, door in enumerate(world.doors):
        if door.room == here and door.name.upper() == word:
            return index
    return None


def noun(world: World, word: str) -> int | None:
    for index, thing in enumerate(world.things):
        if thing.name.upper() == word:
            return index
    return None


def _who_door(world: World, state: _State, line: str, part: int,
              nobody: str) -> tuple[int, str] | tuple[int, Reply]:
    """`WHO_DOOR` then `WHO_FAIL`: (door, title), or (-1 - why, what is
    said instead) - why 0 for nobody, 1 a tie, 2 a door elsewhere."""
    typed = libworld.phrase_of(line, part)
    count, found = world.resolve(typed, state.here, state.flags)
    if count > 1:
        return -2, Reply(libworld.tie_question(typed, [x.title for x in found], count),
                         None)
    if count == 0:
        if len(libworld.name_words(typed)) >= 2:
            return -1, Reply(f"You do not know anybody called '{typed}'.", state)
        return -1, Reply(nobody, state)
    who = found[0]
    if who.door is None or world.doors[who.door].room != state.here:
        # Where a door is, by address, is no turn; where somebody lives is.
        return -3, Reply(world.where_said(who), None if who.addr else state)
    return who.door, who.title


def _nobody(word: str) -> str:
    return f"You do not know anybody called '{word}'."


#: What `ASK <role>` says, in three pieces with the word in the gaps: nobody
#: here is called that, and the place is a `GO TO` away. Not a person, so there
#: is nobody to answer; `buildinterview` prints the same pieces.
ROLE_ASK = ("No one here answers to '", "'. It is a place: GO TO ", ".")


def role_ask(role: libworld.Role) -> str:
    """What `ASK` says of a role, whole: `buildtravel`'s `ROLELINES`."""
    first, second, third = ROLE_ASK
    return f"{first}{role.word}{second}{role.word}{third}"


def _nobody_to_ask(world: World, word: str) -> str:
    """What `ASK <word>` says when it fits nobody: a role is a place, and
    says which command goes there; any other word is nobody."""
    role = world.role_asked(word.upper())
    return _nobody(word) if role is None else role_ask(role)


def reply(world: World, state: _State, command: str) -> Reply | None:
    """What `command` - an `ASK` or a `SHOW` - says, and the state after.
    None for an `ASK` this does not model: one of `World.people`, or a
    world with topics, where the dialogue and the card answer."""
    verb = split3(command)[0]
    if verb == "SHOW":
        return show(world, state, command)
    if verb in ("ASK", "TALK") and not world.people and not world.topics:
        return ask(world, state, command)
    return None


def ask(world: World, state: _State, command: str) -> Reply:
    """`ASK <door | name> ABOUT ...` in a world with no `Person` and no
    topic, as `DO_ASK` takes it in the standalone game."""
    _, w2, w3 = split3(command)
    if not w2:
        return Reply("Who do you want to ask?", state)
    door = None if libworld.names_level(command) else door_here(world, state.here, w2)
    if door is None:
        door, title = _who_door(world, state, command, 0, _nobody_to_ask(world, w2))
        if isinstance(title, Reply):
            # `ask morris rice`: two words, no ABOUT, fitting nobody, is a
            # person and a topic run together - the form, and not a turn.
            words = len(libworld.name_words(libworld.phrase_of(command, 0)))
            if door == -1 and words >= 2 and "ABOUT" not in \
                    [w.upper() for w in command.split(" ")[1:]]:
                return Reply(ASK_FORM, None)
            return title
        if not title:                # an address, and nobody behind it
            return Reply("Nobody answers.", state)
        after = libworld.phrase_of(command, 1)
        w3 = after.split(" ")[0][:MAX_WORD_LEN] if after else ""
    else:
        subject = world.doors[door].subject
        if subject is None:
            return Reply("Nobody answers.", state)
        title = subject
    who = interviewee(world, title)
    if not w3:
        return Reply("What do you want to ask about?", state)
    asked = world.interview_ask(w3)
    if who is not None and asked is not None:
        row = answer_row(world, state.flags, who, asked)
        if row is not None:
            return say(world, state, row)
    thing = noun(world, w3)
    if thing is not None:
        if state.where[thing] != CARRIED:
            return Reply("You are not carrying it.", state)
        subject = world.things[thing].subject or ""
        if not subject:
            return Reply("The screen has nothing to say about that.", state)
        return _whom(world, state, who, subject)
    other = None if libworld.names_level(command) else door_here(world, state.here, w3)
    if other is not None:
        subject = world.doors[other].subject
        if subject is None:          # an empty flat names nobody
            return Reply("The screen has nothing to say about that.", state)
        return _whom(world, state, who, subject)
    typed = libworld.phrase_of(command, 1)
    count, found = world.resolve(typed, state.here, state.flags)
    if count > 1:
        return Reply(libworld.tie_question(typed, [x.title for x in found], count), None)
    if count == 0:
        if len(libworld.name_words(typed)) < 2:
            return Reply(f"I do not know the word '{w3}'.", state)
        return _whom(world, state, who, typed)
    if not found[0].title:           # an address says whose it is only at its door
        return Reply("The screen has nothing to say about that.", state)
    return _whom(world, state, who, found[0].title)


def _whom(world: World, state: _State, who: int | None, title: str) -> Reply:
    """`AD_WHOM`: a person of the case who has an answer about this name
    gives it; anybody else is the card's to answer, and the standalone
    game has no card."""
    if who is not None:
        row = answer_row(world, state.flags, who, ABOUT, about=title)
        if row is not None:
            return say(world, state, row)
        return Reply(SHRUG, state)
    return Reply("Nobody answers.", state)


def show(world: World, state: _State, command: str) -> Reply:
    """`SHOW <thing> TO <door | name>`: a thing carried, held up at
    somebody's door. Anybody the document does not name says `NOT_MINE`."""
    _, w2, w3 = split3(command)
    if not w2:
        return Reply("What do you want to do that to?", state)
    thing = noun(world, w2)
    if thing is None:
        return Reply(f"I do not know the word '{w2}'.", state)
    if state.where[thing] != CARRIED:
        return Reply("You are not carrying it.", state)
    if not w3:
        return Reply(SHOW_WHOM, state)
    if not world.doors:
        return Reply(NO_DOORS, state)
    door = None if libworld.names_level(command) else door_here(world, state.here, w3)
    named: str | None = None
    if door is None:
        door, title = _who_door(world, state, command, libworld.AFTER_THING,
                                _nobody(w3))
        if isinstance(title, Reply):
            return title
        named = title                # who the name is, who may share the door
    subject = world.doors[door].subject
    if subject is None:
        return Reply("Nobody answers.", state)
    who = interviewee(world, named or subject)
    if who is None:
        return Reply(NOT_MINE, state)
    row = answer_row(world, state.flags, who, SHOWN, thing)
    if row is None:
        return Reply(NOT_MINE, state)
    return say(world, state, row)


def shows(world: World, state: _State) -> list[tuple[str, _State]]:
    """Every `SHOW` here whose answer sets a flag not yet set, by door word,
    and the state it leaves before the rule pass: what `explore` follows."""
    out: list[tuple[str, _State]] = []
    for door in world.doors:
        if door.room != state.here or door.subject is None:
            continue
        who = interviewee(world, door.subject)
        if who is None:
            continue
        for thing, where in enumerate(state.where):
            if where != CARRIED:
                continue
            row = answer_row(world, state.flags, who, SHOWN, thing)
            if row is None:
                continue
            sets = world.interview[row].sets
            after = say(world, state, row).after
            if sets != NONE and not state.flags[sets] and after is not None:
                out.append((f"show {world.things[thing].name.lower()} to "
                            f"{door.name.lower()}", after))
    return out
