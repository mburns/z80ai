#!/usr/bin/env python3
"""
A detective from outside: a model plays every seed, and says where it got stuck.

    python tools/detective.py --seeds 1-20 --offline       # baselines, no API
    python tools/detective.py --seeds 1-20                 # claude-haiku-5-5
    python tools/detective.py --seeds 1-5 --model claude-sonnet-5-5 --max-turns 200

`libplan` proves a case can be solved: it reaches every clue and the
accusation. It does not say whether anybody would *see* the solution, and the
only player available at the volume the generator produces cases is a model.
This is a model outside the game, used the way `wordings.py` uses one, and it
plays through exactly what a person has: the game's text in the emulator, one
command a turn, and a manual.

## What the model is told

`HELP`, which is what a game's manual would say, and `OPENING`, which is the
back of the box - a death recorded as natural causes, one accusation, a file
that closes. Not the victim, not the circle, not the deadline's number, and
never the case sheet. Everything else it reads off the screen. Each turn it
gets the transcript so far as a conversation - the game's output as the user,
its own commands as the assistant - with prompt caching on the growing prefix,
so a turn pays full price for one screen rather than for the whole game.

## What a run writes

Two files per seed. The **review file**, in the shape `wordings.py` writes: a
block of `#` lines a person reads first - the verdict, turns against
`libplan`'s walkthrough, who was accused and who did it, tokens and cost, and
**every command the parser refused** with what it said - and then the
transcript, to read. Beside it, the **transcript file**: the same session
with only the `# world:` header, ending in `quit`, which is what
`tools/transcript.py` replays and what its `--update` rewrites. The review
cannot be both, because `--update` would write over its header.

A seed whose run fails - the API, the emulator, anything - is recorded as
`error` and the sweep goes on; errors are counted beside the solve rate and
kept out of its denominator, because a case the model never finished is not
a case it failed. Credentials that are missing or refused, and a model that
does not exist, stop the sweep instead: every seed would fail the same way.

Refused commands are the other half of #109: the next dozen wordings, from a
stranger. A wrong accusation is the third number - the red herring that
worked, or the clue that was not legible - and the transcript says which.

## Baselines, in the same table

A solve rate means something only between the numbers a player with no
judgement gets, and only paired over the same seeds. So every seed also
reports, with no API:

- **random**: one name drawn from the circle, which is right 1 time in the
  circle's size;
- **spouse**: always the spouse, which `cases.py --seeds` puts at 5%;
- **script**: `libplan`'s walkthrough played through this same harness, which
  must win every time, or the harness is what is broken.

Rates come with a 95% Wilson interval, because twenty seeds is a sample and
a percentage without its width reads like a measurement.

## What it is not

It plays the standalone case, `buildif.build(world)`, which is what
`tests/transcripts/case7.txt` pins - not the case over the card, whose
archive answers questions the standalone game cannot. The key is
`ANTHROPIC_API_KEY` or an `ant auth login` profile; CI has neither and never
calls the API - the tests play a scripted model.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import buildif
import buildtravel
import buildwho
import libworld
import transcript
from libhost import AgonHost
from libz80emu import Z80Error

#: The cheap one, so a sweep of a hundred seeds is routine.
DEFAULT_MODEL = "claude-haiku-5-5"


@dataclass(frozen=True)
class Price:
    """Dollars per million tokens: base input, 5-minute cache write, cache
    read, output. `long_over` and `long_factor` are Haiku 5.5's second tier:
    a request whose whole prompt passes it pays every price times the
    factor, judged request by request."""

    input: float
    write: float
    read: float
    output: float
    long_over: int | None = None
    long_factor: float = 1.0


#: platform.claude.com/docs/en/about-claude/pricing, read 2026-12-11.
PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(0.10, 0.125, 0.01, 0.50,
                              long_over=100_000, long_factor=5.0),
    "claude-sonnet-5-5": Price(2.0, 2.5, 0.10, 10.0),
    "claude-opus-5-5": Price(4.0, 5.0, 0.20, 20.0),
}

#: The manual. A verb named here is one `tests/test_detective.py` sends to
#: the game and checks the parser knows, so the manual cannot promise a
#: word the game does not have.
VERBS = ("LOOK", "INVENTORY", "TAKE", "DROP", "READ", "EXAMINE", "KNOCK",
         "ACCUSE", "USE", "UP", "DOWN", "EAST", "WEST", "HELP", "GO", "NOTES",
         "SUSPECTS", "ASK", "SHOW", "TIME", "WAIT")

HELP = """\
You are playing a text adventure in Silo 18, a sealed underground silo whose
levels are joined by one long stair. Type one command a turn. HELP lists the
game's verbs, and is not a turn.

Moving: UP, DOWN, NORTH, SOUTH, EAST, WEST, or U, D, N, S, E, W. A door off
the stair is marked with its department. On levels with dwellings the ring
corridor is WEST of the stair, and EAST takes you back to the stair.
Travel: GO TO <place> walks you there in one command - GO TO LEVEL 34, GO
TO JUDICIAL (a department), GO TO LEVEL 107, THE RING, GO TO 1000A (a door
mark), or GO TO <name> for the ring somebody lives on. The clock is charged
a turn for every room on the way, exactly as walking it would be, so it
saves commands, not time. If something happens on the way you stop there,
and on arrival you may be told whom you passed on the stair.
Time: TIME says the hour and when the next changeover is, and is not a turn.
WAIT lets one turn pass; WAIT UNTIL THE CHANGEOVER, WAIT UNTIL 0600 or WAIT
UNTIL <name> IS HOME passes turns one by one, and stops if something happens.
Looking: LOOK (or L) describes where you are. INVENTORY (or I) lists what
you carry.
Things: TAKE <thing>, DROP <thing>, READ <thing> (or EXAMINE, or X).
Terminals: USE at a terminal to consult the archive, LEAVE to stand up.
People: call them by name. KNOCK <name> says where somebody lives, or, at
their door, who is behind it. A whole name works for anybody; a surname or
a first name alone, once you have read about them or are standing on their
ring - and if it fits two people, the game asks which, and the next line
you type answers it ("lisa", or a level number for a door that is on more
than one ring). People's homes are not for entering; KNOCK a door by its
mark. A door's address, as a document prints it, is its level and its mark:
47 430 A is the door marked 430A on Level 47's ring, and 47 430A or 430A ON
LEVEL 47 say the same. GO TO an address walks you there; KNOCK, ASK, ACCUSE
and SHOW take it too, and away from the ring say where the door is.
Interviews: at somebody's door, ASK <name> ABOUT THE NIGHT for where they
say they were, ASK <name> ABOUT <the dead> for what they were to them, and
SHOW <thing> TO <name> to hold a document you carry up to them. They tell
you nothing your documents do not, and they remember being asked.
Notebook: NOTES lists what every document you have picked up says, a line
each, grouped by the person it is about. SUSPECTS, once you have the file
that names them, gives each suspect's motive and the alibi you hold for
them. Neither is a turn, neither says anything your documents do not, and
comparing them is up to you.
ACCUSE <name>, standing on their ring, names them as the killer. You get one
accusation, right or wrong."""

OPENING = """\
Somebody in Silo 18 has died, and the record says natural causes. It was not.
The evidence is documents, lying where they were left somewhere in the silo.
Find them, read them, work out who did it, and accuse them at their own
door. One accusation, and Judicial closes the file after a while whether
you have made it or not."""

SYSTEM = (f"{HELP}\n\n{OPENING}\n\nReply with exactly one command for the "
          f"game and nothing else: no commentary, no quotation marks, no "
          f"prompt character.")

#: What the parser says when it did not match. The texts are the game's own,
#: so a reworded message is followed here rather than silently missed.
REFUSALS = (*(buildif.MESSAGES[key].rstrip("'") for key in (
    "MSGVERB", "MSGNOUN", "MSGWHAT", "MSGNOONE", "MSGNODOOR",
    "MSGACCUSEWHO", "MSGKNOCKWHAT", "MSGASKFORM")),
    buildwho.MESSAGES["WS_NOBODY"].rstrip("'"),
    buildtravel.MESSAGES["GS_NOPLACE"].rstrip("'"),
    buildtravel.MESSAGES["GS_WHERE"])

#: A name that fits several people, asked back: "Which Morris: A or B?" -
#: matched on its shape, the typed name in capitals and a colon, so "Which
#: slot? 1 to 9." and prose that happens to start with "Which" are not it.
TIE = re.compile(r"Which [A-Z][A-Za-z0-9]*( [A-Z][A-Za-z0-9]*)*: \S")

#: How a run ended. `error` and `hang` are the harness's failures rather than
#: the player's, and are kept out of a solve rate's denominator.
SOLVED, WRONG, DEADLINE, CAPPED, QUIT, ERROR, HANG = (
    "solved", "wrong accusation", "deadline", "turn cap", "quit", "error",
    "hang")
FAILED = (ERROR, HANG)

#: SDK errors that would fail every seed the same way, so they end the sweep.
#: Matched by class name so the tests can raise them without the SDK.
FATAL_ERRORS = frozenset({"AuthenticationError", "PermissionDeniedError",
                          "NotFoundError"})

#: Typography a model writes and the keyboard does not. Anything else outside
#: ASCII is dropped: `READ_INPUT` takes a byte, and a code point past 255
#: is an IndexError in the emulator rather than a word the parser refuses.
#: Code points rather than the characters, which ruff rightly calls ambiguous.
ASCII: dict[int, str] = {
    **dict.fromkeys((0x2018, 0x2019, 0x201A, 0x201B), "'"),       # curly single
    **dict.fromkeys((0x201C, 0x201D, 0x201E), '"'),               # curly double
    **dict.fromkeys(range(0x2010, 0x2016), "-"), 0x2212: "-",     # dashes, minus
    **dict.fromkeys((0x00A0, 0x2007, 0x2009, 0x202F), " "),       # odd spaces
    0x2026: "...",                                                # ellipsis
}

#: A turn is a few thousand instructions; this is room for a thousand of
#: them and still a bound, so a hang is a failure rather than a wait.
TURN_CYCLES = 200_000_000


# --- the player ---------------------------------------------------------------


@dataclass
class Usage:
    """Tokens and dollars, summed over a run."""

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    cost: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(self.input + other.input, self.output + other.output,
                     self.cache_read + other.cache_read,
                     self.cache_write + other.cache_write,
                     self.cost + other.cost)


def cost(price: Price, usage: Usage) -> float:
    """One request's dollars. Haiku's second tier is judged on the whole
    prompt, cache reads and writes included."""
    prompt = usage.input + usage.cache_read + usage.cache_write
    factor = (price.long_factor if price.long_over is not None
              and prompt > price.long_over else 1.0)
    return factor * (usage.input * price.input + usage.cache_write * price.write
                     + usage.cache_read * price.read
                     + usage.output * price.output) / 1e6


@dataclass(frozen=True)
class Reply:
    command: str
    usage: Usage = field(default_factory=Usage)


class PlayerError(RuntimeError):
    """The player could not produce a command - an API error, a refusal.
    `usage` is what the attempt cost anyway: a refusal is billed."""

    def __init__(self, message: str, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage or Usage()


class Player(Protocol):
    """Anything that turns a game so far into one command.

    `exchanges` is every earlier screen and the command typed at it; `latest`
    is the screen waiting for a command now. A model sees exactly this and
    the system prompt, and nothing else."""

    def move(self, system: str, exchanges: Sequence[tuple[str, str]],
             latest: str) -> Reply: ...


class Scripted:
    """A player that types a list, then quits. `libplan`'s walkthrough is
    the baseline that must win; anything else is a test."""

    def __init__(self, commands: Sequence[str]) -> None:
        self.commands = list(commands)

    def move(self, system: str, exchanges: Sequence[tuple[str, str]],
             latest: str) -> Reply:
        turn = len(exchanges)
        return Reply(self.commands[turn] if turn < len(self.commands) else "quit")


def to_ascii(text: str) -> str:
    """What a keyboard could have typed: curly quotes, dashes and odd spaces
    as their ASCII selves, and anything else outside ASCII dropped."""
    return text.translate(ASCII).encode("ascii", "ignore").decode("ascii")


def parse_command(text: str) -> str:
    """The first line of a reply, in ASCII, with what models add anyway
    taken off."""
    for raw in to_ascii(text).splitlines():
        line = raw.strip().strip("`\"'").strip()
        line = re.sub(r"^>\s*", "", line)
        if line:
            return line
    return ""


class Claude:
    """The Claude API through the official SDK, as `wordings.py` calls it.

    Reads `ANTHROPIC_API_KEY` or an `ant auth login` profile. Top-level
    `cache_control` puts the breakpoint on the last block, so each request
    reads the previous one's prefix from the cache and writes one screen.
    `client` is for tests; left out, the SDK is imported here and only here,
    which keeps it out of `requirements-dev.txt` and out of CI."""

    def __init__(self, model: str, client: Any = None, max_tokens: int = 64,
                 errors: tuple[type[Exception], ...] = ()) -> None:
        #: What the client raises: the SDK's `APIError`, or a test's stand-in.
        #: One named in `FATAL_ERRORS` ends the sweep; any other, the seed.
        self.errors = errors
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise SystemExit("pip install anthropic") from e
            client = anthropic.Anthropic()
            self.errors = (anthropic.APIError,)
        self.client = client
        self.model = model
        self.price = PRICES.get(model)
        self.max_tokens = max_tokens

    def move(self, system: str, exchanges: Sequence[tuple[str, str]],
             latest: str) -> Reply:
        messages: list[dict[str, str]] = []
        for screen, command in exchanges:
            messages.append({"role": "user", "content": screen})
            messages.append({"role": "assistant", "content": command})
        messages.append({"role": "user", "content": latest})
        try:
            message = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=messages, cache_control={"type": "ephemeral"})
        except self.errors as e:
            # The SDK has already retried rate limits, overloads, 5xx and
            # dropped connections; what reaches here is the seed's error -
            # unless no seed could succeed, which ends the sweep loudly.
            names = {c.__name__ for c in type(e).__mro__}
            if names & FATAL_ERRORS:
                raise SystemExit(f"{type(e).__name__} from the API, which every "
                                 f"seed would hit (is --model {self.model} "
                                 f"right?): {e}") from e
            raise PlayerError(f"{type(e).__name__}: {e}") from e
        except TypeError as e:
            # The SDK's word for "no key and no profile", raised at the first
            # request rather than at construction. Every seed would fail the
            # same way, so this ends the sweep rather than the run.
            if "authentication" in str(e):
                raise SystemExit("no credentials: set ANTHROPIC_API_KEY or "
                                 "run `ant auth login`") from e
            raise
        u = message.usage
        usage = Usage(input=u.input_tokens, output=u.output_tokens,
                      cache_read=u.cache_read_input_tokens or 0,
                      cache_write=u.cache_creation_input_tokens or 0)
        if self.price is not None:
            usage.cost = cost(self.price, usage)
        if message.stop_reason == "refusal":
            raise PlayerError("the model refused", usage)
        text = "".join(b.text for b in message.content if b.type == "text")
        return Reply(parse_command(text), usage)


# --- the game -----------------------------------------------------------------


class Game:
    """The case in the emulator, a command at a time.

    `AgonHost` halts when its input runs dry, waiting for the next key with
    the MOS call still pending; appending a line and running again resumes
    the same call. So a session is one host, resumed once a command."""

    def __init__(self, world: libworld.World) -> None:
        self.builder = buildif.build(world)
        self.host = AgonHost(stdin=[], files={})
        self.ended = False
        #: Why the game stopped without being quit, if it did.
        self.hung = ""
        self._run(lambda: self.host.run(self.builder.build(),
                                        max_cycles=TURN_CYCLES))

    def _run(self, go: Callable[[], object]) -> None:
        """Run until the game asks for a line. Anything else is the end:
        `Goodbye.` is a quit, and the rest - a halt nobody asked for, or a
        turn that spent `TURN_CYCLES` - is a hang, not a player's choice."""
        try:
            go()
        except Z80Error as e:
            self.ended, self.hung = True, str(e)
            return
        if self.host.finished:
            return
        self.ended = True
        if not self.screen().rstrip().endswith(buildif.MESSAGES["MSGBYE"]):
            self.hung = "the game halted without asking for a line"

    def screen(self, start: int = 0) -> str:
        return "".join(self.host.output[start:]).replace("\r\n", "\n")

    def here(self) -> int:
        """The room the player is in, read off the device."""
        return self.host.cpu.peek(self.builder.labels["HERE"])

    def flags(self, count: int) -> tuple[int, ...]:
        """The world's flags, read off the device: what a name resolves
        against, since one word of it is enough only once read about."""
        at = self.builder.labels["FLAGS"]
        return tuple(self.host.cpu.peek(at + i) for i in range(count))

    def send(self, command: str) -> str:
        """Type one line; what the game said back, its echo first."""
        if self.ended:
            raise RuntimeError("the game has ended")
        start = len(self.host.output)
        self.host.stdin.append(command)
        self.host.finished = False
        self.host.cpu.halted = False
        self._run(lambda: self.host.cpu.run(max_cycles=TURN_CYCLES))
        return self.screen(start)


def _flat(text: str) -> str:
    return " ".join(text.split())


def closing_message(world: libworld.World) -> str | None:
    """What the deadline prints: the message of the rule that waits on the
    clock. `cases.build_world` adds exactly one."""
    for rule in world.rules:
        if any(op == libworld.C_TURN for op, _ in rule.when):
            for op, arg, _ in rule.then:
                if op == libworld.A_PRINT:
                    return world.messages[arg]
    return None


def refusal(screen: str) -> str | None:
    """The parser's refusal in a screen, or None if it matched."""
    for line in screen.splitlines():
        if line.startswith(REFUSALS) or TIE.match(line):
            return line.strip()
    return None


def accused(world: libworld.World, room: int, command: str,
            flags: tuple[int, ...] = ()) -> str:
    """Who an `accuse` named: the household on a door in the room it was
    typed in, by its number or by the one person a name fits there -
    `World.resolve`, with the flags the game had set, which is what the
    device resolves against. The word itself if neither."""
    words = command.split()
    word = words[1].lower() if len(words) > 1 else ""
    count, found = world.resolve(libworld.phrase_of(command, 0), room,
                                 flags or (0,) * world.flags)
    named = found[0].door if count == 1 else None
    for index, door in enumerate(world.doors):
        if door.room == room and door.subject and (
                door.name.lower() == word or index == named):
            return door.subject
    return word


# --- a run --------------------------------------------------------------------


@dataclass
class Run:
    """One player on one case."""

    seed: int
    verdict: str
    commands: list[str]
    transcript: str
    walkthrough: int
    killer: str
    accused: str | None = None
    unmatched: list[tuple[str, str]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    note: str = ""


def world_spec(seed: int, db_path: Path = cases.DB_PATH) -> str:
    """The `# world:` line `tools/transcript.py` loads the case from. The
    database is named only when it is not the shipped one, so a review file
    committed from the default sweep does not carry one machine's path."""
    spec = f"cases:world_for_seed:{seed}"
    return spec if db_path == cases.DB_PATH else f"{spec}:{db_path}"


def play(world: libworld.World, player: Player, *, seed: int,
         walkthrough: int, max_turns: int, spec: str | None = None) -> Run:
    """Play until an accusation, the deadline, the turn cap, or a quit.

    Never raises for the seed's sake: a player that cannot answer, an
    emulator that throws or a game that hangs is this run's `error` or
    `hang`, and the sweep goes on. Whatever ended it, the transcript ends
    with `quit` typed into the game if the game was still listening."""
    assert world.culprit is not None, "a case has a culprit"
    run = Run(seed, CAPPED, [], "", walkthrough, world.culprit)
    game: Game | None = None
    try:
        game = Game(world)
        _turns(game, world, player, run, max_turns)
        if not game.ended:
            game.send("quit")
    except Exception as e:
        run.verdict, run.note = ERROR, f"{type(e).__name__}: {e}"
    if game is not None:
        if game.hung and run.verdict not in FAILED:
            run.verdict, run.note = HANG, game.hung
        header = f"# {transcript.WORLD_KEY}: {spec or world_spec(seed)}\n"
        run.transcript = header + game.screen()
    return run


def _turns(game: Game, world: libworld.World, player: Player, run: Run,
           max_turns: int) -> None:
    assert world.win_text and world.lose_text, "a case says when it is over"
    win, lose = _flat(world.win_text), _flat(world.lose_text)
    closing = closing_message(world)
    exchanges: list[tuple[str, str]] = []
    latest = game.screen()
    while len(run.commands) < max_turns and not game.ended:
        try:
            reply = player.move(SYSTEM, exchanges, latest)
        except PlayerError as why:
            run.usage = run.usage + why.usage
            run.verdict, run.note = ERROR, str(why)
            return
        run.usage = run.usage + reply.usage
        # What is typed is what is recorded: ASCII, and LOOK for nothing,
        # since an empty line is a turn and the API refuses an empty reply.
        command = to_ascii(reply.command).strip() or "look"
        room, flags = game.here(), game.flags(world.flags)
        screen = game.send(command)
        run.commands.append(command)
        exchanges.append((latest, command))
        latest = screen
        miss = refusal(screen)
        if miss is not None:
            run.unmatched.append((command, miss))
        said = _flat(screen)
        if win in said or lose in said:
            run.verdict = SOLVED if win in said else WRONG
            run.accused = accused(world, room, command, flags)
            return
        if closing is not None and _flat(closing) in said:
            run.verdict = DEADLINE
            return
        if game.ended:
            run.verdict = QUIT


def review(run: Run, model: str) -> str:
    """The file a person reads: the verdict and the refusals first, as `#`
    lines, then the transcript to read. `replayable` is the one to replay."""
    ratio = (f" ({len(run.commands) / run.walkthrough:.2f}x)"
             if run.walkthrough else "")
    u = run.usage
    lines = [f"# detective: seed {run.seed}, {model}",
             f"# verdict: {run.verdict}" + (f" - {run.note}" if run.note else ""),
             f"# turns: {len(run.commands)} against a walkthrough of "
             f"{run.walkthrough}{ratio}",
             f"# accused: {run.accused or 'nobody'}; the killer: {run.killer}",
             f"# tokens: {u.input:,} in, {u.cache_read:,} cache read, "
             f"{u.cache_write:,} cache write, {u.output:,} out; ${u.cost:.4f}",
             "#",
             f"# unmatched ({len(run.unmatched)}): what was typed, and what "
             f"the parser said",
             *(f"#   {typed:<32} {said}" for typed, said in run.unmatched),
             "#"]
    return "\n".join(lines) + "\n" + run.transcript


def write(run: Run, model: str, out: Path) -> tuple[Path, Path]:
    """`seedN-model.txt` to read and `seedN-model.transcript.txt` beside it,
    which is the session alone under its `# world:` line - what
    `tools/transcript.py` replays, and what its `--update` may rewrite."""
    stem = f"seed{run.seed}-{model}"
    readable, replayable = out / f"{stem}.txt", out / f"{stem}.transcript.txt"
    readable.write_text(review(run, model))
    replayable.write_text(run.transcript)
    return readable, replayable


# --- baselines and the table --------------------------------------------------


@dataclass
class Row:
    """One seed: the case, the three baselines, and the model if it played."""

    seed: int
    circle: int
    killer_how: str
    walkthrough: int
    random_hit: bool
    spouse_hit: bool
    script: Run | None = None
    model: Run | None = None
    refused: str = ""


def guess_random(case: cases.Case) -> bool:
    """A name drawn from the circle, seeded by the case so it is repeatable."""
    return random.Random(case.seed).choice(case.circle).name == case.killer


def guess_spouse(case: cases.Case) -> bool:
    """Always the spouse; a circle without one is a miss."""
    return any(s.how == "spouse" and s.name == case.killer for s in case.circle)


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval on a rate, which stays inside [0, 1] and says
    something honest at 0 of 20 - the normal approximation does neither."""
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(name: str, hits: int, n: int) -> str:
    lo, hi = wilson(hits, n)
    share = hits / n if n else 0.0
    return f"| {name} | {hits}/{n} | {share:.0%} | {lo:.0%} to {hi:.0%} |"


def summary(rows: list[Row], model: str | None) -> str:
    """The table over seeds, then solve rates with intervals, paired."""
    head = ("| seed | circle | killer | walk | random | spouse | script |"
            + (" model | turns | accused | unmatched | cost |" if model else ""))
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    made = [r for r in rows if not r.refused]
    for r in rows:
        if r.refused:
            out.append(f"| {r.seed} | refused: {r.refused} |")
            continue
        script = r.script
        cells = [str(r.seed), str(r.circle), r.killer_how, str(r.walkthrough),
                 "hit" if r.random_hit else "-", "hit" if r.spouse_hit else "-",
                 ("won" if script and script.verdict == SOLVED else "LOST")]
        if model:
            m = r.model
            cells += ([m.verdict, str(len(m.commands)), m.accused or "-",
                       str(len(m.unmatched)), f"${m.usage.cost:.4f}"]
                      if m else ["-"] * 5)
        out.append("| " + " | ".join(cells) + " |")
    n = len(made)
    out += ["", "| player | solved | rate | 95% interval |", "|---|---|---|---|",
            _rate("random", sum(r.random_hit for r in made), n),
            _rate("spouse", sum(r.spouse_hit for r in made), n),
            _rate("script", sum(bool(r.script and r.script.verdict == SOLVED)
                                for r in made), n)]
    if made:
        expected = sum(1 / r.circle for r in made) / n
        out.append(f"| random, expected | - | {expected:.0%} | 1 / circle size |")
    ran = [r.model for r in made if r.model is not None]
    # A seed the harness failed on is not one the model failed: it is left
    # out of the denominator and counted on its own line.
    played = [m for m in ran if m.verdict not in FAILED]
    failed = [m for m in ran if m.verdict in FAILED]
    if model and ran:
        solved = [m for m in played if m.verdict == SOLVED]
        out.append(_rate(model, len(solved), len(played)))
        total = sum((m.usage for m in ran), Usage())
        out.append("")
        if failed:
            out.append(f"{len(failed)} seed(s) not counted, an error or a hang: "
                       + ", ".join(str(m.seed) for m in failed) + ".")
        if solved:
            ratio = sum(len(m.commands) / m.walkthrough for m in solved) / len(solved)
            out.append(f"Solved cases took {ratio:.2f}x the walkthrough's turns.")
        out.append(f"{sum(len(m.unmatched) for m in ran)} unmatched commands; "
                   f"{total.input + total.cache_read + total.cache_write:,} "
                   f"input and {total.output:,} output tokens; "
                   f"${total.cost:.4f} in all, "
                   f"${total.cost / len(ran):.4f} a case.")
    return "\n".join(out)


def parse_seeds(text: str) -> list[int]:
    """`1-20`, `3,5,9` or a mix."""
    seeds: list[int] = []
    for part in text.split(","):
        first, _, last = part.strip().partition("-")
        seeds.extend(range(int(first), int(last or first) + 1))
    return seeds


def one_seed(db: sqlite3.Connection, seed: int, player: Player | None,
             max_turns: int, db_path: Path = cases.DB_PATH) -> Row:
    """Build the case, run the baselines and the script, then the player.
    `db_path` is what `db` was opened from, for the transcript's header."""
    try:
        case = cases.generate(db, seed)
        world = cases.build_world(db, case)
    except (cases.Unfair, ValueError) as why:
        # ValueError is `World.check` refusing what the generator shipped -
        # a generator bug, reported in the table rather than ending the sweep.
        return Row(seed, 0, "", 0, random_hit=False, spouse_hit=False,
                   refused=str(why))
    killer = next(s for s in case.circle if s.name == case.killer)
    row = Row(seed, len(case.circle), killer.how, len(case.walkthrough),
              guess_random(case), guess_spouse(case))
    budget = max_turns or case.deadline + 1
    spec = world_spec(seed, db_path)
    row.script = play(world, Scripted(case.walkthrough), seed=seed,
                      walkthrough=len(case.walkthrough),
                      max_turns=len(case.walkthrough), spec=spec)
    if player is not None:
        row.model = play(world, player, seed=seed,
                         walkthrough=len(case.walkthrough), max_turns=budget,
                         spec=spec)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="1-20", help="1-20, or 3,5,9")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"one of {', '.join(PRICES)}")
    ap.add_argument("--max-turns", type=int, default=0,
                    help="commands before giving up; default the case's deadline")
    ap.add_argument("--offline", action="store_true",
                    help="the baselines only, no API")
    ap.add_argument("--db", type=Path, default=cases.DB_PATH)
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent.parent / "data"
                    / "silo" / "detective")
    args = ap.parse_args()

    if not args.db.exists():
        raise SystemExit(f"no database at {args.db}; python data/silo/generate.py")
    if not args.offline and args.model not in PRICES:
        print(f"# {args.model} has no price here; cost will read $0",
              file=sys.stderr)
    player = None if args.offline else Claude(args.model)
    model = None if args.offline else args.model
    if model:
        args.out.mkdir(parents=True, exist_ok=True)

    db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    rows: list[Row] = []
    try:
        for seed in parse_seeds(args.seeds):
            try:
                row = one_seed(db, seed, player, args.max_turns, args.db)
            except Exception as e:
                # `play` keeps a run's failure to itself; this is the case
                # build or a baseline failing, which is still one seed.
                row = Row(seed, 0, "", 0, random_hit=False, spouse_hit=False,
                          refused=f"error: {type(e).__name__}: {e}")
            rows.append(row)
            if row.model is not None and model:
                readable, _ = write(row.model, model, args.out)
                print(f"seed {seed}: {row.model.verdict} in "
                      f"{len(row.model.commands)} -> {readable}", file=sys.stderr)
            else:
                print(f"seed {seed}: {row.refused or 'baselines'}",
                      file=sys.stderr)
    finally:
        # Whatever stopped the sweep - a fatal API error, ^C - the seeds
        # already played are paid for, so their table is written.
        db.close()
        table = summary(rows, model)
        print(table)
        if model:
            (args.out / f"summary-{model}.md").write_text(table + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
