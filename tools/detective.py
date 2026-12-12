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

A **review file** per seed, in the shape `wordings.py` writes: a block of `#`
lines a person reads first - the verdict, turns against `libplan`'s
walkthrough, who was accused and who did it, tokens and cost, and **every
command the parser refused** with what it said - and then the transcript
itself. The transcript ends in `quit` and its header names the world, so the
file is one `tools/transcript.py` can replay.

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
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import buildif
import libworld
import transcript
from libhost import AgonHost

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
         "ACCUSE", "USE", "UP", "DOWN", "EAST", "WEST")

HELP = """\
You are playing a text adventure in Silo 18, a sealed underground silo whose
levels are joined by one long stair. Type one command a turn; the game reads
the first two words.

Moving: UP, DOWN, NORTH, SOUTH, EAST, WEST, or U, D, N, S, E, W. A door off
the stair is marked with its department. On levels with dwellings the ring
corridor is WEST of the stair, and EAST takes you back to the stair.
Looking: LOOK (or L) describes where you are. INVENTORY (or I) lists what
you carry.
Things: TAKE <thing>, DROP <thing>, READ <thing> (or EXAMINE, or X).
Terminals: USE at a terminal to consult the archive, LEAVE to stand up.
Dwellings: an address is level, number, ring, so 107 1030 A is the door
marked 1030A on the ring of Level 107. KNOCK <door> on a ring says who
lives behind it.
ACCUSE <door>, standing on that ring, names the household behind it as the
killer. You get one accusation, right or wrong."""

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
REFUSALS = tuple(buildif.MESSAGES[key].rstrip("'") for key in (
    "MSGVERB", "MSGNOUN", "MSGWHAT", "MSGNOONE", "MSGNODOOR",
    "MSGACCUSEWHO", "MSGKNOCKWHAT"))

#: How a run ended.
SOLVED, WRONG, DEADLINE, CAPPED, QUIT, ERROR = (
    "solved", "wrong accusation", "deadline", "turn cap", "quit", "error")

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
    """The player could not produce a command - an API error, a refusal."""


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


def parse_command(text: str) -> str:
    """The first line of a reply, with what models add anyway taken off."""
    for raw in text.splitlines():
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

    def __init__(self, model: str, client: Any = None,
                 max_tokens: int = 64) -> None:
        #: What the client raises that ends a run rather than the sweep.
        self.errors: tuple[type[Exception], ...] = ()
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
            messages.append({"role": "assistant", "content": command or "look"})
        messages.append({"role": "user", "content": latest})
        try:
            message = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=messages, cache_control={"type": "ephemeral"})
        except self.errors as e:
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
            raise PlayerError("the model refused")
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
        self.host.run(self.builder.build(), max_cycles=TURN_CYCLES)
        self.ended = not self.host.finished

    def screen(self, start: int = 0) -> str:
        return "".join(self.host.output[start:]).replace("\r\n", "\n")

    def here(self) -> int:
        """The room the player is in, read off the device."""
        return self.host.cpu.peek(self.builder.labels["HERE"])

    def send(self, command: str) -> str:
        """Type one line; what the game said back, its echo first."""
        if self.ended:
            raise RuntimeError("the game has ended")
        start = len(self.host.output)
        self.host.stdin.append(command)
        self.host.finished = False
        self.host.cpu.halted = False
        self.host.cpu.run(max_cycles=TURN_CYCLES)
        self.ended = not self.host.finished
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
        if line.startswith(REFUSALS):
            return line.strip()
    return None


def accused(world: libworld.World, room: int, command: str) -> str:
    """Who an `accuse` named: a person by name, or the household on a door
    in the room it was typed in. The word itself if neither."""
    words = command.split()
    word = words[1].lower() if len(words) > 1 else ""
    for person in world.people:
        if person.name.split()[0].lower() == word:
            return person.name
    for door in world.doors:
        if door.room == room and door.name.lower() == word and door.subject:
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


def play(world: libworld.World, player: Player, *, seed: int,
         walkthrough: int, max_turns: int) -> Run:
    """Play until an accusation, the deadline, the turn cap, or a quit.

    Whatever ended it, the transcript ends with `quit` typed into the game,
    so it is one `tools/transcript.py` can replay."""
    assert world.culprit is not None, "a case has a culprit"
    assert world.win_text and world.lose_text, "and says when it is over"
    game = Game(world)
    win, lose = _flat(world.win_text), _flat(world.lose_text)
    closing = closing_message(world)
    run = Run(seed, CAPPED, [], "", walkthrough, world.culprit)
    exchanges: list[tuple[str, str]] = []
    latest = game.screen()
    while len(run.commands) < max_turns and not game.ended:
        try:
            reply = player.move(SYSTEM, exchanges, latest)
        except PlayerError as why:
            run.verdict, run.note = ERROR, str(why)
            break
        run.usage = run.usage + reply.usage
        room = game.here()
        screen = game.send(reply.command)
        run.commands.append(reply.command)
        exchanges.append((latest, reply.command))
        latest = screen
        miss = refusal(screen)
        if miss is not None:
            run.unmatched.append((reply.command, miss))
        said = _flat(screen)
        if win in said or lose in said:
            run.verdict = SOLVED if win in said else WRONG
            run.accused = accused(world, room, reply.command)
            break
        if closing is not None and _flat(closing) in said:
            run.verdict = DEADLINE
            break
        if game.ended:
            run.verdict = QUIT
    if not game.ended:
        game.send("quit")
    spec = f"cases:world_for_seed:{seed}"
    run.transcript = f"# {transcript.WORLD_KEY}: {spec}\n{game.screen()}"
    return run


def review(run: Run, model: str) -> str:
    """The file a person reads: the verdict and the refusals first, as `#`
    lines, then the transcript, which `tools/transcript.py` can replay."""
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
    played = [r.model for r in made if r.model is not None]
    if model and played:
        solved = [m for m in played if m.verdict == SOLVED]
        out.append(_rate(model, len(solved), len(played)))
        total = sum((m.usage for m in played), Usage())
        out.append("")
        if solved:
            ratio = sum(len(m.commands) / m.walkthrough for m in solved) / len(solved)
            out.append(f"Solved cases took {ratio:.2f}x the walkthrough's turns.")
        out.append(f"{sum(len(m.unmatched) for m in played)} unmatched commands; "
                   f"{total.input + total.cache_read + total.cache_write:,} "
                   f"input and {total.output:,} output tokens; "
                   f"${total.cost:.4f} in all, "
                   f"${total.cost / len(played):.4f} a case.")
    return "\n".join(out)


def parse_seeds(text: str) -> list[int]:
    """`1-20`, `3,5,9` or a mix."""
    seeds: list[int] = []
    for part in text.split(","):
        first, _, last = part.strip().partition("-")
        seeds.extend(range(int(first), int(last or first) + 1))
    return seeds


def one_seed(db: sqlite3.Connection, seed: int, player: Player | None,
             max_turns: int) -> Row:
    """Build the case, run the baselines and the script, then the player."""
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
    row.script = play(world, Scripted(case.walkthrough), seed=seed,
                      walkthrough=len(case.walkthrough),
                      max_turns=len(case.walkthrough))
    if player is not None:
        row.model = play(world, player, seed=seed,
                         walkthrough=len(case.walkthrough), max_turns=budget)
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
    rows = []
    try:
        for seed in parse_seeds(args.seeds):
            row = one_seed(db, seed, player, args.max_turns)
            rows.append(row)
            if row.model is not None and model:
                path = args.out / f"seed{seed}-{model}.txt"
                path.write_text(review(row.model, model))
                print(f"seed {seed}: {row.model.verdict} in "
                      f"{len(row.model.commands)} -> {path}", file=sys.stderr)
            else:
                print(f"seed {seed}: {row.refused or 'baselines'}",
                      file=sys.stderr)
    finally:
        db.close()

    table = summary(rows, model)
    print(table)
    if model:
        (args.out / f"summary-{model}.md").write_text(table + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
