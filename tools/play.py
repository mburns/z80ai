"""A game, one command a call, for a player that has a shell and no API key.

    python tools/play.py --seed 7 --session s.json "look"
    python tools/play.py --session s.json --score
    python tools/play.py --help-text

A session file holds the seed and the commands typed so far. The first call
for a file builds the case and prints the opening screen; each later call
replays the file in the emulator, types the new command, and prints only the
screen it produced. Nothing but the game's own words is ever printed, so what
a player sees is what a person at the keyboard would. `--score` is for the
person running the experiment: the verdict, the turns against `libplan`'s
walkthrough, who was accused, and every command the parser refused; it also
writes a review file in `tools/detective.py`'s format.

Each call replays the file: a 150-command session costs about a second, so
there is no save to go stale.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import detective
import libworld

MODEL = "claude-code-subagent"
OVER = "The game is over."


@dataclass
class Session:
    """What a session file holds: which case, and what was typed."""

    seed: int
    commands: list[str] = field(default_factory=list)
    db: str = ""

    @classmethod
    def load(cls, path: Path) -> Session:
        raw = json.loads(path.read_text())
        return cls(int(raw["seed"]), list(raw["commands"]), raw.get("db", ""))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"seed": self.seed, "db": self.db,
                                    "commands": self.commands}, indent=1) + "\n")


def build(seed: int, db_path: Path) -> tuple[cases.Case, libworld.World]:
    if not db_path.exists():
        raise SystemExit(f"no database at {db_path}; python data/silo/generate.py")
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        case = cases.generate(db, seed)
        return case, cases.build_world(db, case)
    finally:
        db.close()


def typed(text: str) -> str:
    """What the keyboard gets: the first line, in ASCII, never empty."""
    return detective.parse_command(text) or "look"


def _resume(session: Session, world: libworld.World) -> detective.Game:
    """The game after `session.commands`, replayed from the start."""
    game = detective.Game(world)
    for command in session.commands:
        game.send(command)
    return game


def turn(path: Path, seed: int | None, command: str, db_path: Path) -> str:
    """One call: the screen the command produced."""
    if not path.exists():
        if seed is None:
            raise SystemExit("--seed is required for a new session")
        session = Session(seed, [], str(db_path) if db_path != cases.DB_PATH else "")
        _, world = build(session.seed, db_path)
        game = detective.Game(world)
        session.save(path)
        return game.screen()
    session = Session.load(path)
    db_path = Path(session.db) if session.db else cases.DB_PATH
    _, world = build(session.seed, db_path)
    game = _resume(session, world)
    if game.ended:
        return OVER + "\n"
    line = typed(command)
    screen = game.send(line)
    session.commands.append(line)
    session.save(path)
    return screen


def score(path: Path, out: Path | None = None) -> str:
    """The review text for a session, and the file beside it."""
    session = Session.load(path)
    db_path = Path(session.db) if session.db else cases.DB_PATH
    case, world = build(session.seed, db_path)
    run = detective.play(world, detective.Scripted(session.commands),
                         seed=session.seed, walkthrough=len(case.walkthrough),
                         max_turns=len(session.commands),
                         spec=detective.world_spec(session.seed, db_path))
    run.verdict = {detective.SOLVED: "won", detective.WRONG: "lost",
                   detective.CAPPED: "playing"}.get(run.verdict, run.verdict)
    text = detective.review(run, MODEL)
    (out or path.with_suffix(".review.txt")).write_text(text)
    refused = "\n".join(f"  {c}  ->  {said}" for c, said in run.unmatched) or "  none"
    ratio = (f" ({len(run.commands) / run.walkthrough:.2f}x)"
             if run.walkthrough else "")
    return (f"verdict: {run.verdict}" + (f" - {run.note}" if run.note else "") + "\n"
            f"turns: {len(run.commands)} against a walkthrough of "
            f"{run.walkthrough}{ratio}\n"
            f"accused: {run.accused or 'nobody'}\n"
            f"refused or unparsed ({len(run.unmatched)}):\n{refused}\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="", help="the line to type")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--session", type=Path, help="the session file")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--help-text", action="store_true",
                    help="the manual and opening the player is given")
    ap.add_argument("--db", type=Path, default=cases.DB_PATH)
    args = ap.parse_args(argv)
    if args.help_text:
        print(f"{detective.HELP}\n\n{detective.OPENING}")
        return 0
    if args.session is None:
        ap.error("--session is required")
    if args.score:
        if not args.session.exists():
            raise SystemExit(f"no session at {args.session}")
        sys.stdout.write(score(args.session))
        return 0
    sys.stdout.write(turn(args.session, args.seed, args.command, args.db))
    return 0


if __name__ == "__main__":
    sys.exit(main())
