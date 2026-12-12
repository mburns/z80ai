#!/usr/bin/env python3
"""
What asking at a door costs on the shipped card, now that a household can
be out.

    python tools/knockcost.py dist/CASE7.bin dist/SILO
    python tools/knockcost.py dist/CASE7.bin dist/SILO --doors 6 --wait 0 40

Walks to Level 2's ring, waits `--wait` turns, and asks each of the first
`--doors` doors there about the one beside it. Every ask is measured as the
difference between the run with it and the run without, so the cost of
opening the card and of walking there is not counted. The first ask of a
game also resolves the three shifts through the name index, once; it is
reported on its own line.

Issue #101 set the budget: a question is about 4,600 card bytes and
480,000 instructions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import libpresence
from libhost import AgonHost

RING = ["down", "west"]
DOORS = ["600A", "600B", "600C", "630A", "630B", "630C", "660A", "660B"]


def run(binary: bytes, files: dict[str, bytes], commands: list[str]
        ) -> tuple[str, int, int]:
    host = AgonHost(stdin=[*commands, "!"], files=files)
    out = host.run(binary, max_cycles=4_000_000_000)
    return out, host.cpu.instructions, host.io_bytes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("binary", type=Path)
    ap.add_argument("card", type=Path, help="card stem, such as dist/SILO")
    ap.add_argument("--doors", type=int, default=5)
    ap.add_argument("--wait", type=int, nargs="*", default=[0, 40])
    args = ap.parse_args()

    binary = args.binary.read_bytes()
    files = cases.card_files(args.card)
    doors = DOORS[:args.doors + 1]
    for wait in args.wait:
        before = [*RING, *["look"] * wait]
        _, base_ins, base_io = run(binary, files, before)
        print(f"after {wait} turns of waiting:")
        for count in range(1, len(doors)):
            asks = [f"ask {d} about {doors[i + 1]}"
                    for i, d in enumerate(doors[:count])]
            out, ins, io = run(binary, files, [*before, *asks])
            _, prev_ins, prev_io = (run(binary, files, [*before, *asks[:-1]])
                                    if count > 1 else ("", base_ins, base_io))
            said = " ".join(out.split("> ")[-2].split())
            what = ("out" if libpresence.AWAY in said
                    else "answers" if "says a voice" in said else "no door")
            first = "  (first ask: resolves the shifts)" if count == 1 else ""
            print(f"  {asks[-1]:22} {what:8} {ins - prev_ins:>9,} instructions "
                  f"{io - prev_io:>6,} card bytes{first}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
