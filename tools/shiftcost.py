#!/usr/bin/env python3
"""
What a shift costs the exact search, measured the two ways issue #101 names.

    python tools/shiftcost.py                       # both, at the defaults
    python tools/shiftcost.py --max-states 3000000 --horizons 16 32 96

`C_SHIFT` reads a cycle, and `World.explore` keeps its space finite by
clamping every counter at the largest threshold a condition reads - which a
cycle does not have. So either the cycle is state (the clock keeps counting
round the day past the last deadline: exact, complete, and up to `DAY` times
the space), or `reach` is the ceiling it already is and the exact search is
bounded at a horizon (exact inside it, silent past it).

The world is `worlds_mystery` with Walk on a shift: in IT during First Shift,
down the stair otherwise. Two rules that fire every turn and send her, which
is how an authored person keeps a schedule - the shape the corpus's ten
thousand get for nothing from `libpresence`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import libworld
import worlds_mystery
from libworld import Rule, World


def on_shift() -> World:
    """`worlds_mystery`, with Walk keeping First Shift in IT."""
    world = worlds_mystery.mystery()
    walk, it, stair = worlds_mystery.WALK, worlds_mystery.IT_OFFICE, \
        worlds_mystery.STAIR_DEEP
    world.rules += [
        Rule(when=[(libworld.C_SHIFT, 0)], then=[(libworld.A_SEND, walk, it)],
             once=False),
        Rule(when=[(libworld.C_SHIFT, 1)], then=[(libworld.A_SEND, walk, stair)],
             once=False),
        Rule(when=[(libworld.C_SHIFT, 2)], then=[(libworld.A_SEND, walk, stair)],
             once=False),
    ]
    world.check()
    return world


def measure(world: World, max_states: int, horizon: int | None) -> str:
    started = time.perf_counter()
    try:
        search = world.explore(max_states=max_states, horizon=horizon,
                               cycle=horizon is None)
    except RuntimeError:
        took = time.perf_counter() - started
        return f"refused past {max_states:,} states after {took:.1f}s"
    took = time.perf_counter() - started
    solved = search.solve()
    walk = "no walkthrough" if solved is None else f"solved in {len(solved)}"
    return f"{len(search.states):,} states in {took:.2f}s, {walk}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--max-states", type=int, default=2_000_000)
    ap.add_argument("--horizons", type=int, nargs="*", default=[16, 32, 96])
    args = ap.parse_args()

    print(f"no shift rule       {measure(worlds_mystery.mystery(), args.max_states, None)}")
    world = on_shift()
    print(f"cycle as state      {measure(world, args.max_states, None)}")
    for horizon in args.horizons:
        print(f"horizon {horizon:<4}        {measure(world, args.max_states, horizon)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
