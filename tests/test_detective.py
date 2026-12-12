"""The detective harness, played by a script rather than a model.

CI has no key and must never call the API, so the model is behind `Player`
and these tests play a scripted one through the real emulator on the hand-
built corpus `test_cases.py` makes. What is held: `libplan`'s walkthrough
wins through the harness - so a model that loses, lost - a wrong accusation
says who was named, the deadline and the turn cap end a run, the parser's
refusals are collected, the review file is a transcript `tools/transcript.py`
can read back, and the manual names no verb the parser does not know.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import detective
import transcript
from test_cases import _database


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    conn = _database(tmp_path_factory.mktemp("detective"))
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def case(db):
    return cases.generate(db, seed=3)


@pytest.fixture(scope="module")
def world(db, case):
    return cases.build_world(db, case)


def _play(world, commands, max_turns=200):
    return detective.play(world, detective.Scripted(commands), seed=3,
                          walkthrough=28, max_turns=max_turns)


# --- the harness can win, and can lose ------------------------------------------


def test_the_walkthrough_wins_the_case_through_the_harness(world, case):
    run = _play(world, case.walkthrough)

    assert run.verdict == "solved"
    assert run.accused == "Dana P. Ortiz"
    assert run.killer == "Dana P. Ortiz"
    assert len(run.commands) == 28
    assert run.unmatched == []


def test_a_wrong_accusation_loses_and_names_who_was_accused(world, case):
    commands = [*case.walkthrough[:-1], "accuse 1200a"]

    run = _play(world, commands)

    assert run.verdict == "wrong accusation"
    assert run.accused == "Beth K. Moore"


def test_the_deadline_ends_a_run_that_never_accuses(world):
    run = _play(world, ["look"] * 100, max_turns=100)

    assert run.verdict == "deadline"
    assert len(run.commands) == 84                  # the case's deadline turn


def test_the_turn_cap_ends_a_run_before_the_deadline(world):
    run = _play(world, ["look"] * 100, max_turns=5)

    assert run.verdict == "turn cap"
    assert len(run.commands) == 5


def test_a_player_that_quits_is_recorded_as_quitting(world):
    run = _play(world, ["east", "quit"])

    assert run.verdict == "quit"
    assert run.commands == ["east", "quit"]


def test_commands_the_parser_refused_are_collected_with_what_it_said(world):
    run = _play(world, ["dance wildly", "east", "take", "knock 999z"], max_turns=4)

    assert run.unmatched == [
        ("dance wildly", "I do not know the word 'DANCE'."),
        ("take", "What do you want to do that to?"),
        ("knock 999z", "There is no door marked '999Z' here."),
    ]


def test_a_player_error_ends_the_run_and_keeps_the_transcript(world):
    class Broken:
        def move(self, system, exchanges, latest):
            raise detective.PlayerError("overloaded")

    run = detective.play(world, Broken(), seed=3, walkthrough=28, max_turns=10)

    assert run.verdict == "error"
    assert run.note == "overloaded"
    assert run.transcript.endswith("> quit\nGoodbye.\n")


# --- what the model sees and what a person reads ---------------------------------


def test_every_verb_the_manual_names_is_one_the_parser_knows(world):
    run = _play(world, [verb.lower() for verb in detective.VERBS],
                max_turns=len(detective.VERBS))

    refused_verbs = [said for _, said in run.unmatched if "know the word" in said]
    assert refused_verbs == []


def test_the_system_prompt_gives_away_nothing_from_the_case_sheet(case):
    assert "Dana P. Ortiz" not in detective.SYSTEM
    assert "Aaron M. Moore" not in detective.SYSTEM
    assert "84" not in detective.SYSTEM


def test_the_review_file_is_a_transcript_that_ends_the_game(world, case):
    run = _play(world, ["dance", *case.walkthrough])

    text = detective.review(run, "scripted")

    assert transcript.header(text)["world"] == "cases:world_for_seed:3"
    assert transcript.commands(text) == ["dance", *case.walkthrough, "quit"]
    assert "# verdict: solved" in text
    assert "#   dance" in text
    assert "# unmatched (1)" in text


# --- the model, behind a fake client ----------------------------------------------


class FakeClient:
    """Stands in for `anthropic.Anthropic`: records each request and answers
    with a fixed command and fixed usage."""

    def __init__(self, text):
        self.requests = []
        self.messages = self
        self.text = text

    def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=1_000_000, output_tokens=1_000_000,
                                  cache_read_input_tokens=None,
                                  cache_creation_input_tokens=None))


def test_the_model_sees_the_game_as_a_conversation_with_the_cache_on_it():
    client = FakeClient("> Take notice")
    player = detective.Claude("claude-haiku-5-5", client=client)

    reply = player.move("manual", [("screen one", "east")], "screen two")

    request = client.requests[0]
    assert reply.command == "Take notice"
    assert request["system"] == "manual"
    assert request["cache_control"] == {"type": "ephemeral"}
    assert request["messages"] == [
        {"role": "user", "content": "screen one"},
        {"role": "assistant", "content": "east"},
        {"role": "user", "content": "screen two"},
    ]


def test_haiku_costs_its_listed_price_and_five_times_it_over_100k():
    short = detective.Usage(input=50_000, output=1_000_000)
    long = detective.Usage(input=200_000, output=1_000_000)
    price = detective.PRICES["claude-haiku-5-5"]

    assert detective.cost(price, short) == pytest.approx(0.005 + 0.50)
    assert detective.cost(price, long) == pytest.approx(5 * (0.02 + 0.50))


def test_a_reply_is_cut_to_its_first_line_without_decoration():
    assert detective.parse_command("`> read log`\nI think the log matters.") == "read log"
    assert detective.parse_command("\n\n  \"knock 600a\"  ") == "knock 600a"
    assert detective.parse_command("") == ""


# --- the numbers ------------------------------------------------------------------------


def test_the_wilson_interval_stays_inside_zero_and_one():
    assert detective.wilson(0, 20) == pytest.approx((0.0, 0.1611), abs=1e-4)
    assert detective.wilson(20, 20) == pytest.approx((0.8389, 1.0), abs=1e-4)
    assert detective.wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)


def test_the_baselines_are_a_guess_the_spouse_and_the_script(db):
    row = detective.one_seed(db, 3, player=None, max_turns=0)

    assert row.circle == 6
    assert row.killer_how == "neighbour"
    assert row.spouse_hit is False
    assert row.script is not None
    assert row.script.verdict == "solved"
    assert row.model is None


def test_the_summary_puts_an_interval_on_every_solve_rate(db):
    rows = [detective.one_seed(db, 3, player=None, max_turns=0)]

    table = detective.summary(rows, model=None)

    assert "| script | 1/1 | 100% | 21% to 100% |" in table
    assert "| spouse | 0/1 | 0% | 0% to 79% |" in table


def test_seeds_are_ranges_or_lists():
    assert detective.parse_seeds("1-3,7") == [1, 2, 3, 7]
