"""The detective harness, played by a script rather than a model.

CI has no key and must never call the API, so the model is behind `Player`
and these tests play a scripted one through the real emulator on the hand-
built corpus `test_cases.py` makes. What is held: `libplan`'s walkthrough
wins through the harness - so a model that loses, lost - a wrong accusation
says who was named, the deadline and the turn cap end a run, the parser's
refusals are collected, the transcript file is one `tools/transcript.py`
replays unchanged, and the manual names no verb the parser does not know.

And the ways a sweep could die or lie: a curly apostrophe reaching the
emulator, an API error counted as a failed solve, a crash in one seed taking
the rest with it, a hang called a quit, a refusal's cost going unbilled.
"""

from __future__ import annotations

import sqlite3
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
def db_path(tmp_path_factory):
    where = tmp_path_factory.mktemp("detective")
    _database(where).close()
    return where / "silo.db"


@pytest.fixture(scope="module")
def db(db_path):
    conn = sqlite3.connect(db_path)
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


def test_the_killer_accused_by_name_at_their_door_is_the_same_win(world, case):
    """What the manual now teaches: a name, not an address. The whole name
    and the surname alone - every document has been read by the end of the
    walkthrough - win exactly as the door does."""
    for name in ("dana p. ortiz", "dana ortiz", "ortiz"):
        run = _play(world, [*case.walkthrough[:-1], f"accuse {name}"])

        assert run.verdict == "solved", name
        assert run.accused == "Dana P. Ortiz"
        assert run.unmatched == []


def test_knocking_on_a_name_from_anywhere_says_where_they_live(world):
    run = _play(world, ["knock dana p. ortiz"], max_turns=1)

    assert run.unmatched == []
    assert "Dana P. Ortiz lives at " in run.transcript


def test_a_tie_question_is_a_refusal_and_other_whiches_are_not():
    assert detective.refusal("Which Morris: Robert U. Morris or Lisa V. Morris?") \
        == "Which Morris: Robert U. Morris or Lisa V. Morris?"
    assert detective.refusal("Which Lisa Morris: Lisa V. Morris, Lisa K.") is not None
    assert detective.refusal("Which slot? 1 to 9.") is None
    assert detective.refusal("Which is to say, the stair goes on down.") is None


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


def test_the_review_file_leads_with_the_verdict_and_the_refusals(world, case):
    run = _play(world, ["dance", *case.walkthrough])

    text = detective.review(run, "scripted")

    assert text.startswith("# detective: seed 3, scripted\n# verdict: solved\n")
    assert "# unmatched (1)" in text
    assert "#   dance" in text


def test_the_transcript_file_replays_unchanged_through_transcript_py(
        world, case, db_path, tmp_path):
    spec = detective.world_spec(3, db_path)
    run = detective.play(world, detective.Scripted(["dance", *case.walkthrough]),
                         seed=3, walkthrough=28, max_turns=200, spec=spec)

    _, replayable = detective.write(run, "scripted", tmp_path)
    was, now = transcript.replay(replayable)

    assert was == now, transcript.diff(replayable, was, now)
    assert transcript.header(was)["world"] == f"cases:world_for_seed:3:{db_path}"


def test_the_shipped_database_is_not_named_in_the_world_spec():
    assert detective.world_spec(7) == "cases:world_for_seed:7"


# --- what a model types, and what reaches the emulator -----------------------------


#: Spelled as code points, because the characters are the point and ruff
#: rightly flags them as ambiguous in source.
CURLY_APOSTROPHE, E_ACUTE, NBSP = chr(0x2019), chr(0x00E9), chr(0x00A0)
CURLY_OPEN, CURLY_CLOSE, EM_DASH = chr(0x201C), chr(0x201D), chr(0x2014)


def test_curly_quotes_and_accents_reach_the_game_as_ascii(world):
    run = _play(world, [f"read ortiz{CURLY_APOSTROPHE}s note", f"knock 1200{E_ACUTE}",
                        f"x {CURLY_OPEN}notice{CURLY_CLOSE} {EM_DASH} now"],
                max_turns=3)

    assert run.verdict == "turn cap"
    assert run.commands == ["read ortiz's note", "knock 1200", 'x "notice" - now']


def test_a_reply_is_cut_to_ascii_on_its_first_line():
    assert (detective.parse_command(f"read Ortiz{CURLY_APOSTROPHE}s note")
            == "read Ortiz's note")
    assert detective.parse_command(f"knock Jos{E_ACUTE}{NBSP}Ruiz") == "knock Jos Ruiz"


def test_an_empty_reply_is_typed_and_recorded_as_look(world):
    run = _play(world, [""], max_turns=1)

    assert run.commands == ["look"]
    assert "\n> look\n" in run.transcript


def test_a_player_that_crashes_is_that_seeds_error_not_the_sweeps(world):
    class Crashing:
        def move(self, system, exchanges, latest):
            raise IndexError("string index out of range")

    run = detective.play(world, Crashing(), seed=3, walkthrough=28, max_turns=10)

    assert run.verdict == "error"
    assert run.note == "IndexError: string index out of range"


def test_a_game_that_runs_out_of_cycles_is_a_hang_not_a_quit(world, monkeypatch):
    monkeypatch.setattr(detective, "TURN_CYCLES", 1_000)

    run = _play(world, ["look"])

    assert run.verdict == "hang"
    assert "cycle budget exhausted" in run.note


# --- the model, behind a fake client ----------------------------------------------


class FakeAPIError(Exception):
    """What the SDK's `APIError` is to these tests; the subclasses carry the
    SDK's class names, which is what `Claude` reads."""


class AuthenticationError(FakeAPIError): ...
class PermissionDeniedError(FakeAPIError): ...
class NotFoundError(FakeAPIError): ...
class RateLimitError(FakeAPIError): ...
class OverloadedError(FakeAPIError): ...
class InternalServerError(FakeAPIError): ...
class APIConnectionError(FakeAPIError): ...


class FakeClient:
    """Stands in for `anthropic.Anthropic`: records each request and answers
    with a fixed command and fixed usage, or raises what it was given."""

    def __init__(self, text, raises=None, stop_reason="end_turn"):
        self.requests = []
        self.messages = self
        self.text = text
        self.raises = raises
        self.stop_reason = stop_reason

    def create(self, **request):
        self.requests.append(request)
        if self.raises is not None:
            raise self.raises
        return SimpleNamespace(
            stop_reason=self.stop_reason,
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


def _claude(client):
    return detective.Claude("claude-haiku-5-5", client=client,
                            errors=(FakeAPIError,))


@pytest.mark.parametrize("error", [AuthenticationError, PermissionDeniedError,
                                   NotFoundError])
def test_an_error_every_seed_would_hit_stops_the_sweep(world, error):
    player = _claude(FakeClient("", raises=error("no")))

    with pytest.raises(SystemExit, match=error.__name__):
        detective.play(world, player, seed=3, walkthrough=28, max_turns=5)


@pytest.mark.parametrize("error", [RateLimitError, OverloadedError,
                                   InternalServerError, APIConnectionError])
def test_a_transient_error_after_retries_is_that_seeds_error(world, error):
    player = _claude(FakeClient("", raises=error("try later")))

    run = detective.play(world, player, seed=3, walkthrough=28, max_turns=5)

    assert run.verdict == "error"
    assert run.note == f"{error.__name__}: try later"


def test_a_refusal_is_billed_to_the_run(world):
    player = _claude(FakeClient("", stop_reason="refusal"))

    run = detective.play(world, player, seed=3, walkthrough=28, max_turns=5)

    assert run.verdict == "error"
    assert run.usage.output == 1_000_000
    assert run.usage.cost == pytest.approx(5 * (0.10 + 0.50))   # a 1M-token prompt


def test_errors_are_left_out_of_the_solve_rate_and_counted_apart():
    def row(seed, verdict):
        run = detective.Run(seed, verdict, ["look"], "", 28, "Dana P. Ortiz")
        return detective.Row(seed, 6, "neighbour", 28, random_hit=False,
                             spouse_hit=False, model=run)
    rows = [row(1, "solved"), row(2, "wrong accusation"), row(3, "error"),
            row(4, "hang")]

    table = detective.summary(rows, model="claude-haiku-5-5")

    assert "| claude-haiku-5-5 | 1/2 | 50% |" in table
    assert "2 seed(s) not counted, an error or a hang: 3, 4." in table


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
