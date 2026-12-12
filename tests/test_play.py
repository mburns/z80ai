"""`tools/play.py`: the game one command a call, through a session file.

What is held: the walkthrough of the shipped case 7 played one call at a time
wins and `--score` says so; the same through the hand-built corpus, which CI
has; a garbage command is recorded as refused; a session file round-trips;
and the fair-play rule - nothing a call prints names the culprit unless the
game itself printed it.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data" / "silo"))

import cases

import detective
import play
from test_cases import _database


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    where = tmp_path_factory.mktemp("play")
    _database(where).close()
    return where / "silo.db"


@pytest.fixture(scope="module")
def case(db_path):
    db = sqlite3.connect(db_path)
    try:
        found = cases.generate(db, seed=3)
        cases.build_world(db, found)      # which is what plans the walkthrough
        return found
    finally:
        db.close()


def _call(session, *args, capsys):
    play.main(["--session", str(session), *args])
    return capsys.readouterr().out


def _walk(session, commands, db_path, capsys, seed=3):
    """The opening, then every command through its own call."""
    play.main(["--seed", str(seed), "--session", str(session), "--db", str(db_path)])
    opening = capsys.readouterr().out
    return opening, [_call(session, c, capsys=capsys) for c in commands]


def test_the_walkthrough_played_a_call_at_a_time_wins_and_score_says_so(
        tmp_path, db_path, case, capsys):
    session = tmp_path / "s.json"

    _, screens = _walk(session, case.walkthrough, db_path, capsys)
    report = _call(session, "--score", capsys=capsys)

    assert report.splitlines()[0] == "verdict: won"
    assert "turns: 28 against a walkthrough of 28 (1.00x)" in report
    assert "accused: Dana P. Ortiz" in report
    assert "refused or unparsed (0):" in report
    assert len(screens) == 28


def test_the_shipped_case_7_walkthrough_wins(tmp_path, capsys):
    if not cases.DB_PATH.exists():
        pytest.skip("needs data/silo.db, as case7.txt does")
    session = tmp_path / "s.json"
    db = sqlite3.connect(f"file:{cases.DB_PATH}?mode=ro", uri=True)
    found = cases.generate(db, 7)
    cases.build_world(db, found)
    walkthrough = found.walkthrough
    db.close()

    play.main(["--seed", "7", "--session", str(session)])
    for command in walkthrough:
        play.main(["--session", str(session), command])
    capsys.readouterr()
    report = _call(session, "--score", capsys=capsys)

    assert report.splitlines()[0] == "verdict: won"


def test_a_garbage_command_is_recorded_as_refused(tmp_path, db_path, capsys):
    session = tmp_path / "s.json"
    _walk(session, ["dance wildly"], db_path, capsys)

    report = _call(session, "--score", capsys=capsys)

    assert "verdict: playing" in report
    assert "refused or unparsed (1):" in report
    assert "dance wildly  ->  I do not know the word 'DANCE'." in report


def test_a_wrong_accusation_is_lost_and_names_who(tmp_path, db_path, case, capsys):
    session = tmp_path / "s.json"
    _walk(session, [*case.walkthrough[:-1], "accuse 1200a"], db_path, capsys)

    report = _call(session, "--score", capsys=capsys)

    assert report.splitlines()[0] == "verdict: lost"
    assert "accused: Beth K. Moore" in report


def test_a_session_file_round_trips(tmp_path):
    path = tmp_path / "s.json"
    saved = play.Session(18, ["look", "east"], "/some/silo.db")

    saved.save(path)

    assert play.Session.load(path) == saved


def test_the_first_call_prints_the_opening_and_keeps_the_seed(
        tmp_path, db_path, capsys):
    session = tmp_path / "s.json"

    opening, _ = _walk(session, [], db_path, capsys)

    assert opening.startswith("Silo 18.")
    loaded = play.Session.load(session)
    assert (loaded.seed, loaded.commands) == (3, [])


def test_a_call_prints_only_the_new_screen(tmp_path, db_path, capsys):
    session = tmp_path / "s.json"
    opening, (first, second) = _walk(session, ["down", "up"], db_path, capsys)

    assert first.startswith("down")
    assert opening not in first
    assert first not in second
    assert play.Session.load(session).commands == ["down", "up"]


def test_a_curly_quote_command_is_typed_as_ascii(tmp_path, db_path, capsys):
    session = tmp_path / "s.json"
    _walk(session, ["knock o\u2019brien"], db_path, capsys)

    assert play.Session.load(session).commands == ["knock o'brien"]


def test_nothing_printed_names_the_culprit_unless_the_game_did(
        tmp_path, db_path, case, capsys):
    session = tmp_path / "s.json"
    opening, screens = _walk(session, case.walkthrough[:-1], db_path, capsys)
    world = cases.build_world(sqlite3.connect(db_path), case)
    game = detective.Game(world)

    # The independent game, typed the same commands: what a person would see.
    assert opening == game.screen()
    for command, printed in zip(case.walkthrough[:-1], screens, strict=True):
        assert printed == game.send(command)
    assert case.killer not in opening
    assert case.killer not in _help_text(capsys)


def _help_text(capsys):
    play.main(["--help-text"])
    return capsys.readouterr().out


def test_help_text_is_the_manual_and_opening_the_model_gets(capsys):
    text = _help_text(capsys)

    assert text == f"{detective.HELP}\n\n{detective.OPENING}\n"
