"""Cases where a step used to be accepted, or a snapshot lost from view, without a word."""

from pathlib import Path

import pytest

import agent_ledger.transaction as transaction
from agent_ledger import ExpectedStateVerifier, FileExistsVerifier, Ledger, run_step


@pytest.mark.parametrize("found", [b"a\r\nb\r\n", b"a\rb\r"])
def test_changed_line_endings_are_not_the_expected_state(tmp_path: Path, found: bytes) -> None:
    (tmp_path / "run.sh").write_bytes(found)
    verdict = ExpectedStateVerifier({"run.sh": "a\nb\n"}).check(tmp_path, [])
    assert not verdict.ok
    assert verdict.reason == "wrong content: run.sh (only the line endings differ)"


def test_a_crlf_file_can_be_pinned(tmp_path: Path) -> None:
    (tmp_path / "a.bat").write_bytes(b"echo hi\r\n")
    assert ExpectedStateVerifier({"a.bat": "echo hi\r\n"}).check(tmp_path, []).ok


def test_other_wrong_content_does_not_mention_line_endings(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"other \xff\r\n")
    verdict = ExpectedStateVerifier({"a.txt": "text\n"}).check(tmp_path, [])
    assert verdict.reason == "wrong content: a.txt"


def test_step_without_a_claim_for_a_verify_key_is_rolled_back(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    def step(w: Path):
        (w / "junk.txt").write_text("x")
        return [("files", ["never_written.txt"], {})]

    ledger = Ledger()
    result = run_step(ledger, ws, step, FileExistsVerifier(), verify_keys=["file"])

    assert not result.committed
    assert result.verdict.reason == "step made no claim for: file"
    assert not (ws / "junk.txt").exists()
    assert not ledger.is_done("files")


def test_verify_keys_still_limits_what_the_verifier_sees(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    def step(w: Path):
        (w / "a.txt").write_text("x")
        return [("files", ["a.txt"], {}), ("note", "not a path list", {})]

    assert run_step(Ledger(), ws, step, FileExistsVerifier(), verify_keys=["files"]).committed


def test_failed_restore_says_where_the_snapshot_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "work.txt").write_text("before")
    real_copytree = transaction.shutil.copytree

    def copytree(src, dst, **kwargs):
        if Path(dst) == ws:
            raise OSError("No space left on device")
        return real_copytree(src, dst, **kwargs)

    monkeypatch.setattr(transaction.tempfile, "mkdtemp", lambda **kw: str(tmp_path / "snap"))
    (tmp_path / "snap").mkdir()
    monkeypatch.setattr(transaction.shutil, "copytree", copytree)

    with pytest.raises(OSError, match="No space left") as caught:
        run_step(Ledger(), ws, lambda w: [("files", ["missing"], {})], FileExistsVerifier())

    snapshot = tmp_path / "snap" / "ws"
    assert (snapshot / "work.txt").read_text() == "before"
    assert any(str(snapshot) in note for note in caught.value.__notes__)
