import json
import os
import tempfile
from pathlib import Path

import pytest

from agent_ledger import (
    ClaimStatus,
    FileExistsVerifier,
    JsonFieldVerifier,
    Ledger,
    run_step,
)


def _write(ws: Path, rel: str, text: str) -> None:
    p = ws / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_passing_step_commits_claims_and_keeps_changes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ledger = Ledger()

    def step(w: Path):
        _write(w, "report.txt", "done")
        return [("files", ["report.txt"], {"tool_call": "write_1"})]

    result = run_step(ledger, ws, step, FileExistsVerifier())

    assert result.committed
    assert (ws / "report.txt").read_text() == "done"
    assert ledger.is_done("files")
    assert ledger.committed("files")[0].provenance == {"tool_call": "write_1"}


def test_failing_verifier_rolls_back_and_rejects(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _write(ws, "keep.txt", "before")
    ledger = Ledger()

    def step(w: Path):
        _write(w, "keep.txt", "after")
        return [("files", ["missing.txt"], {"tool_call": "write_2"})]

    result = run_step(ledger, ws, step, FileExistsVerifier())

    assert not result.committed
    assert "missing file" in result.verdict.reason
    assert (ws / "keep.txt").read_text() == "before"
    assert not ledger.is_done("files")
    assert ledger.rejected_count() == 1


def test_step_crash_rolls_back(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _write(ws, "a.txt", "x")
    ledger = Ledger()

    def step(w: Path):
        _write(w, "a.txt", "changed")
        raise RuntimeError("tool failed")

    result = run_step(ledger, ws, step, FileExistsVerifier())

    assert not result.committed
    assert "step error" in result.verdict.reason
    assert (ws / "a.txt").read_text() == "x"


def test_crashing_verifier_counts_as_failure(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ledger = Ledger()

    class Broken:
        def check(self, workspace, claims):
            raise ValueError("boom")

    result = run_step(ledger, ws, lambda w: [("k", 1, {})], Broken())

    assert not result.committed
    assert "verifier error" in result.verdict.reason


def test_json_field_verifier(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ledger = Ledger()

    def step(w: Path):
        _write(w, "cfg.json", '{"status": "draft"}')
        return [("config", "status", {"tool_call": "write_3"})]

    result = run_step(ledger, ws, step, JsonFieldVerifier("cfg.json", "status", "final"))

    assert not result.committed
    assert "expected 'final'" in result.verdict.reason
    assert not (ws / "cfg.json").exists()


def test_file_claim_escaping_workspace_is_rejected(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("host file")
    ledger = Ledger()

    result = run_step(
        ledger, ws,
        lambda w: [("files", ["../outside.txt"], {})],
        FileExistsVerifier(),
    )

    assert not result.committed
    assert "escapes workspace" in result.verdict.reason


def test_symlink_escaping_workspace_is_rejected(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("host file")
    os.symlink(outside, ws / "link.txt")
    ledger = Ledger()

    result = run_step(
        ledger, ws,
        lambda w: [("files", ["link.txt"], {})],
        FileExistsVerifier(),
    )

    assert not result.committed
    assert "escapes workspace" in result.verdict.reason


def test_symlinks_survive_rollback(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "target.txt").write_text("t")
    os.symlink("target.txt", ws / "link.txt")
    os.symlink("does-not-exist", ws / "dangling")
    ledger = Ledger()

    def step(w: Path):
        (w / "new.txt").write_text("x")
        return [("files", ["new.txt"], {})]

    result = run_step(ledger, ws, step, JsonFieldVerifier("missing.json", "k", 1))

    assert not result.committed
    assert os.path.islink(ws / "link.txt")
    assert os.readlink(ws / "link.txt") == "target.txt"
    assert os.path.islink(ws / "dangling")
    assert not (ws / "new.txt").exists()


def test_step_deleting_workspace_is_restored(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _write(ws, "keep.txt", "precious")
    ledger = Ledger()

    def step(w: Path):
        import shutil
        shutil.rmtree(w)
        raise RuntimeError("after deleting")

    result = run_step(ledger, ws, step, FileExistsVerifier())

    assert not result.committed
    assert (ws / "keep.txt").read_text() == "precious"


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit])
def test_keyboard_interrupt_restores_and_propagates(tmp_path: Path, interruption) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _write(ws, "a.txt", "before")
    ledger = Ledger()

    def step(w: Path):
        _write(w, "a.txt", "half-done")
        raise interruption

    with pytest.raises(interruption):
        run_step(ledger, ws, step, FileExistsVerifier())

    assert (ws / "a.txt").read_text() == "before"


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit])
def test_interrupted_verification_rejects_pending_claims(tmp_path: Path, interruption) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _write(ws, "a.txt", "before")
    ledger = Ledger()

    class Interrupted:
        def check(self, workspace, claims):
            raise interruption

    def step(w: Path):
        _write(w, "a.txt", "after")
        return [("files", ["a.txt"], {})]

    with pytest.raises(interruption):
        run_step(ledger, ws, step, Interrupted())

    assert (ws / "a.txt").read_text() == "before"
    claim = ledger.get(1)
    assert claim.status is ClaimStatus.REJECTED
    assert claim.reason == f"step aborted: {interruption.__name__}"


def test_ledger_inside_workspace_is_refused(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ledger = Ledger(ws / "task.db")

    with pytest.raises(ValueError, match="outside the workspace"):
        run_step(ledger, ws, lambda w: [], FileExistsVerifier())
    ledger.close()


def test_success_removes_snapshot(tmp_path, monkeypatch):
    import agent_ledger.transaction as transaction
    snapshot_root = tmp_path / "snapshot"
    snapshot_root.mkdir()
    monkeypatch.setattr(transaction.tempfile, "mkdtemp", lambda **kw: str(snapshot_root))
    ws = tmp_path / "ws"
    ws.mkdir()
    result = run_step(Ledger(), ws, lambda w: [], FileExistsVerifier())
    assert result.committed
    assert not snapshot_root.exists()


def test_finalize_failure_is_atomic_and_restores_workspace(tmp_path):
    import sqlite3
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "keep").write_text("before")
    ledger = Ledger()
    ledger._db.execute("CREATE TRIGGER fail_second BEFORE UPDATE ON claims WHEN NEW.id = 2 AND NEW.status = 'committed' BEGIN SELECT RAISE(ABORT, 'injected update failure'); END")
    def step(w):
        (w / "keep").write_text("after")
        return [("one", ["keep"], {}), ("two", ["keep"], {})]
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        run_step(ledger, ws, step, FileExistsVerifier())
    assert (ws / "keep").read_text() == "before"
    assert not ledger.committed()
    assert {c.status for c in ledger.get_many([1, 2])} == {ClaimStatus.REJECTED}
    ledger.close()


@pytest.mark.parametrize("value", ["ab", None, {"ab": 1}, ["a", 1]])
def test_file_claim_must_be_a_list_of_paths(tmp_path: Path, value) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _write(ws, "a", "x")
    _write(ws, "b", "y")
    ledger = Ledger()

    result = run_step(ledger, ws, lambda w: [("files", value, {})], FileExistsVerifier())

    assert not result.committed
    assert "must list paths as strings" in result.verdict.reason
    assert not ledger.committed()


def test_workspace_root_replaced_by_symlink_is_rejected(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    _write(ws, "keep.txt", "precious")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "host.txt").write_text("host")
    ledger = Ledger()

    def step(w: Path):
        import shutil
        shutil.rmtree(w)
        os.symlink(outside, w)
        return [("files", ["host.txt"], {})]

    result = run_step(ledger, ws, step, FileExistsVerifier())

    assert not result.committed
    assert "workspace root was replaced" in result.verdict.reason
    assert not ws.is_symlink()
    assert (ws / "keep.txt").read_text() == "precious"


def test_tmpdir_inside_workspace_is_refused(tmp_path: Path, monkeypatch) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(ws))
    with pytest.raises(ValueError, match="temporary directory"):
        run_step(Ledger(), ws, lambda w: [], FileExistsVerifier())
    assert not any(p.name.startswith("ledger-snap-") for p in ws.iterdir())


def test_relative_ledger_path_is_anchored_at_open(tmp_path: Path, monkeypatch) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    ledger = Ledger("task.db")
    monkeypatch.chdir(tmp_path)
    try:
        with pytest.raises(ValueError, match="outside the workspace"):
            run_step(ledger, ws, lambda w: [], FileExistsVerifier())
    finally:
        ledger.close()


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        (True, 1),
        (0, False),
        ([1, 0], [True, False]),
        ({"ok": 1}, {"ok": True}),
        ([1, 2], [1, 2, 3]),
        ("1", 1),
    ],
)
def test_json_field_verifier_does_not_coerce_bools(tmp_path: Path, stored, expected) -> None:
    _write(tmp_path, "r.json", json.dumps({"k": stored}))

    verdict = JsonFieldVerifier("r.json", "k", expected).check(tmp_path, [])

    assert not verdict.ok


@pytest.mark.parametrize(
    ("stored", "expected"),
    [(True, True), (1.0, 1), ([False, {"n": 2}], [False, {"n": 2}]), (None, None)],
)
def test_json_field_verifier_accepts_equal_json(tmp_path: Path, stored, expected) -> None:
    _write(tmp_path, "r.json", json.dumps({"k": stored}))

    assert JsonFieldVerifier("r.json", "k", expected).check(tmp_path, []).ok


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs a non-root POSIX user: root ignores directory permissions",
)
def test_rollback_restores_workspace_with_read_only_directory(tmp_path: Path, monkeypatch) -> None:
    # A read-only directory (an extracted tarball, a Go module cache) must not stop a rollback.
    # Without forcing, the restore deleted part of the workspace and then raised PermissionError.
    snaps = tmp_path / "tmp"
    snaps.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(snaps))
    ws = tmp_path / "ws"
    _write(ws, "app.py", "old\n")
    _write(ws, "vendor/lib.py", "x = 1\n")
    (ws / "vendor").chmod(0o555)
    ledger = Ledger()

    def step(w: Path):
        _write(w, "app.py", "broken\n")
        return [("files", ["missing.txt"], {})]

    try:
        result = run_step(ledger, ws, step, FileExistsVerifier())

        assert not result.committed
        assert (ws / "app.py").read_text() == "old\n"
        assert (ws / "vendor" / "lib.py").read_text() == "x = 1\n"
        assert (ws / "vendor").stat().st_mode & 0o777 == 0o555  # the mode is restored too
        assert ledger.rejected_count() == 1
        assert list(snaps.iterdir()) == []  # the snapshot is removed, not leaked
    finally:
        for d in (ws / "vendor", *snaps.glob("*/ws/vendor")):
            if d.exists():
                d.chmod(0o755)
