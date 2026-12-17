from pathlib import Path

import pytest

from agent_ledger import ClaimStatus, Ledger

# Skip only when the optional deepagents extra is not installed; CI installs it.
pytest.importorskip("deepagents")

from examples import deepagents_writer as example  # noqa: E402


def test_agent_write_commits_when_the_verifier_passes(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    ledger = Ledger(tmp_path / "task.db")
    result = example.write_task(ledger, workspace, "out/price.txt", "12.50")
    assert result.committed
    assert (workspace / "out" / "price.txt").read_text(encoding="utf-8") == "12.50"
    claims = ledger.get_many(result.claim_ids)
    assert [(c.key, c.status) for c in claims] == [("file", ClaimStatus.COMMITTED)]


def test_wrong_text_is_rolled_back_and_pre_existing_file_restored(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    (workspace / "out").mkdir(parents=True)
    (workspace / "out" / "price.txt").write_text("old", encoding="utf-8")
    ledger = Ledger(tmp_path / "task.db")
    plan = [("write_file", {"file_path": "/out/price.txt", "content": "wrong"})]
    result = example.write_task(ledger, workspace, "out/price.txt", "12.50", plan=plan)
    assert not result.committed
    assert (workspace / "out" / "price.txt").read_text(encoding="utf-8") == "old"
    claims = ledger.get_many(result.claim_ids)
    assert [c.status for c in claims] == [ClaimStatus.REJECTED]
