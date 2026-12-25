"""Run one agent step as a transaction on a workspace directory.

Flow: snapshot the workspace (symlinks preserved), run the step, record its
claims as pending, ask a verifier. On pass, claims are committed. On fail, or
if the step raises, the workspace is restored and claims are rejected. An
interruption (KeyboardInterrupt, SystemExit) also restores the workspace and
rejects the step's claims before it propagates, so no claim is left pending.
The snapshot is removed only after a successful restore; if a restore fails, the
error carries a note saying where the snapshot is.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from agent_ledger.ledger import ClaimStatus, Ledger
from agent_ledger.verifier import Verdict, Verifier

# A step receives the workspace and returns (claim_key, value, provenance) tuples.
StepFn = Callable[[Path], list[tuple[str, Any, dict[str, Any]]]]


@dataclass(frozen=True)
class StepResult:
    committed: bool
    verdict: Verdict
    claim_ids: list[int]


def _force_rmtree(root: Path) -> None:
    """Remove a directory tree, granting the owner write access to read-only directories in it.

    A plain rmtree stops at the first read-only directory (an extracted tarball, a Go module
    cache) after it has already deleted part of the tree. Permissions are only changed on
    directories inside root, which are about to be removed anyway.
    """
    top = os.path.abspath(root)

    def retry(func, path, exc):
        exc = exc[1] if isinstance(exc, tuple) else exc  # onerror passes exc_info
        if isinstance(exc, FileNotFoundError):
            return
        parent = os.path.dirname(path)
        if not isinstance(exc, PermissionError) or os.path.abspath(path) == top:
            raise exc
        os.chmod(parent, stat.S_IMODE(os.lstat(parent).st_mode) | stat.S_IRWXU)
        if os.path.isdir(path) and not os.path.islink(path):
            os.chmod(path, stat.S_IMODE(os.lstat(path).st_mode) | stat.S_IRWXU)
            _rmtree(path)
        else:
            func(path)

    def _rmtree(path):
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=retry)
        else:
            shutil.rmtree(path, onerror=retry)

    _rmtree(root)


def _restore(workspace: Path, snapshot: Path) -> None:
    try:
        if workspace.is_symlink() or workspace.is_file():
            workspace.unlink()
        elif workspace.exists():
            _force_rmtree(workspace)
        shutil.copytree(snapshot, workspace, symlinks=True)
    except BaseException as exc:
        # The workspace may be partly deleted by now, so the snapshot is the only full copy.
        exc.add_note(f"workspace not restored; its state before the step is kept in {snapshot}")
        raise


def _check_outside(ledger: Ledger, workspace: Path) -> None:
    """Refuse setups where the snapshot or the ledger would live inside the workspace."""
    if ledger.path != ":memory:" and Path(ledger.path).is_relative_to(workspace):
        raise ValueError(f"ledger database must live outside the workspace: {ledger.path}")
    tmp = Path(tempfile.gettempdir()).resolve()
    if tmp.is_relative_to(workspace):
        raise ValueError(f"temporary directory must live outside the workspace: {tmp}")


def run_step(
    ledger: Ledger,
    workspace: Path,
    step: StepFn,
    verifier: Verifier,
    verify_keys: list[str] | None = None,
) -> StepResult:
    """Run step on workspace; commit only if verifier passes, otherwise roll back.

    verify_keys limits which claim keys the verifier receives; None means all
    claims produced by this step. A listed key that the step did not claim fails
    the step: the verifier would otherwise pass without the evidence it was asked for.
    """
    workspace = workspace.resolve()
    workspace_root = workspace
    _check_outside(ledger, workspace)

    snapshot_root = Path(tempfile.mkdtemp(prefix="ledger-snap-"))
    snapshot = snapshot_root / "ws"
    try:
        shutil.copytree(workspace, snapshot, symlinks=True)
    except BaseException:
        shutil.rmtree(snapshot_root, ignore_errors=True)
        raise
    restored = False
    committed = False
    ids: list[int] = []
    try:
        try:
            produced = step(workspace)
            ids = ledger.add_claims(produced)
        except Exception as exc:
            verdict = Verdict(False, f"step error: {exc}")
        else:
            if workspace.is_symlink() or workspace.resolve() != workspace_root:
                # The step replaced the workspace root; containment no longer holds.
                verdict = Verdict(False, "workspace root was replaced")
            else:
                claims = ledger.get_many(ids)
                unclaimed = sorted(set(verify_keys or ()) - {c.key for c in claims})
                if unclaimed:
                    verdict = Verdict(False, f"step made no claim for: {', '.join(unclaimed)}")
                else:
                    scoped = [c for c in claims if verify_keys is None or c.key in verify_keys]
                    try:
                        verdict = verifier.check(workspace, scoped)
                    except Exception as exc:  # a crashing verifier is a failed verification
                        verdict = Verdict(False, f"verifier error: {exc}")

        if verdict.ok:
            ledger.finalize(ids, ClaimStatus.COMMITTED, verdict.reason)
            committed = True
            return StepResult(True, verdict, ids)

        _restore(workspace, snapshot)
        restored = True
        ledger.finalize(ids, ClaimStatus.REJECTED, verdict.reason)
        return StepResult(False, verdict, ids)
    except BaseException as exc:
        # Interrupted or failed mid-flight: roll back before propagating.
        if not restored:
            _restore(workspace, snapshot)
            restored = True
        if not committed:
            try:
                ledger.finalize(ids, ClaimStatus.REJECTED, f"step aborted: {type(exc).__name__}")
            except Exception:
                pass  # the interruption is the error to report; the claims stay pending
        raise
    finally:
        if restored or committed:
            try:
                _force_rmtree(snapshot_root)
            except OSError:
                pass  # a leftover snapshot must not turn a finished step into an error
