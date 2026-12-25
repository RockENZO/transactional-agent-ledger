"""Deterministic verifiers. A verifier sees the workspace and claims, never the builder's reasoning.

Every path is resolved before it is checked. A path that resolves outside the
workspace, including through a symbolic link, fails verification.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agent_ledger.ledger import Claim


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str


class Verifier(Protocol):
    def check(self, workspace: Path, claims: list[Claim]) -> Verdict: ...


def resolve_inside(workspace: Path, rel: str) -> Path | None:
    """Return the resolved path if it lies inside the workspace, else None."""
    root = workspace.resolve()
    candidate = (root / rel).resolve()
    return candidate if candidate.is_relative_to(root) else None


class FileExistsVerifier:
    """Passes when every relative path listed in the claim's value is a file inside the workspace.

    Each claim's value must be a list of path strings. Any other value fails verification:
    a bare string would otherwise be read character by character, so ``"ab"`` would pass
    whenever files ``a`` and ``b`` exist.
    """

    def check(self, workspace: Path, claims: list[Claim]) -> Verdict:
        for claim in claims:
            if not isinstance(claim.value, list) or not all(isinstance(rel, str) for rel in claim.value):
                return Verdict(False, f"claim {claim.key!r} must list paths as strings, got {claim.value!r}")
            for rel in claim.value:
                target = resolve_inside(workspace, rel)
                if target is None:
                    return Verdict(False, f"path escapes workspace: {rel}")
                if not target.is_file():
                    return Verdict(False, f"missing file: {rel}")
        return Verdict(True, "all files exist")


def _json_equal(a: object, b: object) -> bool:
    """Compare decoded JSON values without Python's bool/int coercion.

    ``True == 1`` and ``False == 0`` in Python, also inside lists and dicts, so a plain ``==``
    would accept ``{"done": true}`` when ``1`` is expected. Booleans only equal booleans here.
    Numbers still compare by value, so ``1`` equals ``1.0`` as it does in JSON.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list, tuple)) or isinstance(b, (dict, list, tuple)):
        return False
    return a == b


class JsonFieldVerifier:
    """Passes when a JSON file inside the workspace has the expected value at a top-level key.

    Booleans and numbers are not interchangeable: ``true`` does not match an expected ``1``.
    """

    def __init__(self, path: str, field: str, expected: object) -> None:
        self.path = path
        self.field = field
        self.expected = expected

    def check(self, workspace: Path, claims: list[Claim]) -> Verdict:
        target = resolve_inside(workspace, self.path)
        if target is None:
            return Verdict(False, f"path escapes workspace: {self.path}")
        if not target.is_file():
            return Verdict(False, f"missing file: {self.path}")
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return Verdict(False, f"invalid JSON in {self.path}: {exc.msg}")
        if not isinstance(data, dict) or self.field not in data:
            return Verdict(False, f"field {self.field!r} not found in {self.path}")
        if not _json_equal(data[self.field], self.expected):
            return Verdict(False, f"{self.field!r} is {data[self.field]!r}, expected {self.expected!r}")
        return Verdict(True, f"{self.field!r} matches")


def _unify_newlines(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


class ExpectedStateVerifier:
    """Passes when each path holds exactly the expected text, or is absent when the value is None.

    The text is compared as UTF-8 bytes, so line endings count: a file rewritten with CRLF does
    not match an expected LF text. Read a file that may use CRLF with ``newline=""`` (or decode
    its bytes) when pinning it, because ``Path.read_text`` turns CRLF into LF.
    """

    def __init__(self, expected: dict[str, str | None]) -> None:
        self.expected = expected

    def check(self, workspace: Path, claims: list[Claim]) -> Verdict:
        for rel, want in self.expected.items():
            target = resolve_inside(workspace, rel)
            if target is None:
                return Verdict(False, f"path escapes workspace: {rel}")
            if want is None:
                # Check the entry itself, not its target: a dangling symlink still exists.
                entry = workspace.resolve() / rel
                if entry.exists() or entry.is_symlink() or target.exists():
                    return Verdict(False, f"should be deleted: {rel}")
                continue
            if not target.is_file():
                return Verdict(False, f"missing file: {rel}")
            found = target.read_bytes()
            expected = want.encode("utf-8")
            if found != expected:
                same_text = _unify_newlines(found) == _unify_newlines(expected)
                detail = " (only the line endings differ)" if same_text else ""
                return Verdict(False, f"wrong content: {rel}{detail}")
        return Verdict(True, "expected state reached")


class AllOf:
    """Passes when every verifier passes. Stops at the first failure and reports its reason."""

    def __init__(self, *verifiers: Verifier) -> None:
        if not verifiers:
            raise ValueError("AllOf needs at least one verifier")
        self.verifiers = verifiers

    def check(self, workspace: Path, claims: list[Claim]) -> Verdict:
        reasons = []
        for verifier in self.verifiers:
            verdict = verifier.check(workspace, claims)
            if not verdict.ok:
                return verdict
            reasons.append(verdict.reason)
        return Verdict(True, "; ".join(reasons))


class CommandVerifier:
    """Passes when a command, run with the workspace as its working directory, exits as expected.

    This is what lets the ledger gate a coding agent: the command is usually the project's
    test suite, for example ``["python", "-m", "pytest", "-q"]``. The command is an argument
    list and is not run through a shell.

    The failure reason ends with the tail of the command's combined output, so it can be
    handed back to the agent as the reason a claim was rejected.

    Limits:
    - The command is not sandboxed. It runs with the caller's privileges and can reach
      anything they can; only changes inside the workspace are rolled back on failure.
    - Files the command writes into the workspace (caches, bytecode) are kept when the
      step commits. ``PYTHONDONTWRITEBYTECODE=1`` is set by default to limit this.
    - A verifier only checks what the command checks. An agent that can edit the tests can
      make them pass trivially; combine this with ``ExpectedStateVerifier`` (via ``AllOf``)
      to pin the test files.
    - When the command exits, on timeout, and on interruption (for example Ctrl-C), the
      command's process group is killed (POSIX), so a background child it left behind cannot
      write into the workspace after the verdict. Elsewhere only the direct child is killed.
      Where ``os.waitid`` is missing (macOS) the group is killed after the child is reaped,
      which leaves a vanishingly small window for process-id reuse.
    - Output is spooled to a temporary file and only its tail is read, so memory stays bounded;
      disk use while the command runs is not.
    """

    def __init__(
        self,
        argv: Sequence[str],
        *,
        timeout: float = 120.0,
        expected_returncode: int = 0,
        max_output_chars: int = 4000,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not argv:
            raise ValueError("argv must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.argv = list(argv)
        self.timeout = timeout
        self.expected_returncode = expected_returncode
        self.max_output_chars = max_output_chars
        self.env = {"PYTHONDONTWRITEBYTECODE": "1", **(env or {})}

    def check(self, workspace: Path, claims: list[Claim]) -> Verdict:
        label = " ".join(self.argv)
        # Output goes to a temporary file, not a pipe, so a noisy command cannot fill this
        # process's memory; only the tail is read back.
        with tempfile.TemporaryFile() as sink:
            try:
                process = subprocess.Popen(
                    self.argv,
                    cwd=workspace,
                    env={**os.environ, **self.env},
                    stdin=subprocess.DEVNULL,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    start_new_session=(os.name == "posix"),
                )
            except FileNotFoundError:
                return Verdict(False, f"command not found: {self.argv[0]}")
            except OSError as exc:
                return Verdict(False, f"could not run {label!r}: {exc}")
            try:
                self._wait_then_stop_descendants(process)
            except subprocess.TimeoutExpired:
                self._stop(process)
                return Verdict(False, f"{label!r} timed out after {self.timeout:g}s\n{self._tail(sink)}".rstrip())
            except BaseException:
                # An interruption (Ctrl-C, cancellation) must not leave the command running:
                # the caller is about to roll the workspace back and the command could still write to it.
                self._stop(process)
                raise
            if process.returncode == self.expected_returncode:
                return Verdict(True, f"{label!r} exited {process.returncode}")
            return Verdict(
                False,
                f"{label!r} exited {process.returncode}, expected {self.expected_returncode}\n{self._tail(sink)}".rstrip(),
            )

    def _wait_then_stop_descendants(self, process: subprocess.Popen) -> None:
        """Wait for the command to exit, then kill anything it left running in its process group.

        A command can start a background child and exit; that child could still write into the
        workspace after the verdict, racing a rollback or a commit. Where ``os.waitid`` is
        available the direct child is waited for without reaping it, so its process-group id
        cannot be reused before the group is killed.
        """
        deadline = time.monotonic() + self.timeout
        if os.name == "posix" and hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
            while os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(self.argv, self.timeout)
                time.sleep(0.01)
        else:
            process.wait(timeout=self.timeout)
        self._kill_group(process)
        process.wait()

    @staticmethod
    def _kill_group(process: subprocess.Popen) -> None:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            # ESRCH on Linux. macOS answers EPERM when the only member of the group is the
            # finished, not yet reaped command itself, so nothing is left to stop.
            pass

    def _tail(self, sink) -> str:
        """Last ``max_output_chars`` characters of the captured output."""
        size = sink.seek(0, os.SEEK_END)
        window = self.max_output_chars * 4  # four bytes is the widest UTF-8 character
        sink.seek(max(0, size - window))
        text = sink.read().decode("utf-8", errors="replace").strip()
        if size > window or len(text) > self.max_output_chars:
            return "[...]\n" + text[-self.max_output_chars:]
        return text

    @staticmethod
    def _stop(process: subprocess.Popen) -> None:
        """Kill the command's process group (POSIX) and reap the direct child."""
        CommandVerifier._kill_group(process)
        if os.name != "posix":
            process.kill()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _canon(value: object) -> str:
    """Type-aware form for comparing JSON values. Python's == treats True as 1 and False as 0."""
    return json.dumps(value, sort_keys=True, allow_nan=False)


class CassetteVerifier:
    """Passes when the step's tool-call claims match a recorded cassette, in order.

    The cassette is a JSON list of ``{"name", "arguments", ...}`` objects, the format written by
    ``trajectory_replay.save``. Only ``name`` and ``arguments`` are compared, and ``call_id`` when
    both the cassette and the claim provide one. Results are not compared here.

    Each tool-call claim has key ``tool_call`` and value ``{"name": ..., "arguments": {...}}``.
    The verifier fails when the claims differ from the cassette in count, order, name or arguments.

    The cassette is loaded when the verifier is created, not at check time, so an agent
    cannot change it during the step. Keep the cassette file outside the workspace.
    """

    KEY = "tool_call"

    def __init__(self, cassette_path: str | Path) -> None:
        data = json.loads(Path(cassette_path).read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("cassette must be a JSON list of tool calls")
        self._expected = [self._normalize(item) for item in data]

    @staticmethod
    def _normalize(item: object) -> tuple[str, object, str | None]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ValueError(f"cassette item is not a tool call: {item!r}")
        call_id = item.get("call_id")
        return item["name"], item.get("arguments", {}), call_id if isinstance(call_id, str) else None

    def check(self, workspace: Path, claims: list[Claim]) -> Verdict:
        observed = [c for c in claims if c.key == self.KEY]
        if len(observed) != len(self._expected):
            return Verdict(
                False,
                f"expected {len(self._expected)} tool calls, got {len(observed)}",
            )
        for index, (claim, (name, arguments, call_id)) in enumerate(zip(observed, self._expected)):
            value = claim.value if isinstance(claim.value, dict) else {}
            if value.get("name") != name or _canon(value.get("arguments")) != _canon(arguments):
                return Verdict(
                    False,
                    f"call {index}: expected {name}{arguments}, "
                    f"got {value.get('name')}{value.get('arguments')}",
                )
            got_id = claim.provenance.get("call_id") if isinstance(claim.provenance, dict) else None
            if call_id is not None and got_id is not None and got_id != call_id:
                return Verdict(False, f"call {index}: call_id {got_id!r}, expected {call_id!r}")
        return Verdict(True, f"{len(observed)} tool calls match cassette")
