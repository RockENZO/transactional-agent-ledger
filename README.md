# transactional-agent-ledger

Status: early (0.1), the API may still change. It is used as the optional completion gate (`--verify`) of [Odyssey](https://github.com/RockENZO/odyssey).

A tool-using agent should not decide on its own that a task is done. This library keeps task claims in a ledger outside the model's context. Each agent step runs as a transaction on a workspace directory:

1. Snapshot the workspace.
2. Run the step, which returns claims with provenance (for example, the tool call that produced the evidence).
3. A deterministic verifier checks the workspace. It sees the artifacts, not the builder's reasoning.
4. Pass: claims are committed. Fail: the workspace is restored and the claims are rejected with the verifier's reason. If the step is interrupted (Ctrl-C, `SystemExit`) the workspace is restored and its claims are rejected before the interruption propagates.

Only committed claims count as done. The ledger is SQLite, so it can be inspected and replayed.

## Usage

```python
from pathlib import Path
from agent_ledger import Ledger, FileExistsVerifier, run_step

ledger = Ledger("task.db")

def step(ws: Path):
    (ws / "report.txt").write_text("done")
    return [("files", ["report.txt"], {"tool_call": "write_1"})]

result = run_step(ledger, Path("workspace"), step, FileExistsVerifier())
print(result.committed, result.verdict.reason)
```

`FileExistsVerifier` expects each claim's value to be a list of relative path strings. Any other value, including a bare string, fails verification.

`JsonFieldVerifier(path, field, expected)` passes when a JSON file in the workspace has `expected` at a top-level key. Booleans and numbers are not interchangeable: `true` does not match an expected `1`, also inside lists and objects.

`ExpectedStateVerifier({path: text})` compares files byte for byte, so line endings count. When pinning a file that may use CRLF, take its text from `path.read_bytes().decode("utf-8")`: `read_text()` turns CRLF into LF.

`run_step(..., verify_keys=[...])` hands the verifier only the claims with those keys. If the step made no claim for one of them, it is rolled back.

## LangGraph agent with checkpointed ledger steps

`examples/langgraph_agent.py` runs each planned action as a `run_step` transaction inside a LangGraph graph. A failed verification rolls the workspace back and the node retries, up to a limit. LangGraph's SQLite checkpointer saves state after each node, so a run stopped midway resumes with the same `thread_id`. No model is called: the plan is a fixed list, so the example runs without an API key.

```bash
pip install -e ".[dev,langgraph]"
PYTHONPATH=src python -m pytest -q tests/test_langgraph_agent.py
```

## LangGraph supervisor with a writer and a reviewer

`examples/langgraph_supervisor.py` is a LangGraph graph with a routing function that sends work between two workers. The writer's write is a ledger transaction. A failed verification rolls back and is recorded, and the writer tries its next draft, up to a limit. Once a write is committed, the reviewer reads the file back and checks it. The routing rule is fixed, so the example runs offline. A real supervisor would make the same decision with an LLM.

```bash
pip install -e ".[dev,langgraph]"
PYTHONPATH=src python -m pytest -q tests/test_langgraph_supervisor.py
```

## CrewAI crew with ledger-guarded writes

`examples/crewai_agents.py` runs a two-agent CrewAI crew. The writer's `write_file` tool runs each write through `run_step`, so a write is committed only if its verifier passes. A rejected write is rolled back and returned to the agent as the tool result, so the agent can retry. A path that escapes the workspace is rejected the same way.

The model is a scripted `BaseLLM` that replays fixed ReAct responses, so the example runs offline. It does not call a real model. Tool writes are serialized with a lock, because CrewAI runs tools on worker threads. `Ledger` is created with `check_same_thread=False` for the same reason. Callers must still not use one ledger from two threads at once.

```bash
pip install -e ".[dev,crewai]"
PYTHONPATH=src python -m pytest -q tests/test_crewai_agents.py
```

## Deep Agents with ledger-guarded file writes

`examples/deepagents_writer.py` builds an agent with `deepagents.create_deep_agent` over a `FilesystemBackend` rooted at the workspace. Each task runs as one `run_step`: the files the agent wrote become claims, and the step commits only if the expected text is on disk. Otherwise the workspace is restored, including any file that existed before. A scripted chat model replaces the LLM, so the run is offline and needs no API key. `tests/test_deepagents_writer.py` covers a committed write and a rolled-back write that restores the old file.

```bash
pip install -e ".[dev,deepagents]"
PYTHONPATH=src:. python -m pytest -q tests/test_deepagents_writer.py
```

## Gating on a recorded tool trajectory

`CassetteVerifier` passes a step only when its tool-call claims match a recorded cassette, in order, by name and arguments. Use a claim with key `tool_call`, value `{"name", "arguments"}`, and optional provenance `call_id`. The cassette is the JSON list written by `trajectory_replay.save`. It is read when the verifier is created, so keep it outside the workspace. Results are not compared.

```python
from agent_ledger import CassetteVerifier
verifier = CassetteVerifier("cassettes/task-01.json")
```

## Gating a coding agent on its tests

```python
import sys
from pathlib import Path
from agent_ledger import AllOf, CommandVerifier, ExpectedStateVerifier, Ledger, run_step

verifier = AllOf(
    CommandVerifier([sys.executable, "-m", "pytest", "-q"], timeout=300),
    ExpectedStateVerifier({"tests/test_calc.py": TEST_FILE_TEXT}),  # the agent may not rewrite the tests
)
result = run_step(Ledger("task.db"), Path("workspace"), step, verifier)
if not result.committed:
    print(result.verdict.reason)  # the command's exit code and the tail of its output
```

A failing command restores the workspace and rejects the step's claims; the reason ends with the
command's output, so it can be given back to the agent. The command is not sandboxed: only
changes inside the workspace are rolled back, not network calls or files elsewhere. A verifier
only checks what its command checks, which is why the example also pins the test file.

## Scope

- Included: ledger, snapshot/restore transactions, file-existence, JSON-field and expected-state verifiers, `CommandVerifier` (run a command such as the test suite), `AllOf`, tests.
- Also included: a 20-task file-operations set with a scripted harness self-test ([benchmarks/file_ops](benchmarks/file_ops/README.md)). It runs no language model, so it shows that the ledger commits correct work and rejects false completions, not how often a model succeeds.
- Not included: model calls, a builder agent, model-based verifiers.
- Snapshots copy the whole workspace. That is fine for small task sets, not for large trees.

## Tests

```
pip install -e ".[dev]"
pytest
```

## License

MIT.
