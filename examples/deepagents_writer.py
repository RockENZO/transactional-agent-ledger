"""A Deep Agents run whose file writes are ledger transactions.

The agent is built with ``deepagents.create_deep_agent`` over a ``FilesystemBackend`` rooted at the
workspace. Each task runs as one ``run_step``: the files the agent wrote become claims, and the
step commits only if the verifier confirms the expected text is on disk. Otherwise the workspace is
restored from the snapshot taken before the step.

A scripted chat model stands in for the LLM, so the example is offline and needs no API key.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_ledger import AllOf, ExpectedStateVerifier, FileExistsVerifier, Ledger, StepResult, run_step


class ScriptedChatModel(BaseChatModel):
    """Requests the planned tool calls one per turn, then gives a final answer."""

    plan: list[tuple[str, dict[str, Any]]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if self.plan:
            name, arguments = self.plan.pop(0)
            message = AIMessage(content="", tool_calls=[
                {"name": name, "args": arguments, "id": f"call_{len(messages)}"},
            ])
        else:
            message = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=message)])


def build_agent(workspace: Path, plan: list[tuple[str, dict[str, Any]]]):
    from deepagents import create_deep_agent
    from deepagents.backends import FilesystemBackend

    return create_deep_agent(
        model=ScriptedChatModel(plan=list(plan)),
        backend=FilesystemBackend(root_dir=workspace, virtual_mode=True),
        system_prompt="Write the requested file.",
    )


def write_task(ledger: Ledger, workspace: Path, path: str, text: str,
               plan: list[tuple[str, dict[str, Any]]] | None = None) -> StepResult:
    """Run one Deep Agents write as a ledger transaction.

    ``plan`` defaults to a single ``write_file`` call that writes ``text`` to ``path``.
    """
    if plan is None:
        plan = [("write_file", {"file_path": f"/{path}", "content": text})]

    def step(ws: Path):
        agent = build_agent(ws, plan)
        state = agent.invoke({"messages": [{"role": "user", "content": f"write {path}"}]})
        written: list[str] = []
        for message in state["messages"]:
            for call in getattr(message, "tool_calls", None) or []:
                if call["name"] == "write_file":
                    written.append(str(call["args"]["file_path"]).lstrip("/"))
        return [("file", written, {"tool": "write_file"})]

    check = AllOf(FileExistsVerifier(), ExpectedStateVerifier({path: text}))
    return run_step(ledger, workspace, step, check)


if __name__ == "__main__":
    import sys
    import tempfile

    workspace = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
    workspace.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(workspace.parent / "ledger.db")
    result = write_task(ledger, workspace, "out/price.txt", "12.50")
    print("committed" if result.committed else f"rejected: {result.verdict.reason}")
