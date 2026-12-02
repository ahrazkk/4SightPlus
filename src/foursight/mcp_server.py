"""MCP server: lets an AI agent investigate 4Sight session logs with cited evidence.

Run by an MCP client (Claude Code reads .mcp.json in the repo root):

    uv run --extra ai foursight-mcp

Then ask the agent things like "why did it buzz at 14 s in the latest session?" or
"how often did it speak, and was the 2 s rule ever broken?". Every tool answer
carries JSONL line numbers so the agent can quote evidence instead of guessing.
The logs contain decisions and timings only, never images.
"""

from __future__ import annotations

from typing import Any

from mcp.server import MCPServer

from foursight.app import loganalysis
from foursight.app.report import build_report

server = MCPServer(
    name="foursight-logs",
    instructions=(
        "Tools for investigating 4Sight assistive-glasses session logs in ./runs. "
        "Start with list_sessions, then use explain(session, at_s) to answer 'why did it "
        "buzz / speak at time T'. Quote the 'evidence' line numbers in your answer. "
        "Times are seconds since the session started. Data from a simulated MCU or camera "
        "is labelled; never present simulated numbers as real measurements."
    ),
)


@server.tool()
def list_sessions() -> list[dict[str, Any]]:
    """List recorded sessions, newest first, with mode, data sources and cue counts."""
    return loganalysis.list_sessions()


@server.tool()
def session_report(session: str) -> str:
    """Latency and cue metrics for one session as markdown, each row labelled by source."""
    return build_report(loganalysis.resolve(session))


@server.tool()
def cues(
    session: str, start_s: float | None = None, end_s: float | None = None, kind: str | None = None
) -> list[dict[str, Any]]:
    """Every cue (speech, earcon, haptic) with time, rule and log line. Filter by time/kind."""
    return loganalysis.cues(session, start_s, end_s, kind)


@server.tool()
def explain(session: str, at_s: float, window_s: float = 1.0) -> dict[str, Any]:
    """Why the system did what it did around a moment: cues, hazards, sensor inputs, evidence."""
    return loganalysis.explain(session, at_s, window_s)


@server.tool()
def fault_timeline(session: str) -> list[dict[str, Any]]:
    """When each fault (link lost, range fault, camera fault, restart) started and ended."""
    return loganalysis.fault_timeline(session)


@server.tool()
def describe_calls(session: str) -> list[dict[str, Any]]:
    """Cloud scene-description calls: reply text, latency, people blurred, errors."""
    return loganalysis.describe_calls(session)


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
