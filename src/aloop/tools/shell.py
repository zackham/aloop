"""Bash tool for inference agents."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from pathlib import Path

from ..tools_base import ToolDef, ToolResult

from .. import get_project_root
from .output import OutputBuffer


bash_tool = ToolDef(
    name="bash",
    description="Execute a shell command in the project root.",
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command"},
            "timeout": {"type": "integer", "description": "Timeout in seconds", "default": 300},
        },
        "required": ["command"],
    },
    execute=None,
)


async def _bash(command: str, timeout: int = 300) -> ToolResult:
    timeout = max(1, int(timeout))
    proc = None
    buffers = []
    try:
        directory = Path.home() / ".aloop" / "tool-results"
        buffers = [OutputBuffer(directory), OutputBuffer(directory)]
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(get_project_root()),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        async def read(stream, buffer):
            while chunk := await stream.read(65536):
                buffer.write(chunk)
        await asyncio.wait_for(asyncio.gather(read(proc.stdout, buffers[0]), read(proc.stderr, buffers[1]), proc.wait()), timeout=timeout)

        output, err = [buffer.finish() for buffer in buffers]
        if err:
            output = f"{output}\nSTDERR:\n{err}" if output else f"STDERR:\n{err}"

        if proc.returncode != 0:
            output = f"{output}\nExit code: {proc.returncode}".strip()
            return ToolResult(content=output or f"Exit code: {proc.returncode}", is_error=True)

        return ToolResult(content=output or "(no output)")

    except asyncio.TimeoutError:
        if proc is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
        output = "\n".join(buffer.finish() for buffer in buffers)
        return ToolResult(content=f"Command timed out after {timeout}s\n{output}", is_error=True)
    except Exception as exc:  # pragma: no cover - defensive
        return ToolResult(content=f"Command error: {exc}", is_error=True)
    finally:
        # Kill subprocess on CancelledError or any other BaseException
        if proc is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
        for buffer in buffers:
            if not buffer.file.closed:
                buffer.file.close()


bash_tool.execute = _bash
