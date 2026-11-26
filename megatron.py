"""NatureBench adapter for the 100% Gemini 4 Carbon evolutionary agent."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from .adapter import REGISTRY, AgentAdapter, AgentRunContext
from .claude import ClaudeAgent

_RESUME_HEADER = (
    "[RESUME NOTICE] You were previously interrupted on this task. "
    "The /workspace contents and any prior /evaluate submissions are preserved. "
    "Inspect /workspace and /workspace/experiment_journal.md first, check /best_score "
    "and /time_remaining, and continue iterating until remaining time is near zero.\n\n"
)


class CarbonEvoAdapter(AgentAdapter):
    name = "megatron"

    def system_prompt(self, ctx: AgentRunContext) -> str:
        base_prompt = ClaudeAgent(model_name="gemini-4-carbon", mode=ctx.mode).build_system_prompt({
            "eval_service_url": ctx.eval_service_url,
            "eval_token": ctx.eval_token,
            "time_limit_minutes": ctx.time_limit_minutes,
        })
        if ctx.is_resume:
            return _RESUME_HEADER + base_prompt
        return base_prompt

    def build_command(self, ctx: AgentRunContext) -> List[str]:
        script = (
            "set -e\n"
            "mkdir -p /workspace /workspace/output\n"
            'python3 -c "import google.genai" >/dev/null 2>&1 || pip install -q -U google-genai\n'
            'exec python3 -u /opt/megatron_runner.py "$1"\n'
        )
        return ["bash", "-lc", script, "megatron", ctx.system_prompt]

    def docker_mounts(self, ctx: AgentRunContext) -> List[str]:
        runner_src = Path(__file__).resolve().parent / "megatron_runner.py"
        mounts: List[str] = ["-v", f"{runner_src}:/opt/megatron_runner.py:ro"]
        if ctx.task_out_dir is not None:
            trace_dir = Path(ctx.task_out_dir).resolve() / "megatron_trace"
            trace_dir.mkdir(parents=True, exist_ok=True)
            mounts.extend(["-v", f"{trace_dir}:/megatron_trace"])
        return mounts

    def extra_env(self, ctx: AgentRunContext) -> List[str]:
        env: List[str] = [
            "-e", f"CARBON_EVAL_URL={ctx.eval_service_url}",
            "-e", f"CARBON_EVAL_TOKEN={ctx.eval_token}",
            "-e", f"CARBON_TIME_LIMIT_MIN={ctx.time_limit_minutes}",
        ]
        for key in ("GEMINI_API_KEY", "GOOGLE_GEMINI_BASE_URL"):
            val = os.environ.get(key)
            if val:
                env.extend(["-e", f"{key}={val}"])
        return env

    def transcript_path(self, task_out_dir: Path) -> Optional[Path]:
        log_file = Path(task_out_dir) / "megatron_trace" / "transcript.log"
        return log_file if log_file.is_file() else None

    def excerpt_transcript(
        self,
        log_path: Path,
        *,
        max_bytes: int = 2_000_000,
        focus_start: Optional[float] = None,
        focus_end: Optional[float] = None,
        **kwargs,
    ) -> Optional[str]:
        if not log_path.is_file():
            return None
        raw = log_path.read_bytes()
        if len(raw) <= max_bytes:
            return raw.decode("utf-8", errors="replace")
        half = max_bytes // 2 - 64
        clipped = raw[:half] + b"\n... [TRANSCRIPT CLIPPED] ...\n" + raw[-half:]
        return clipped.decode("utf-8", errors="replace")


REGISTRY.register(CarbonEvoAdapter())
