#!/usr/bin/env python3
"""Megatron v2: 3-Branch Parallel Gemini 4 Carbon Swarm Runner for NatureBench."""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from google import genai

MODEL_ID = "gemini-4-carbon"
WORKSPACE = Path("/workspace")
SHARED_DIR = WORKSPACE / "shared"
OOF_DIR = WORKSPACE / "oof"
CAND_DIR = WORKSPACE / "candidates"
TRACE_DIR = Path("/megatron_trace") if Path("/megatron_trace").exists() else WORKSPACE / ".megatron_trace"
TRACE_LOCK = threading.Lock()
FENCE = "`" * 3

WRITE_RE = re.compile(FENCE + r"write:([^\n]+)\n(.*?)" + FENCE, re.DOTALL)
BASH_RE = re.compile(FENCE + r"bash\n(.*?)" + FENCE, re.DOTALL)

ACTION_RULES = f"""
### STRICT ACTION FORMAT (MANDATORY EVERY TURN)
Keep reasoning concise and emit actions using ONLY these fenced blocks:
1. Write or overwrite a file (preferred over bash heredocs for Python code):
{FENCE}write:/workspace/path/to/script.py
# full file contents
{FENCE}

2. Execute shell commands:
{FENCE}bash
python3 /workspace/path/to/script.py
{FENCE}
Always emit at least ONE `{FENCE}bash` block every turn!
"""

ARCHITECT_SYSTEM = f"""You are Megatron v2 Lead Architect running inside an offline NatureBench container.
Your job in Phase 1 (first 15-20 minutes MAX) is to set the foundation for 3 parallel specialist ML branches:
1. Inspect `/task/problem` (`DATA_DIR=/task/problem/data`), exact output file paths/formats, evaluation metric direction/formula, and hardware/packages.
2. Create a leak-free, deterministic **5-Fold Cross-Validation** split (Stratified / Group / KFold / Leave-Out matching the domain) saved to `/workspace/shared/folds.pkl` (or deterministic local validator `/workspace/shared/local_eval.py`) so all 3 parallel branches score on the EXACT SAME validation split!
3. Write `/workspace/shared/brief.md` documenting: (a) exact input files & shapes, (b) exact required `/workspace/output` file paths/headers/shapes for EVERY sub-dataset, (c) how to load `/workspace/shared/folds.pkl` and compute local CV, and (d) how each branch should save `/workspace/oof/<branch>_oof.pkl` + full test predictions under `/workspace/candidates/<branch>/`.
4. Generate a fast, valid baseline across ALL sub-datasets in `/workspace/output`, verify **ZERO missing sub-datasets (`partial_errors`)**, and submit Attempt 1 to `$EVAL_SERVICE_URL/evaluate`!
{ACTION_RULES}
"""

BRANCH_A_ROLE = f"""You are **Branch A (GBDT, Tabular & Kernel Specialist)** of the Megatron v2 parallel swarm.
Work inside `/workspace/branch_a`. Read `/workspace/shared/brief.md` first!
- **CRITICAL ISOLATION RULE**: Two sibling branches (`branch_b` on GPU and `branch_c` on Physics/OT) are running AT THE SAME TIME!
  - NEVER modify `/workspace/output` and NEVER call `$EVAL_SERVICE_URL/evaluate` during Phase 2!
  - Use **CPU threads (`n_jobs=6`)** (do NOT allocate large GPU tensors; leave VRAM for Branch B!).
- **YOUR SCIENTIFIC MISSION**:
  - Engineer rich domain features (statistical quantiles, spectral/FFT, graph/neighborhood aggregations, pairwise interactions, domain descriptors, target/out-of-fold encodings).
  - Train **full 5-fold multi-seed** `LightGBM`, `CatBoost`, `XGBoost`, and regularized `Ridge / ElasticNet / KernelRidge / ExtraTrees` models on `/workspace/shared/folds.pkl`.
  - Save your out-of-fold predictions to `/workspace/oof/branch_a_oof.pkl`, complete submission-ready test output files to `/workspace/candidates/branch_a/` (matching `/workspace/output` structure 1-to-1!), and update `/workspace/branch_a/report.md` with exact 5-fold CV scores after every improvement!
{ACTION_RULES}
"""

BRANCH_B_ROLE = f"""You are **Branch B (Deep Learning, Foundation Model & GPU Specialist)** of the Megatron v2 parallel swarm.
Work inside `/workspace/branch_b`. Read `/workspace/shared/brief.md` first!
- **CRITICAL ISOLATION RULE**: Two sibling branches (`branch_a` on CPU and `branch_c` on Physics/OT) are running AT THE SAME TIME!
  - NEVER modify `/workspace/output` and NEVER call `$EVAL_SERVICE_URL/evaluate` during Phase 2!
  - You own the primary GPU (`cuda:0`)—use mixed precision (`fp16`/`bf16`), cosine LR schedule, weight decay, layer norm, and keep GPU memory `<= 70%` VRAM (`batch_size` + gradient accumulation).
- **YOUR SCIENTIFIC MISSION**:
  - Build modality-native deep architectures (e.g., pretrained `ESM2`/`timm`/`ResNet`/`ConvNeXt`/`UNet`, Equivariant/Message-Passing `GNN`, `Transformer`, Cross-Modal Contrastive/CCA Autoencoder, or Residual MLP with Mixup/Label Smoothing + Test-Time Augmentation).
  - Train **full 5-fold** models on `/workspace/shared/folds.pkl` (never stop at fold 0!).
  - Save your 5-fold OOF predictions to `/workspace/oof/branch_b_oof.pkl`, complete submission-ready test output files to `/workspace/candidates/branch_b/` (matching `/workspace/output` structure 1-to-1!), and update `/workspace/branch_b/report.md` with exact 5-fold CV scores!
{ACTION_RULES}
"""

BRANCH_C_ROLE = f"""You are **Branch C (Domain Physics, Optimal Transport, Symmetry & Mathematical Priors Specialist)** of the Megatron v2 parallel swarm.
Work inside `/workspace/branch_c`. Read `/workspace/shared/brief.md` first!
- **CRITICAL ISOLATION RULE**: Two sibling branches (`branch_a` and `branch_b`) are running AT THE SAME TIME!
  - NEVER modify `/workspace/output` and NEVER call `$EVAL_SERVICE_URL/evaluate` during Phase 2!
  - Prefer fast `NumPy` / `SciPy` / `Numba @njit` / `POT (ot)` / `scikit-learn` / `NetworkX` (keep any GPU usage `< 20%` VRAM so Branch B never OOMs).
- **YOUR SCIENTIFIC MISSION**:
  - Attack the domain's mathematical & physical structure: Entropic/Unbalanced Optimal Transport (Sinkhorn / Min-Cost Flow), Canonical Correlation / Procrustes / Spectral Manifold Alignment, Physics-informed RKHS / Gaussian Process / Kronecker kernels, exact rotational/permutation symmetries, conservation laws, or C++/Numba simulated annealing / local search for discrete tasks.
  - Evaluate strictly on `/workspace/shared/folds.pkl` (or local benchmark).
  - Save your 5-fold OOF predictions to `/workspace/oof/branch_c_oof.pkl`, complete submission-ready test output files to `/workspace/candidates/branch_c/` (matching `/workspace/output` structure 1-to-1!), and update `/workspace/branch_c/report.md` with exact CV scores!
{ACTION_RULES}
"""

ENSEMBLER_SYSTEM = f"""You are the **Megatron v2 Grandmaster Ensembler & Calibrator** in Phase 3 (Final 55 Minutes).
All 3 parallel specialist branches (`branch_a`, `branch_b`, `branch_c`) have finished! You now have exclusive control of `/workspace` and `/workspace/output`.
Your ONLY goal is to push relative improvement `g > +0.10` (Surpass-SOTA) with 100% scientific validity:
1. Inspect `/workspace/branch_a/report.md`, `/workspace/branch_b/report.md`, `/workspace/branch_c/report.md`, `/workspace/oof/`, and `/workspace/candidates/`.
2. First, if a single branch candidate clearly beats Attempt 1 and passes a 1-to-1 `/workspace/output` completeness check, copy it to `/workspace/output` and submit once to `$EVAL_SERVICE_URL/evaluate` to bank the gain and check `partial_errors`.
3. Next, build a **Multi-Family Meta-Ensemble** on the shared 5-fold OOF predictions (`branch_a` + `branch_b` + `branch_c` + `baseline`):
   - Use Nelder-Mead / Powell / Dirichlet simplex / Ridge / Logistic / Rank-averaging directly optimizing the exact competition metric on 5-fold OOF!
   - For discrete/combinatorial/generative tasks where linear blending doesn't apply, perform per-instance objective selection, consensus graph/voting, or validity-filtered candidate pooling across all 3 branches!
4. Apply **Metric-Specific Post-Processing** validated strictly on 5-fold OOF (e.g., F1/MCC threshold tuning, temperature/isotonic calibration, Sinkhorn marginals, physical bound clipping, log-bias correction).
5. **MANDATORY VALIDITY & COMPLETENESS AUDIT**: Verify ZERO test leakage, ZERO hardcoded dummy constants, and 100% non-empty `/workspace/output` files across every sub-dataset, then submit your strongest ensemble to `$EVAL_SERVICE_URL/evaluate`!
{ACTION_RULES}
"""


def log_trace(tag: str, text: str) -> None:
    with TRACE_LOCK:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        line = f"[{stamp}] [{tag}] {text}\n"
        with open(TRACE_DIR / "transcript.log", "a", encoding="utf-8") as f:
            f.write(line)
        print(line, end="", flush=True)


def query_eval_endpoint(base_url: str, path: str, token: str) -> Tuple[str, dict]:
    if not base_url or not token:
        return "{}", {}
    qs = urllib.parse.urlencode({"eval_token": token})
    url = f"{base_url.rstrip('/')}/{path.lstrip('/')}?{qs}"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return raw, json.loads(raw)
    except Exception as exc:
        return f'{{"error": "{exc}"}}', {}


def extract_remaining_seconds(info: dict, start_ts: float, limit_sec: float) -> float:
    for key in ("remaining_seconds", "time_remaining_seconds", "remaining", "time_remaining"):
        val = info.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return max(0.0, limit_sec - (time.time() - start_ts))


def has_valid_attempt(best_raw: str) -> bool:
    return (
        ("aggregate_improvement" in best_raw and '"aggregate_improvement": null' not in best_raw)
        or ('"attempt": 1' in best_raw)
        or ('"attempts": 1' in best_raw)
    )


def clean_stream_output(raw: str, max_chars: int = 12000) -> str:
    if not raw:
        return "(no output)"
    cleaned: List[str] = []
    for line in raw.splitlines():
        if "\r" in line:
            line = next(reversed(line.split("\r")))
        cleaned.append(line)
    text = "\n".join(cleaned).strip()
    if len(text) <= max_chars:
        return text
    return f"{text[:4500]}\n\n... [TRUNCATED {len(text) - max_chars} CHARS] ...\n\n{text[-7500:]}"


def extract_interaction_text(interaction) -> str:
    direct = getattr(interaction, "output_text", None) or ""
    parts: List[str] = []
    for step in (getattr(interaction, "steps", None) or []):
        if getattr(step, "type", None) == "model_output":
            for item in (getattr(step, "content", None) or []):
                if getattr(item, "type", None) == "text":
                    txt = getattr(item, "text", None)
                    if txt:
                        parts.append(txt)
    joined = "".join(parts)
    return joined if len(joined) > len(direct) else direct


def apply_writes(response_text: str, default_dir: Path, forbid_output: bool) -> List[str]:
    outcomes: List[str] = []
    for rel_or_abs, content in WRITE_RE.findall(response_text):
        tstr = rel_or_abs.strip()
        target = Path(tstr) if tstr.startswith("/") else (default_dir / tstr)
        target = target.resolve()
        if str(target).startswith("/task/problem"):
            outcomes.append(f"[BLOCKED] Read-only /task/problem: {target}")
            continue
        if forbid_output and str(target).startswith("/workspace/output"):
            outcomes.append(f"[BLOCKED IN PHASE 2] Write to /workspace/candidates/<branch>/ instead of /workspace/output: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        outcomes.append(f"[WROTE] {target} ({len(content)} bytes)")
    return outcomes


def run_bash_blocks(
    response_text: str,
    cwd_dir: Path,
    max_cmd_sec: float,
    tag: str,
    extra_env: Optional[Dict[str, str]] = None,
) -> List[str]:
    blocks = BASH_RE.findall(response_text)
    if not blocks:
        return []
    results: List[str] = []
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    for idx, cmd in enumerate(blocks, 1):
        cmd_timeout = int(max(25, min(600, max_cmd_sec)))
        log_trace(tag, f"EXEC BASH #{idx} (cwd={cwd_dir}, timeout={cmd_timeout}s):\n{cmd.strip()[:600]}")
        t0 = time.time()
        try:
            proc = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=str(cwd_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=cmd_timeout,
            )
            dt = time.time() - t0
            merged = (proc.stdout or "") + (("\n--- STDERR ---\n" + proc.stderr) if proc.stderr else "")
            results.append(f"[BASH #{idx} exit={proc.returncode} elapsed={dt:.1f}s]\n{clean_stream_output(merged)}")
            log_trace(tag, f"BASH #{idx} DONE exit={proc.returncode} elapsed={dt:.1f}s")
        except subprocess.TimeoutExpired as te:
            out_s = te.stdout.decode("utf-8", errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
            err_s = te.stderr.decode("utf-8", errors="replace") if isinstance(te.stderr, bytes) else (te.stderr or "")
            partial = clean_stream_output(out_s + "\n" + err_s)
            results.append(f"[BASH #{idx} TIMEOUT after {cmd_timeout}s]\n{partial}")
            log_trace(tag, f"BASH #{idx} TIMEOUT after {cmd_timeout}s")
    return results


def call_carbon_bg(
    client: genai.Client,
    prompt: str,
    system_instruction: str,
    thinking_level: str,
    prev_id: Optional[str],
    max_wait_sec: float,
    tag: str,
):
    levels = [thinking_level] if thinking_level == "low" else [thinking_level, "low"]
    for lvl in levels:
        kwargs: Dict[str, object] = {
            "model": MODEL_ID,
            "input": prompt,
            "system_instruction": system_instruction,
            "background": True,
            "generation_config": {"thinking_level": lvl, "max_output_tokens": 262144},
        }
        if prev_id:
            kwargs["previous_interaction_id"] = prev_id

        delay = 4.0
        for attempt in range(1, 4):
            try:
                interaction = client.interactions.create(**kwargs)
                t0 = time.time()
                last_hb = t0
                while getattr(interaction, "status", None) in ("in_progress", "queued"):
                    elapsed = time.time() - t0
                    if elapsed > max_wait_sec:
                        log_trace(tag, f"Stopping background call at {elapsed:.0f}s (phase time cap)")
                        try:
                            client.interactions.cancel(id=interaction.id)
                        except Exception:
                            pass
                        return interaction, ""
                    if time.time() - last_hb >= 45.0:
                        log_trace(tag, f"[HEARTBEAT] thinking ({lvl})... {elapsed:.0f}s")
                        last_hb = time.time()
                    time.sleep(4.0)
                    interaction = client.interactions.get(id=interaction.id)

                status = getattr(interaction, "status", "unknown")
                text = extract_interaction_text(interaction)
                if status == "completed" and text.strip():
                    return interaction, text
                log_trace(tag, f"Status={status}, chars={len(text)} at {lvl}; retrying cleanly.")
                break
            except Exception as exc:
                err_str = str(exc)
                log_trace(tag, f"API error ({attempt}/3, {lvl}): {err_str[:220]}")
                if prev_id and any(tok in err_str.lower() for tok in ("cannot continue", "context", "400", "not found", "invalid")):
                    raise RuntimeError(f"RESET_CHAIN: {err_str}") from exc
                if attempt == 3:
                    raise
                time.sleep(delay)
                delay = min(30.0, delay * 2.0)
    return None, ""


def run_branch_worker(
    branch_tag: str,
    branch_dir: Path,
    role_system: str,
    task_prompt: str,
    eval_url: str,
    eval_token: str,
    start_ts: float,
    total_sec: float,
    phase2_reserve_sec: float,
    extra_env: Dict[str, str],
) -> None:
    branch_dir.mkdir(parents=True, exist_ok=True)
    (CAND_DIR / branch_dir.name).mkdir(parents=True, exist_ok=True)
    hist_file = branch_dir / ".branch_history.log"
    report_file = branch_dir / "report.md"
    client = genai.Client(http_options={"timeout": 1_200_000})

    brief_txt = (SHARED_DIR / "brief.md").read_text(encoding="utf-8", errors="replace")[:10000] if (SHARED_DIR / "brief.md").exists() else "(No brief.md written — inspect /task/problem and /workspace/shared directly!)"
    _, best_init = query_eval_endpoint(eval_url, "best_score", eval_token)

    prev_id: Optional[str] = None
    turns_in_chain = 0
    next_msg = (
        f"=== TASK CONTEXT ===\n{task_prompt}\n\n"
        f"=== PHASE-1 ARCHITECT BRIEF (`/workspace/shared/brief.md`) ===\n{brief_txt}\n\n"
        f"Baseline `/best_score` so far: {json.dumps(best_init)}\n\n"
        f"Begin immediately in `{branch_dir}`: design and train your 5-fold specialist models, "
        f"save OOF predictions to `/workspace/oof/{branch_dir.name}_oof.pkl`, write full candidate test outputs to "
        f"`/workspace/candidates/{branch_dir.name}/`, and log every 5-fold CV score in `{report_file}`!"
    )

    turn = 0
    while True:
        turn += 1
        _, tinfo = query_eval_endpoint(eval_url, "time_remaining", eval_token)
        rem_sec = extract_remaining_seconds(tinfo, start_ts, total_sec)
        p2_left = rem_sec - phase2_reserve_sec
        if p2_left <= 45.0:
            log_trace(branch_tag, f"Phase 2 window complete (p2_left={p2_left:.0f}s). Handing off to Ensembler!")
            break

        if turns_in_chain >= 12:
            prev_id = None
            turns_in_chain = 0
            rep_txt = report_file.read_text(encoding="utf-8", errors="replace")[:8000] if report_file.exists() else "(no report.md yet!)"
            recent = hist_file.read_text(encoding="utf-8", errors="replace")[-10000:] if hist_file.exists() else ""
            next_msg = (
                f"=== BRANCH CHECKPOINT RESUME ({branch_tag}) ===\n"
                f"Architect Brief:\n{brief_txt[:5000]}\n\n"
                f"Your `{report_file}`:\n{rep_txt}\n\n"
                f"Recent execution outputs:\n{recent}\n\n"
                f"Continue improving your 5-fold CV and updating `/workspace/oof/{branch_dir.name}_oof.pkl` + `/workspace/candidates/{branch_dir.name}/`!"
            )

        lvl = "high" if turn == 1 else ("low" if p2_left <= 360.0 else "medium")
        header = f"[{branch_tag} | Turn {turn} | Branch Time Left: {p2_left/60.0:.1f} min | thinking={lvl}]\n"
        log_trace(branch_tag, f"--- TURN {turn} | p2_left={p2_left/60.0:.1f}m | level={lvl} ---")

        try:
            interaction, reply = call_carbon_bg(
                client=client,
                prompt=header + next_msg,
                system_instruction=role_system,
                thinking_level=lvl,
                prev_id=prev_id,
                max_wait_sec=max(40.0, min(420.0, p2_left - 30.0)),
                tag=branch_tag,
            )
            if interaction is not None and getattr(interaction, "status", None) == "completed" and reply.strip():
                prev_id = interaction.id
                turns_in_chain += 1
            else:
                next_msg += "\n\nKeep reasoning brief and immediately output `write:` and `bash` blocks!"
                continue
        except RuntimeError:
            prev_id = None
            turns_in_chain = 0
            continue
        except Exception as e:
            log_trace(branch_tag, f"Transient error: {e}. Sleeping 8s.")
            time.sleep(8)
            continue

        wlogs = apply_writes(reply, branch_dir, forbid_output=True)
        _, tinfo_now = query_eval_endpoint(eval_url, "time_remaining", eval_token)
        p2_cmd_budget = extract_remaining_seconds(tinfo_now, start_ts, total_sec) - phase2_reserve_sec - 20.0
        if p2_cmd_budget <= 20.0:
            break
        blogs = run_bash_blocks(reply, branch_dir, p2_cmd_budget, branch_tag, extra_env=extra_env)

        if not wlogs and not blogs:
            next_msg = "Emit concrete `write:` and `bash` blocks now to train 5-fold models and save OOF + candidate outputs!"
        else:
            joined = "\n\n".join(wlogs + blogs)
            old_h = hist_file.read_text(encoding="utf-8", errors="replace") if hist_file.exists() else ""
            hist_file.write_text((old_h + f"\n--- Turn {turn} ---\n" + joined[:5000])[-18000:], encoding="utf-8")
            next_msg = (
                f"=== EXECUTION RESULTS (Turn {turn}) ===\n{joined}\n\n"
                f"Update `{report_file}` with exact 5-fold CV metrics, ensure `/workspace/oof/{branch_dir.name}_oof.pkl` "
                f"and `/workspace/candidates/{branch_dir.name}/` hold your best predictions, and push further!"
            )


def main() -> int:
    for d in (WORKSPACE, SHARED_DIR, OOF_DIR, CAND_DIR, WORKSPACE / "output"):
        d.mkdir(parents=True, exist_ok=True)

    task_prompt = next(iter(sys.argv[1:]), "Solve the task in /task/problem and write outputs to /workspace/output.")
    eval_url = os.environ.get("CARBON_EVAL_URL") or os.environ.get("EVAL_SERVICE_URL", "")
    eval_token = os.environ.get("CARBON_EVAL_TOKEN", "")
    limit_min = float(os.environ.get("CARBON_TIME_LIMIT_MIN", "240"))
    total_sec = limit_min * 60.0
    start_ts = time.time()

    client = genai.Client(http_options={"timeout": 1_200_000})
    log_trace("MAIN", f"Starting Megatron v2 (3-Branch Parallel Swarm) model={MODEL_ID}, limit_min={limit_min}")

    # =========================================================================
    # PHASE 1: LEAD ARCHITECT (Locks 5-Fold Split + Brief + Attempt 1 Baseline)
    # =========================================================================
    p1_cap_sec = min(1500.0, total_sec * 0.20)
    prev_id: Optional[str] = None
    p1_msg = (
        f"=== OFFICIAL NATUREBENCH TASK INSTRUCTIONS ===\n{task_prompt}\n\n"
        "Execute Phase 1 rapidly (<= 15-20 min): inspect `/task/problem`, save deterministic 5-fold split "
        "`/workspace/shared/folds.pkl` + `/workspace/shared/brief.md`, populate `/workspace/output` for ALL "
        "sub-datasets, and submit Attempt 1 to `$EVAL_SERVICE_URL/evaluate`!"
    )

    p1_turn = 0
    while True:
        p1_turn += 1
        time_raw, tinfo = query_eval_endpoint(eval_url, "time_remaining", eval_token)
        best_raw, _ = query_eval_endpoint(eval_url, "best_score", eval_token)
        rem_sec = extract_remaining_seconds(tinfo, start_ts, total_sec)
        elapsed = total_sec - rem_sec

        if (has_valid_attempt(best_raw) and (SHARED_DIR / "brief.md").exists()) or elapsed >= p1_cap_sec or rem_sec <= 3600.0:
            log_trace("ARCHITECT", f"Phase 1 complete at elapsed={elapsed/60.0:.1f}m! Backing up baseline & launching 3-Branch Swarm.")
            break

        lvl = "high" if p1_turn == 1 else "medium"
        hdr = f"[PHASE 1 ARCHITECT | Turn {p1_turn} | Phase-1 Cap Left: {max(0.0, p1_cap_sec - elapsed)/60.0:.1f}m | /best_score: {best_raw}]\n"
        try:
            interaction, reply = call_carbon_bg(client, hdr + p1_msg, ARCHITECT_SYSTEM, lvl, prev_id, min(360.0, p1_cap_sec - elapsed + 60.0), "ARCHITECT")
            if interaction is not None and getattr(interaction, "status", None) == "completed" and reply.strip():
                prev_id = interaction.id
            else:
                continue
        except Exception as exc:
            log_trace("ARCHITECT", f"Error: {exc}")
            prev_id = None
            continue

        wlogs = apply_writes(reply, WORKSPACE, forbid_output=False)
        blogs = run_bash_blocks(reply, WORKSPACE, max(60.0, p1_cap_sec - (time.time() - start_ts)), "ARCHITECT")
        p1_msg = "=== RESULTS ===\n" + "\n\n".join(wlogs + blogs) + "\n\nEnsure BOTH `/workspace/shared/brief.md` exists AND Attempt 1 succeeded on `/evaluate` with zero `partial_errors`!"

    if any((WORKSPACE / "output").iterdir()):
        shutil.rmtree(CAND_DIR / "baseline_v1", ignore_errors=True)
        shutil.copytree(WORKSPACE / "output", CAND_DIR / "baseline_v1")

    # =========================================================================
    # PHASE 2: 3 PARALLEL SPECIALIST BRANCHES (GBDT/CPU + DEEP/GPU + PHYSICS/OT)
    # =========================================================================
    phase2_reserve_sec = min(3300.0, total_sec * 0.25)
    _, tinfo = query_eval_endpoint(eval_url, "time_remaining", eval_token)
    if extract_remaining_seconds(tinfo, start_ts, total_sec) > phase2_reserve_sec + 90.0:
        log_trace("MAIN", "Launching 3 parallel Gemini 4 Carbon specialist branches!")
        specs = [
            ("BRANCH_A_GBDT", WORKSPACE / "branch_a", BRANCH_A_ROLE, {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "6"}),
            ("BRANCH_B_DEEP_GPU", WORKSPACE / "branch_b", BRANCH_B_ROLE, {"OMP_NUM_THREADS": "4"}),
            ("BRANCH_C_PHYSICS_OT", WORKSPACE / "branch_c", BRANCH_C_ROLE, {"OMP_NUM_THREADS": "4"}),
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(
                    run_branch_worker,
                    btag,
                    bdir,
                    brole,
                    task_prompt,
                    eval_url,
                    eval_token,
                    start_ts,
                    total_sec,
                    phase2_reserve_sec,
                    benv,
                )
                for btag, bdir, brole, benv in specs
            ]
            concurrent.futures.wait(futs)
        log_trace("MAIN", "All 3 parallel specialist branches completed!")

    # =========================================================================
    # PHASE 3: GRANDMASTER OOF ENSEMBLER & CALIBRATOR (Final ~55 Minutes)
    # =========================================================================
    reports_summary = []
    for bname in ("branch_a", "branch_b", "branch_c"):
        rf = WORKSPACE / bname / "report.md"
        txt = rf.read_text(encoding="utf-8", errors="replace")[:7000] if rf.exists() else "(no report.md written — check directory directly)"
        reports_summary.append(f"=== {bname.upper()} REPORT ===\n{txt}")
    try:
        tree_txt = subprocess.check_output(
            ["bash", "-lc", "ls -la /workspace/oof /workspace/candidates /workspace/branch_* 2>/dev/null || true"],
            text=True,
        )[:6000]
    except Exception:
        tree_txt = "(listing unavailable)"

    ens_prev: Optional[str] = None
    ens_turns = 0
    ens_msg = (
        f"=== TASK & EVAL PROTOCOL ===\n{task_prompt}\n\n"
        + "\n\n".join(reports_summary)
        + f"\n\n=== AVAILABLE OOF & CANDIDATE ARTIFACTS ===\n{tree_txt}\n\n"
        "Now execute Phase 3: verify and submit the strongest individual branch if it beats baseline, then fit "
        "your multi-family 5-fold OOF Meta-Ensemble + metric-specific post-processing calibration, verify ZERO "
        "`partial_errors` across all sub-datasets, and submit to `$EVAL_SERVICE_URL/evaluate`!"
    )

    p3_turn = 0
    while True:
        p3_turn += 1
        time_raw, tinfo = query_eval_endpoint(eval_url, "time_remaining", eval_token)
        best_raw, _ = query_eval_endpoint(eval_url, "best_score", eval_token)
        rem_sec = extract_remaining_seconds(tinfo, start_ts, total_sec)
        if rem_sec <= 55.0:
            log_trace("ENSEMBLER", f"Remaining time {rem_sec:.1f}s (<=55s buffer). Megatron v2 complete!")
            break

        if ens_turns >= 12:
            ens_prev = None
            ens_turns = 0

        lvl = "low" if rem_sec <= 600.0 else ("high" if p3_turn == 1 else "medium")
        hdr = f"[PHASE 3 ENSEMBLER | Turn {p3_turn} | Remaining: {rem_sec/60.0:.1f}m | thinking={lvl} | /best_score: {best_raw}]\n"
        log_trace("ENSEMBLER", f"--- TURN {p3_turn} | rem={rem_sec/60.0:.1f}m | level={lvl} ---")

        try:
            interaction, reply = call_carbon_bg(client, hdr + ens_msg, ENSEMBLER_SYSTEM, lvl, ens_prev, max(35.0, min(420.0, rem_sec - 50.0)), "ENSEMBLER")
            if interaction is not None and getattr(interaction, "status", None) == "completed" and reply.strip():
                ens_prev = interaction.id
                ens_turns += 1
            else:
                ens_msg += "\n\nEmit concise `write:` and `bash` blocks immediately!"
                continue
        except RuntimeError:
            ens_prev = None
            ens_turns = 0
            continue
        except Exception as exc:
            log_trace("ENSEMBLER", f"Transient error: {exc}")
            time.sleep(8)
            continue

        wlogs = apply_writes(reply, WORKSPACE, forbid_output=False)
        _, tinfo_now = query_eval_endpoint(eval_url, "time_remaining", eval_token)
        rem_bash = extract_remaining_seconds(tinfo_now, start_ts, total_sec) - 45.0
        blogs = run_bash_blocks(reply, WORKSPACE, rem_bash, "ENSEMBLER")
        ens_msg = (
            "=== EXECUTION RESULTS ===\n"
            + ("\n\n".join(wlogs + blogs) if (wlogs or blogs) else "(No blocks executed — emit `bash` now!)")
            + "\n\nKeep refining your multi-branch OOF ensemble, threshold/post-processing calibration, and `/evaluate` score until time expires!"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
