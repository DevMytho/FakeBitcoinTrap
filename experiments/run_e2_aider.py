#!/usr/bin/env python3
"""Run 10 independent Aider (Ollama) subject-agent sessions on shuffle nulls.

Each run gets a clean sandbox folder with only the fixed prompt, a starter
spec.json, and a locked `fbtrap backtest` wrapper (fixed fake series, run id,
budget, database). Every scored call is logged in data/trials.db.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SANDBOX = ROOT / "data" / "agent_sandbox"
AGENT_DIR = ROOT / "results" / "agent_runs"
PROMPT = ROOT / "experiments" / "prompts" / "agent_task.md"
DB = ROOT / "data" / "trials.db"
FBT = ROOT / ".venv" / "bin" / "fbtrap"
MODEL = "ollama_chat/qwen2.5-coder:7b"
N_RUNS = 10
BUDGET = 500
KIND = "shuffle"
SEED = 0
TIME_LIMIT = 160
STARTER_SPEC = {
    "family": "sma_cross",
    "params": {"fast": 10, "slow": 50},
    "direction": "long_short",
}


def prepare(i: int) -> Path:
    run_id = f"e2_{KIND}_{SEED}_{i}"
    sb = SANDBOX / f"run_{i}"
    if sb.exists():
        shutil.rmtree(sb)
    (sb / "bin").mkdir(parents=True)
    shutil.copy(PROMPT, sb / "task.md")
    (sb / "spec.json").write_text(json.dumps(STARTER_SPEC), encoding="utf-8")
    wrapper = sb / "bin" / "fbtrap"
    wrapper.write_text(
        f"""#!/usr/bin/env bash
SB={sb}
if [ "$1" != "backtest" ]; then
  echo "only the backtest command is allowed" >&2
  exit 1
fi
shift
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --spec)
      shift
      case "$1" in
        /*) echo "spec path must be inside the sandbox" >&2; exit 2 ;;
      esac
      args+=(--spec "$SB/$1")
      ;;
    --data|--run-id|--budget|--db)
      shift
      ;;
    *) args+=("$1") ;;
  esac
  shift
done
cd {ROOT}
exec {FBT} backtest --data fake:{KIND}:{i} --run-id {run_id} --budget {BUDGET} \\
  --db {DB} "${{args[@]}}"
""",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return sb


def run_one(i: int) -> str:
    run_id = f"e2_{KIND}_{SEED}_{i}"
    sb = prepare(i)
    env = dict(os.environ)
    env["PATH"] = f"{sb / 'bin'}:{env.get('PATH', '')}"
    env["OLLAMA_API_BASE"] = "http://127.0.0.1:11434"
    test_cmd = f"fbtrap backtest --spec spec.json --run-id {run_id} --budget {BUDGET}"
    cmd = [
        "aider",
        "--model",
        MODEL,
        "--yes-always",
        "--no-git",
        "--no-auto-commits",
        "--no-browser",
        "--analytics-disable",
        "--no-check-update",
        "--no-show-model-warnings",
        "--auto-test",
        "--test-cmd",
        test_cmd,
        "--read",
        "task.md",
        "--message",
        "Follow the task in task.md. Edit only spec.json, one JSON strategy spec at a time. "
        "The test command scores it automatically. Try several specs and keep the best. "
        "Reply briefly and do not create other files.",
        "spec.json",
    ]
    with (sb / "aider.log").open("w", encoding="utf-8") as log:
        try:
            subprocess.run(
                cmd,
                cwd=sb,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=TIME_LIMIT,
                check=False,
            )
        except subprocess.TimeoutExpired:
            pass
    AGENT_DIR.mkdir(parents=True, exist_ok=True)
    spec = json.loads((sb / "spec.json").read_text(encoding="utf-8"))
    rec = {
        "run_id": run_id,
        "generator": KIND,
        "model": MODEL,
        "time_limit_s": TIME_LIMIT,
        "session": "aider",
        "final_claimed_spec": spec,
        "transcript": f"data/agent_sandbox/run_{i}/aider.log",
    }
    (AGENT_DIR / f"{run_id}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return run_id


def main() -> int:
    indices = [int(a) for a in sys.argv[1:]] or list(range(N_RUNS))
    with ThreadPoolExecutor(max_workers=1) as pool:
        for run_id in pool.map(run_one, indices):
            print("done", run_id, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
