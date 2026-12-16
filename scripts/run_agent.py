"""Run the pattern agent on one dataset. Usage:
    python scripts/run_agent.py DATA RUN_DIR [--shape table|sequence] [--model M]
                                [--effort E] [--budget N] [--placebo]
DATA: .csv / .parquet (table), .npy / .txt (sequence). The key comes from
PATTERNAGENT_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY (see agent/client.py)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(path: Path, shape: str):
    suf = path.suffix.lower()
    if shape == "table":
        return pd.read_parquet(path) if suf == ".parquet" else pd.read_csv(path)
    return np.load(path) if suf == ".npy" else np.loadtxt(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("run_dir")
    ap.add_argument("--shape", choices=["table", "sequence"], required=True)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--placebo", action="store_true")
    a = ap.parse_args()

    from patternagent.agent.loop import AgentConfig, run_agent
    if a.shape == "table":
        from patternagent.adapters.table import TableAdapter as A
    else:
        from patternagent.adapters.sequence import SequenceAdapter as A
    from patternagent.agent.client import make_client
    client = make_client()
    cfg = AgentConfig(model=a.model, effort=a.effort, focused_budget=a.budget,
                      placebo=a.placebo)
    rep = run_agent(A(), load(Path(a.data), a.shape), client, cfg, a.run_dir)
    print(json.dumps({k: rep[k] for k in ("n_tests", "n_survey", "n_focused", "api_calls")}))
    print((Path(a.run_dir) / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
