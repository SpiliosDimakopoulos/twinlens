"""Pilot 0.5 of PLAN_VALIDATOR: what does `verify_nodes` cost on Gemma-2-2B with the 426K CLT?

    python experiments/pilot_verify.py [--n 20] [--budget 32] [--sizes 0 10] [--max-nodes 4096]

Measures time only (seconds per graph, per edit, per AtP pass), no claims: its output decides
whether Phase 1-3 fit the compute budget. Uses only the public circuit-tracer 0.5.5 API.
Output: ``results/pilot_verify/<tag>/{rows.parquet,info.jsonl,summary.json}``, ``<tag>`` naming
the config (budget, sizes, max nodes) so runs never mix; resumes per prompt within one tag.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from common import RESULTS, ROOT

from twinlens.ct.audit import load
from twinlens.verify.core import verify_nodes

TC = "mntss/clt-gemma-2-2b-426k"
HF_MODEL = "unsloth/gemma-2-2b"  # ungated mirror of google/gemma-2-2b


def prompts(n: int) -> list[dict]:
    data = json.loads((ROOT / "experiments" / "prompts_external_gemma2.json").read_text("utf-8"))
    fams = list(data["families"].items())
    out, i = [], 0
    while len(out) < n and any(i < len(b["prompts"]) for _, b in fams):
        for fam, block in fams:  # round-robin over families
            if i < len(block["prompts"]) and len(out) < n:
                out.append({"pid": f"{fam}-{i:02d}", "family": fam, **block["prompts"][i]})
        i += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--budget", type=int, default=160)  # >= #strata (26 layers x 3 x 2)
    ap.add_argument("--sizes", type=float, nargs="+", default=[0.0, 10.0])
    ap.add_argument("--max-nodes", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    from circuit_tracer import attribute

    torch.set_grad_enabled(True)
    sizes = "_".join(repr(float(s)) for s in args.sizes)
    out = RESULTS / "pilot_verify" / f"b{args.budget}_s{sizes}_m{args.max_nodes}"
    out.mkdir(parents=True, exist_ok=True)
    info_path = out / "info.jsonl"
    done = set()
    if info_path.exists():
        done = {json.loads(x)["pid"] for x in info_path.read_text("utf-8").splitlines() if x}

    t = time.time()
    model = load("google/gemma-2-2b", TC, hf_model=HF_MODEL)
    t_load = time.time() - t
    print(f"model loaded in {t_load:.0f}s", flush=True)

    for p in prompts(args.n):
        if p["pid"] in done:
            continue
        t = time.time()
        g = attribute(
            p["prompt"],
            model,
            attribution_targets=torch.tensor([p["answer_id"]]),
            max_feature_nodes=args.max_nodes,
            batch_size=args.batch_size,
        )
        t_graph = time.time() - t
        rows, info = verify_nodes(model, g, budget=args.budget, sizes=tuple(args.sizes))
        rows.insert(0, "pid", p["pid"])
        rows.to_parquet(out / f"rows_{p['pid']}.parquet")
        info.update(
            pid=p["pid"], family=p["family"], seconds_attribute=t_graph, seconds_load=t_load
        )
        info["seconds_per_edit"] = info["seconds"]["real"] / max(info["n_edits"], 1)
        with info_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(info) + "\n")
        print(
            f"{p['pid']}: graph {t_graph:.0f}s, edits {info['n_edits']} in "
            f"{info['seconds']['real']:.0f}s, atp {info['seconds']['atp']:.0f}s",
            flush=True,
        )

    infos = [json.loads(x) for x in info_path.read_text("utf-8").splitlines() if x]
    rows = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("rows_*.parquet"))])
    rows.to_parquet(out / "rows.parquet")

    def med(key):
        return float(np.median([key(i) for i in infos]))

    summary = {
        "n_prompts": len(infos),
        "budget": args.budget,
        "max_nodes": args.max_nodes,
        "sizes": args.sizes,
        "median_seconds_attribute": med(lambda i: i["seconds_attribute"]),
        "median_seconds_atp": med(lambda i: i["seconds"]["atp"]),
        "median_seconds_per_edit": med(lambda i: i["seconds_per_edit"]),
        "median_n_active": med(lambda i: i["n_active"]),
        "median_n_strata": med(lambda i: len(i["strata"])),
        "median_strata_unsampled": med(lambda i: sum(v[4] == 0 for v in i["strata"].values())),
        "seconds_load": infos[-1]["seconds_load"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
