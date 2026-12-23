"""What does `verify_nodes` cost on Gemma-2-2B with the 426K CLT? Measures time only.

    python experiments/pilot_verify.py [--n 20] [--budget 160] [--sizes 0 10] [--max-nodes 4096]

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
from context_sweep import DICTS

from twinlens.ct.audit import load
from twinlens.verify.core import verify_nodes


def prompts(n: int) -> list[dict]:
    data = json.loads((ROOT / "experiments" / "prompts_external_gemma2.json").read_text("utf-8"))
    rows = [(i, fam, p) for fam, b in data["families"].items() for i, p in enumerate(b["prompts"])]
    rows.sort(key=lambda r: r[0])  # stable: one prompt of each family per round
    return [{"pid": f"{fam}-{i:02d}", "family": fam, **p} for i, fam, p in rows[:n]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--budget", type=int, default=160)  # >= #strata (26 layers x 3 x 2)
    ap.add_argument("--sizes", type=float, nargs="+", default=[0.0, 10.0])
    ap.add_argument("--max-nodes", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    from circuit_tracer import attribute

    sizes = "_".join(repr(float(s)) for s in args.sizes)
    out = RESULTS / "pilot_verify" / f"b{args.budget}_s{sizes}_m{args.max_nodes}"
    out.mkdir(parents=True, exist_ok=True)
    info_path = out / "info.jsonl"
    done = set()
    if info_path.exists():
        done = {json.loads(x)["pid"] for x in info_path.read_text("utf-8").splitlines()}

    t = time.time()
    name, tc, hf = DICTS["gemma2_clt"]
    model = load(name, tc, hf_model=hf)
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
        info["seconds_per_edit"] = info["seconds"]["real"] / info["n_edits"]
        with info_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(info) + "\n")
        print(
            f"{p['pid']}: graph {t_graph:.0f}s, edits {info['n_edits']} in "
            f"{info['seconds']['real']:.0f}s, atp {info['seconds']['atp']:.0f}s",
            flush=True,
        )

    infos = [json.loads(x) for x in info_path.read_text("utf-8").splitlines()]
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
