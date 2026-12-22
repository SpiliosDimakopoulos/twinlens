"""Does the context in which a feature's effect is measured decide which circuit it selects?

    python experiments/context_sweep.py --dict gemma2_clt --split dev --per-family 2

v(S) = metric with every candidate feature outside S zeroed on the real model. Each score below
ranks the same pool of features; circuits are the top K. Only the measurement context differs
between `exact_clean` (one feature off, the rest on) and `exact_ctx` (marginal averaged over random
sparse subsets). Splits: `dev` = the prompts D10 used, `test` = those it did not.
Output: results/context/<dict>_<split>/{pid}_{scores,circuits,sample}.parquet, resumable.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from common import RESULTS, ROOT, write_parquet

from twinlens.ct import graph_math as gm
from twinlens.ct.audit import load, real_model
from twinlens.ct.gates import Gates, path_gradient

DICTS = {
    "gemma2_clt": ("google/gemma-2-2b", "mntss/clt-gemma-2-2b-426k", "unsloth/gemma-2-2b"),
    "gemma2_plt": ("google/gemma-2-2b", "gemma", "unsloth/gemma-2-2b"),
}
KS = (3, 10, 30, 100)
CONTEXT_SIZES = (3, 10, 30, 100)
DEV = 20  # D10 used the first 20 prompts of each family


def prompts(split: str, per_family: int) -> list[dict]:
    data = json.loads((ROOT / "experiments" / "prompts_external_gemma2.json").read_text("utf-8"))
    out = []
    for fam, block in data["families"].items():
        rows = list(enumerate(block["prompts"]))
        rows = rows[:DEV] if split == "dev" else rows[DEV:]
        out += [{"pid": f"{fam}-{i:02d}", "family": fam, **p} for i, p in rows[:per_family]]
    return out


def run_prompt(model, p: dict, args) -> dict[str, pd.DataFrame]:
    from circuit_tracer import attribute

    t0 = time.time()
    g = attribute(
        p["prompt"],
        model,
        attribution_targets=torch.tensor([p["answer_id"]]),
        max_feature_nodes=args.max_nodes,
        batch_size=args.batch_size,
    )
    feats, acts = gm.feature_nodes(g)
    feats = [tuple(int(v) for v in f) for f in feats.tolist()]
    acts = acts.float().numpy()
    scores = {
        "graph_influence": gm.node_influence(g).float().numpy(),  # unsigned by construction
        "graph_total": acts * np.asarray(gm.total_effects(g)),
        "graph_direct": gm.direct_contributions(g).float().numpy(),
    }
    n_active = len(g.active_features)
    del g
    t_graph = time.time() - t0
    n = len(feats)
    rng = np.random.default_rng(int.from_bytes(p["pid"].encode(), "little") % 2**32)
    a, c = p["answer_id"], p["contrast_id"]

    def metric(lg):
        return lg[:, a] - lg.mean(-1)

    with real_model(model):
        gates = Gates(model, p["prompt"], feats)
        one, zero = torch.ones(n), torch.zeros(n)
        with torch.no_grad():
            ref = gates._forward(one[None])
        logp = ref.log_softmax(-1)

        def full(lg):  # m, answer - contrast, KL(clean || edited), answer is top-1
            q = lg.log_softmax(-1)
            kl = (logp.exp() * (logp - q)).sum(-1)
            return torch.stack(
                [metric(lg), lg[:, a] - lg[:, c], kl, (lg.argmax(-1) == a).float()], -1
            )

        t1 = time.time()
        scores["atp_clean"] = gates.gradient(one, metric).numpy()
        t_grad = time.time() - t1
        scores["atp_zero"] = gates.gradient(zero, metric).numpy()
        for steps in (5, 20):
            scores[f"path{steps}"] = path_gradient(gates, metric, steps).numpy()
        scores["random"] = rng.standard_normal(n)

        # every score nominates its top features, so the pool favours none of them
        pool: set[int] = set()
        for s in scores.values():
            pool |= set(np.argsort(-np.abs(s))[: args.nominate].tolist())
            pool |= set(np.argsort(-s)[: args.nominate].tolist())
        pool = sorted(pool)
        np_ = len(pool)
        ends = gates.values(torch.stack([one, zero]), full, args.chunk).numpy()

        t2 = time.time()
        rows = one.repeat(np_, 1)
        rows[torch.arange(np_), pool] = 0
        ex = {"exact_clean": ends[0, 0] - gates.values(rows, metric, args.chunk).numpy()}
        t_exact = time.time() - t2
        marg = np.zeros((args.contexts, np_))
        for r in range(args.contexts):
            size = min(CONTEXT_SIZES[r % len(CONTEXT_SIZES)], np_)
            S = zero.clone()
            S[torch.tensor(rng.choice(pool, size, replace=False))] = 1
            rows = S.repeat(np_ + 1, 1)
            rows[torch.arange(np_), pool] = 1 - S[pool]  # toggle one feature per row
            v = gates.values(rows, metric, args.chunk).numpy()
            marg[r] = (v[:-1] - v[-1]) * np.where(S[pool].numpy() > 0, -1, 1)
        ex["exact_ctx"] = marg.mean(0)

        table = {k: s[pool] for k, s in scores.items()} | ex
        circuits, sets = [], []
        for name, s in table.items():
            for sign, key in (("signed", s), ("abs", np.abs(s))):
                if name in ("graph_influence", "random") and sign == "signed":
                    continue  # no sign to use
                order = [pool[i] for i in np.argsort(-key, kind="stable")]
                for k in KS:
                    keep, remove = zero.clone(), one.clone()
                    keep[order[:k]], remove[order[:k]] = 1, 0
                    for kind, row in (("keep", keep), ("remove", remove)):
                        circuits.append({"score": name, "sign": sign, "k": k, "kind": kind})
                        sets.append(row)
        res = gates.values(torch.stack(sets), full, args.chunk).numpy()

        # unselected sample: is the gradient wrong where effects are large, and is it saturation?
        smp = sorted(random.Random(p["pid"]).sample(range(n), min(args.sample, n)))
        off, half = one.repeat(len(smp), 1), one.repeat(len(smp), 1)
        off[torch.arange(len(smp)), smp], half[torch.arange(len(smp)), smp] = 0, 0.5
        v_off = gates.values(off, metric, args.chunk).numpy()
        v_half = gates.values(half, metric, args.chunk).numpy()

    cols = ["m", "dld", "kl", "top1"]
    info = {"pid": p["pid"], "family": p["family"], "n_cand": n, "n_active": n_active}
    info |= {"n_pool": np_, "t_graph": t_graph, "t_grad": t_grad, "t_exact": t_exact}
    info |= {f"full_{q}": ends[0, i] for i, q in enumerate(cols)}
    info |= {f"none_{q}": ends[1, i] for i, q in enumerate(cols)}
    cdf = pd.concat([pd.DataFrame(circuits), pd.DataFrame(res, columns=cols)], axis=1)

    def describe(ix):
        f = np.array([feats[i] for i in ix])
        d = {"pid": p["pid"], "layer": f[:, 0], "pos": f[:, 1], "feature": f[:, 2]}
        return pd.DataFrame(d | {"act": acts[ix]})

    sdf = describe(pool).assign(**table, **{f"ctx{r}": marg[r] for r in range(args.contexts)})
    smp_df = describe(smp).assign(
        exact=ends[0, 0] - v_off,
        half=ends[0, 0] - v_half,
        **{k: s[smp] for k, s in scores.items()},
    )
    return {"scores": sdf, "sample": smp_df, "circuits": cdf.assign(**info)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dict", choices=list(DICTS), required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--per-family", type=int, default=100)
    ap.add_argument("--nominate", type=int, default=30)
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--max-nodes", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=16)
    args = ap.parse_args()
    out = RESULTS / "context" / f"{args.dict}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    name, tc, hf = DICTS[args.dict]
    model = load(name, tc, hf_model=hf)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in prompts(args.split, args.per_family):
        if (out / f"{p['pid']}_circuits.parquet").exists():
            continue
        t = time.time()
        res = run_prompt(model, p, args)
        for kind in ("scores", "sample", "circuits"):  # circuits last: marks the prompt done
            write_parquet(res[kind], out / f"{p['pid']}_{kind}.parquet")
        print(f"{p['pid']}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
