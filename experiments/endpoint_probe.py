"""Design probe for D11 (dev prompts only): what does each "all candidates off" endpoint do, and
does the measurement context matter beyond its two ends?

    python experiments/endpoint_probe.py OUT_DIR [--per-family 8] [--density-per-family 1]

Needs no graph: the candidates are the features active in the clean run, and for the full patch
also those active only in the donor run. Writes endpoints.parquet (one row per prompt and state),
<pid>_density.parquet (marginals at several densities) and cost.json (memory and speed).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import write_parquet
from context_sweep import DICTS, align, pick_donor, prompts, stream

from twinlens.ct.audit import load, real_model
from twinlens.ct.gates import Gates, activations_at

FRACTIONS = (0.01, 0.1, 0.5, 0.9, 0.99)  # share of the candidates that is on
DRAWS = 2


def rss_gb() -> float:
    text = Path("/proc/self/status").read_text()
    return int(text.split("VmRSS:")[1].split()[0]) / 1e6


@torch.no_grad()
def observe(model, tokens, embed=None):
    """Per layer: activations [pos, d_transcoder] and MLP outputs [1, pos, d], clean or with
    ``embed`` [pos, d] as token embeddings."""
    hook_out = model.feature_output_hook.removesuffix(".hook_out_grad")
    layers = range(model.cfg.n_layers)
    ins = [f"blocks.{l}.{model.feature_input_hook}" for l in layers]
    outs = [f"blocks.{l}.{hook_out}" for l in layers]
    names = {*ins, *outs}
    swap = [] if embed is None else [("hook_embed", lambda x, hook: embed[None].to(x.dtype))]
    with model.hooks(fwd_hooks=swap):
        _, cache = model.run_with_cache(tokens.reshape(1, -1), names_filter=lambda n: n in names)
    acts = []
    for l, name in enumerate(ins):
        a = model.transcoders.encode_layer(cache[name].float(), l)[0]
        a[model.zero_positions] = 0
        acts.append(a.float().to_sparse())
    return acts, {name: cache[name].clone() for name in outs}


def features(acts) -> set[tuple[int, int, int]]:
    return {(l, int(q), int(f)) for l, a in enumerate(acts) for q, f in a.indices().T.tolist()}


def lookup(acts, feats) -> torch.Tensor:
    at = [
        dict(zip(map(tuple, a.indices().T.tolist()), a.values().tolist(), strict=True))
        for a in acts
    ]
    return torch.tensor([at[l].get((q, f), 0.0) for l, q, f in feats])


def random_on(n: int, seed: int) -> torch.Tensor:
    """DRAWS rows per fraction, each with that share of the gates at 1."""
    rng = np.random.default_rng(seed)
    rows = torch.zeros(len(FRACTIONS) * DRAWS, n)
    for i, row in enumerate(rows):
        size = round(FRACTIONS[i // DRAWS] * n)
        row[torch.as_tensor(rng.permutation(n)[:size].copy())] = 1
    return rows


def marginals(gates, pool, S, metric, chunk) -> np.ndarray:
    """[pool, 2] effect of having each pool feature on, given the rest of gate vector ``S``."""
    rows = S.repeat(len(pool) + 1, 1)
    rows[torch.arange(len(pool)), pool] = 1 - S[pool]
    v = gates.values(rows, metric, chunk).numpy()
    return (v[:-1] - v[-1]) * np.where(S[pool].numpy() > 0, -1, 1)[:, None]


def prepare(model, p, answer_of):
    """Everything about one prompt that does not need the real model's gradients."""
    donor = pick_donor(model, p)
    tokens = model.ensure_tokenized(p["prompt"]).reshape(-1)
    n = len(tokens)
    src = [align(i, n, donor.numel()) for i in range(n)]
    _, donor_emb = activations_at(model, donor, [])
    _, emb = activations_at(model, tokens, [])
    start = torch.stack([donor_emb[s] if s >= 0 else emb[i] for i, s in enumerate(src)])
    clean, clean_out = observe(model, tokens)
    corrupt, corrupt_out = observe(model, tokens, start)
    on = sorted(features(clean))
    every = on + sorted(features(corrupt) - set(on))
    return {
        "tokens": tokens,
        "start": start,
        "n_on": len(on),
        "every": every,
        "clean": lookup(clean, every),
        "corrupt": lookup(corrupt, every),
        "clean_out": clean_out,
        "corrupt_out": corrupt_out,
        "donor_answer": answer_of[tuple(donor.tolist())],
        "same_length": donor.numel() == n,
    }


@torch.no_grad()
def endpoints(model, p, d, chunk: int) -> tuple[pd.DataFrame, Gates]:
    n, k = len(d["every"]), d["n_on"]
    donor = Gates(model, d["tokens"], d["every"], d["corrupt"])
    clean, zero = donor.with_base(d["clean"]), donor.with_base(torch.zeros(n))
    one, only_on = torch.ones(1, n), torch.ones(1, n)
    only_on[:, :k] = 0
    states, logits = [], []

    def add(name, lg, frac=np.nan):
        states.extend([(name, f) for f in np.broadcast_to(frac, len(lg))])
        logits.append(lg)

    def run(g, rows, embed=None):
        e = None if embed is None else embed[None]
        return torch.cat(
            [
                g._forward(r, embed=None if e is None else e.expand(len(r), -1, -1))
                for r in rows.split(chunk)
            ]
        )

    def mlps(outs, embed=None):
        hooks = [(name, lambda x, hook, v=v: v.to(x.dtype)) for name, v in outs.items()]
        if embed is not None:
            hooks.append(("hook_embed", lambda x, hook: embed[None].to(x.dtype)))
        return model.run_with_hooks(d["tokens"].reshape(1, -1), fwd_hooks=hooks)[:, -1].float()

    add("clean", run(donor, one))
    add("corrupt_run", run(donor, one, d["start"]))
    add("noise_clean_active", run(donor, only_on))  # the sweep's present resample endpoint
    add("noise_all", run(donor, 0 * one))
    add("denoise_all", run(clean, 0 * one, d["start"]))
    add("zero_clean_active", run(zero, only_on))
    add("mlp_noise", mlps(d["corrupt_out"]))  # clean embeddings, every MLP output corrupted
    add("mlp_denoise", mlps(d["clean_out"], d["start"]))  # the reverse: ceiling for features
    frac = np.repeat(FRACTIONS, DRAWS)
    rows = random_on(n, stream(p["pid"], "probe"))
    add("noise_all", run(donor, rows), frac)
    add("denoise_all", run(clean, 1 - rows, d["start"]), frac)  # gate 0 = set to clean
    part = rows.clone()
    part[:, k:] = 1
    add("zero_clean_active", run(zero, part), frac)

    lg = torch.cat(logits)
    a, c, b = p["answer_id"], p["contrast_id"], d["donor_answer"]
    q = lg.log_softmax(-1)
    df = pd.DataFrame(states, columns=["state", "frac_on"]).assign(
        pid=p["pid"],
        family=p["family"],
        m=(lg[:, a] - lg.mean(-1)).numpy(),
        dld=(lg[:, a] - lg[:, c]).numpy(),
        ddonor=(lg[:, a] - lg[:, b]).numpy(),
        logp=q[:, a].numpy(),
        kl=(q[0].exp() * (q[0] - q)).sum(-1).numpy(),
        top1=(lg.argmax(-1) == a).numpy(),
        top1_donor=(lg.argmax(-1) == b).numpy(),
        n_on=k,
        n_all=n,
        same_length=d["same_length"],
    )
    return df, donor


def density(p, donor: Gates, k: int, chunk: int, top: int = 25) -> pd.DataFrame:
    """Marginals of one pool at both ends and at each density, for donor and zero baselines."""
    a, c = p["answer_id"], p["contrast_id"]

    def m(lg):
        return lg[:, a] - lg.mean(-1)

    def both(lg):
        return torch.stack([m(lg), lg[:, a] - lg[:, c]], -1)

    out = []
    for base, g in (("donor", donor), ("zero", donor.with_base(torch.zeros(donor.n)))):
        frozen = torch.ones(donor.n)
        if base == "donor":
            low = torch.zeros(donor.n)
        else:  # features absent from the clean run stay live
            low = frozen.clone()
            low[:k] = 0
        grad = {"atp_clean": g.gradient(frozen, m), "atp_base": g.gradient(low, m)}
        for s in grad.values():
            s[low == 1] = 0
        pool = sorted(
            {int(i) for s in grad.values() for i in s.abs().argsort(descending=True)[:top]}
        )
        rows = random_on(donor.n, stream(p["pid"], "density"))
        rows[:, low == 1] = 1
        ctx = {("clean", 0): frozen, ("none", 0): low}
        ctx |= {(str(FRACTIONS[i // DRAWS]), i % DRAWS): r for i, r in enumerate(rows)}
        for (where, draw), S in ctx.items():
            v = marginals(g, pool, S, both, chunk)
            out.append(
                pd.DataFrame(
                    {"pid": p["pid"], "baseline": base, "where": where, "draw": draw, "i": pool}
                ).assign(m=v[:, 0], dld=v[:, 1], **{n: s[pool].numpy() for n, s in grad.items()})
            )
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--per-family", type=int, default=8)
    ap.add_argument("--density-per-family", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    name, tc, hf = DICTS["gemma2_clt"]
    model = load(name, tc, hf_model=hf)
    for w in model.parameters():
        w.requires_grad_(False)
    todo = prompts("dev", args.per_family)
    answer_of = {}
    for p in prompts("dev", 100):  # dev holds 20 per family, so these are all possible donors
        answer_of[tuple(model.ensure_tokenized(p["prompt"]).reshape(-1).tolist())] = p["answer_id"]
    cost, rows, waiting = {"rss_loaded": rss_gb(), "threads": torch.get_num_threads()}, [], []
    for p in todo:
        t = time.time()
        d = prepare(model, p, answer_of)
        with real_model(model):
            df, donor = endpoints(model, p, d, args.chunk)
        rows.append(df)
        write_parquet(pd.concat(rows, ignore_index=True), args.out / "endpoints.parquet")
        if sum(q["family"] == p["family"] for q, *_ in waiting) < args.density_per_family:
            waiting.append((p, donor, d["n_on"]))
        print(f"{p['pid']}: {time.time() - t:.0f}s, rss {rss_gb():.1f} GB", flush=True)

    # The gates hold the weights they need: can the sweep go on without the dictionary?
    p, donor, _ = waiting[0]
    rows1 = torch.ones(16, donor.n)
    rows1[torch.arange(16), torch.arange(16)] = 0
    model.reset_hooks(including_permanent=True)  # as real_model, which could not undo it below
    t = time.time()
    before = donor.values(rows1, lambda x: x)
    cost |= {"rss_before": rss_gb(), "s_per_row": (time.time() - t) / 16}
    tc, model.transcoders = model.transcoders, None
    del tc
    gc.collect()
    cost["rss_without_clt"] = rss_gb()
    cost["gap_without_clt"] = float((donor.values(rows1, lambda x: x) - before).abs().max())
    (args.out / "cost.json").write_text(json.dumps(cost, indent=1))
    print(cost, flush=True)
    for p, donor, k in waiting:
        t = time.time()
        res = density(p, donor, k, args.chunk)
        write_parquet(res, args.out / f"{p['pid']}_density.parquet")
        print(f"{p['pid']} density: {time.time() - t:.0f}s", flush=True)
    print("PROBE DONE", flush=True)


if __name__ == "__main__":
    main()
