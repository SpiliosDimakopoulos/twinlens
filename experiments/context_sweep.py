"""Does the context in which a feature's effect is measured decide which circuit it selects?

    python experiments/context_sweep.py --dict gemma2_clt --split dev --per-family 2

v(S) = metric with every candidate feature outside S zeroed on the real model. Each score below
ranks the same pool of features; circuits are the top K. Only the measurement context differs
between `exact_clean` (one feature off, the rest on), `exact_ctx` (marginal averaged over random
sparse subsets), `exact_dense` (the same subsets off, the rest on) and `exact_restore` (alone).
"Off" means zero, or the activation in a donor prompt (`--baselines`). Splits: `dev` = the
prompts D10 used, `test` = those it did not (refused until D11 is frozen).
The pool is the union of what the cheap scores nominate, so every result is conditional on that.
Output: results/context/<dict>_<split>_<fingerprint>/{pid}_{scores,circuits,sample}.parquet,
resumable; the fingerprint covers the settings and the code, so runs never mix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import RESULTS, ROOT, write_parquet

from twinlens.ct import graph_math as gm
from twinlens.ct.audit import load, real_model
from twinlens.ct.fast import Intervener
from twinlens.ct.gates import Gates, activations_at, layer_path_gradient, path_gradient

DICTS = {
    "gemma2_clt": ("google/gemma-2-2b", "mntss/clt-gemma-2-2b-426k", "unsloth/gemma-2-2b"),
    "gemma2_plt": ("google/gemma-2-2b", "gemma", "unsloth/gemma-2-2b"),
}
KS = (3, 5, 10, 20, 30, 50, 100)
CONTEXT_SIZES = (3, 10, 30, 100)
DEV = 20  # D10 used the first 20 prompts of each family
UNSIGNED = ("graph_influence", "graddrop", "activation", "random")  # no sign to use
FROZEN = (  # everything that decides a number; hashed with D11 and in the output fingerprint
    "experiments/context_sweep.py",
    "experiments/common.py",
    "experiments/prompts_external_gemma2.json",
    "experiments/server/context.sh",
    "twinlens/ct/audit.py",
    "twinlens/ct/fast.py",
    "twinlens/ct/gates.py",
    "twinlens/ct/graph_math.py",
)
SETTINGS = ("nominate", "contexts", "greedy", "baselines", "sample", "max_nodes")


def prompts(split: str, per_family: int) -> list[dict]:
    """Prompts of one split, each with ``donors``: the other prompts of its family AND split
    with a different answer (so a dev run never touches a test prompt)."""
    data = json.loads((ROOT / "experiments" / "prompts_external_gemma2.json").read_text("utf-8"))
    out = []
    for fam, block in data["families"].items():
        rows = list(enumerate(block["prompts"]))
        rows = rows[:DEV] if split == "dev" else rows[DEV:]
        for i, p in rows[:per_family]:
            donors = [q["prompt"] for _, q in rows if q["answer_id"] != p["answer_id"]]
            out.append({"pid": f"{fam}-{i:02d}", "family": fam, "donors": donors, **p})
    return out


def d11_section(text: str) -> str | None:
    """The D11 section of DECISIONS.md (up to the next decision), or None."""
    m = re.search(r"^## D11\..*?(?=^## D(?!11\.)|\Z)", text, re.S | re.M)
    return m.group(0).strip() if m else None


def d11_config(section: str) -> dict:
    """The approved run in D11's json block: ``settings`` (SETTINGS and per_family) and
    ``revisions`` (dictionary -> Hugging Face repo -> commit)."""
    m = re.search(r"^```json\n(.*?)^```", section, re.S | re.M)
    if m is None:
        raise SystemExit("test split refused: D11 has no json block with the approved run")
    return json.loads(m.group(1))


def check_config(args, config: dict) -> None:
    run = {k: getattr(args, k) for k in (*SETTINGS, "per_family")}
    if run != config["settings"] or args.dict not in config["revisions"]:
        raise SystemExit(f"test split refused: {args.dict} {run} is not the run D11 approves")


def revisions() -> dict[str, str]:
    """Commit of every model repo in the Hugging Face cache."""
    from huggingface_hub.constants import HF_HUB_CACHE

    refs = Path(HF_HUB_CACHE).glob("models--*/refs/main")
    return {
        r.parents[1].name.removeprefix("models--").replace("--", "/"): r.read_text().strip()
        for r in sorted(refs)
    }


def fingerprint(args, root: Path = ROOT) -> str:
    """Settings and code of a run. Not in it: which prompts, the shard, the batch sizes, D11."""
    code = {f: _sha(root / f) for f in FROZEN}
    run = {k: getattr(args, k) for k in SETTINGS}
    return hashlib.sha256(json.dumps([run, code], sort_keys=True).encode()).hexdigest()[:8]


def same_environment(out: Path, run: dict) -> None:
    """Refuse to add prompts to a folder that other checkpoints or libraries wrote."""
    for f in sorted(out.glob("run_*.json")):
        old = json.loads(f.read_text("utf-8"))
        if any(old[k] != run[k] for k in ("revisions", "libs")):
            raise SystemExit(f"{f} has other checkpoints or library versions; use a new folder")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_text("utf-8").encode()).hexdigest()  # text: CRLF == LF


def check_frozen(root: Path = ROOT) -> dict:
    """Refuse the test split unless D11 was committed and pushed. burst copies no .git, so
    ``freeze_d11.py`` checks git here and leaves a stamp; the hashes tie it to these files."""
    stamp = root / "experiments" / "d11_stamp.json"
    if not stamp.exists():
        raise SystemExit("test split refused: no d11_stamp.json (run experiments/freeze_d11.py)")
    s = json.loads(stamp.read_text("utf-8"))
    if frozen_hashes(root) != s.get("sha256"):
        raise SystemExit("test split refused: D11 or the sweep code changed since the stamp")
    return s


def frozen_hashes(root: Path = ROOT) -> dict[str, str]:
    d11 = d11_section((root / "DECISIONS.md").read_text("utf-8"))
    if d11 is None:
        raise SystemExit("test split refused: DECISIONS.md has no '## D11.' section")
    return {"D11": hashlib.sha256(d11.encode()).hexdigest()} | {f: _sha(root / f) for f in FROZEN}


def stream(pid: str, name: str) -> int:
    """Seed of one named random choice for one prompt, so changing one never moves another."""
    return int.from_bytes(hashlib.sha256(f"{pid}/{name}".encode()).digest()[:4], "little")


def pick_donor(model, p: dict):
    """Donor tokens: the closest length wins, ties drawn at random."""
    n = model.ensure_tokenized(p["prompt"]).numel()
    toks = [model.ensure_tokenized(d).reshape(-1) for d in p["donors"]]
    gap = [abs(t.numel() - n) for t in toks]
    rng = random.Random(stream(p["pid"], "donor"))
    return toks[rng.choice([i for i, x in enumerate(gap) if x == min(gap)])]


def align(pos: int, n: int, n_donor: int) -> int:
    """Donor position of clean position ``pos``: BOS to BOS, the rest from the end; -1 = none."""
    if pos == 0:
        return 0
    q = pos + n_donor - n
    return q if q > 0 else -1


def engine_reference(model, base, feats, prompt, seed: int):
    """(0/1 gates, logits) of single- and multi-feature edits by ``fast.Intervener``. Call it
    outside ``real_model``: its output hook never fires there and every edit would be a no-op.
    Raises if a candidate sits at a zeroed position, where the two engines differ."""
    n_pos = model.ensure_tokenized(prompt).numel()
    zeroed = set(np.atleast_1d(np.arange(n_pos)[model.zero_positions]).tolist())
    if bad := [f for f in feats if f[1] in zeroed]:
        raise RuntimeError(f"{len(bad)} candidates at zeroed positions, e.g. {bad[0]}")
    n, rng = len(feats), np.random.default_rng(seed)
    g = torch.ones(5, n)
    for row, size in zip(g, (0, 1, 1, min(30, n), n), strict=True):
        row[torch.tensor(rng.choice(n, size, replace=False), dtype=torch.long)] = 0
    values = torch.where(g == 0, base[None].expand_as(g), torch.nan)
    ref = Intervener(model, prompt, feats).run(values)
    if not float((ref[-1] - ref[0]).abs().max()) > 1e-2:
        raise RuntimeError("the reference edits changed nothing")
    return g, ref


def check_engine(gates: Gates, reference, tol: float = 2e-2) -> float:
    """Largest logit gap between ``Gates`` and ``engine_reference``; raises above ``tol``."""
    g, ref = reference
    gap = float((gates.values(g, lambda x: x) - ref).abs().max())
    if not gap <= tol:
        raise RuntimeError(f"Gates and Intervener differ by {gap:.3g} logits")
    return gap


def check_d10(gates: Gates, feats, pid: str, metric, chunk: int, path: Path) -> dict:
    """The exact zero-ablation effects against D10's stored ones (T1, s = 0) for this prompt."""
    d = pd.read_parquet(path / f"{pid}_dose.parquet")
    d = d[(d.truth == "T1") & (d.s == 0)]
    at = {f: i for i, f in enumerate(feats)}
    edits = [
        ((int(l), int(q), int(f)), v)
        for l, q, f, v in d[["layer", "pos", "feature", "real_dm"]].itertuples(index=False)
    ]
    hit = [(at[k], v) for k, v in edits if k in at]
    if len(hit) < 10:
        raise RuntimeError(f"{pid}: only {len(hit)} of {len(d)} D10 edits are candidates here")
    rows = torch.ones(len(hit) + 1, gates.n)
    rows[torch.arange(len(hit)), [i for i, _ in hit]] = 0
    v = gates.values(rows, metric, chunk).numpy()
    gap = float(np.abs((v[:-1] - v[-1]) - np.array([x for _, x in hit])).max())
    if not gap <= 0.02:
        raise RuntimeError(f"{pid}: exact effects differ from D10 by up to {gap:.3g}")
    return {"n": len(hit), "of": len(d), "max_gap": gap}


def draw_contexts(pool, n: int, contexts: int, seed: int) -> list[list[int]]:
    """Random pool subsets, sizes cycling through CONTEXT_SIZES but at most half the pool. Each
    draw orders all ``n`` candidates, so two pools of one prompt get the same order."""
    rng, pool, out = np.random.default_rng(seed), np.asarray(pool), []
    for r in range(contexts):
        size = min(CONTEXT_SIZES[r % len(CONTEXT_SIZES)], len(pool) // 2)
        out.append(pool[np.argsort(rng.random(n)[pool])[:size]].tolist())
    return out


def marginals(gates, pool, metric, contexts, chunk: int, dense: bool) -> np.ndarray:
    """[contexts, pool] marginal of each pool feature given the others in each context T: only T
    on, or (``dense``) only T off. A feature that is itself in T is toggled against T minus it."""
    out = np.zeros((len(contexts), len(pool)))
    for r, T in enumerate(contexts):
        S = torch.full((gates.n,), float(dense))
        S[T] = 1 - float(dense)
        rows = S.repeat(len(pool) + 1, 1)
        rows[torch.arange(len(pool)), pool] = 1 - S[pool]  # toggle one feature per row
        v = gates.values(rows, metric, chunk).numpy()
        out[r] = (v[:-1] - v[-1]) * np.where(S[pool].numpy() > 0, -1, 1)
    return out


def greedy(gates, pool, metric, k: int, chunk: int) -> list[int]:
    """Forward selection on the keep value from the empty circuit: a reference, not a method."""
    S, chosen = torch.zeros(gates.n), []
    for _ in range(min(k, len(pool))):
        rest = [i for i in pool if i not in chosen]
        rows = S.repeat(len(rest), 1)
        rows[torch.arange(len(rest)), rest] = 1
        chosen.append(rest[int(gates.values(rows, metric, chunk).argmax())])
        S[chosen[-1]] = 1
    return chosen


def run_prompt(model, p: dict, args) -> dict[str, pd.DataFrame]:
    from circuit_tracer import attribute

    t = {}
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
    acts = acts.float()
    graph = {
        "graph_influence": gm.node_influence(g).float(),  # unsigned by construction
        "graph_total": acts * torch.as_tensor(gm.total_effects(g)),
        "graph_direct": gm.direct_contributions(g).float(),
    }
    n_active = len(g.active_features)
    del g
    t["graph"] = time.time() - t0
    a, _c = p["answer_id"], p["contrast_id"]

    def metric(lg):
        return lg[:, a] - lg.mean(-1)

    out = {"scores": [], "sample": [], "circuits": []}
    donor = pick_donor(model, p)
    n_pos = model.ensure_tokenized(p["prompt"]).numel()
    src = [align(i, n_pos, donor.numel()) for i in range(n_pos)]
    _, donor_emb = activations_at(model, donor, feats[:0])
    _, emb = activations_at(model, p["prompt"], feats[:0])
    # One corrupted endpoint for the EAP-IG path and the resample baseline: the donor's
    # embeddings on this prompt's positions (the donor run itself when the lengths match).
    start = torch.stack([donor_emb[s] if s >= 0 else emb[i] for i, s in enumerate(src)])
    donor_acts, _ = activations_at(model, p["prompt"], feats, embed=start)
    bases = {"zero": torch.zeros(len(feats)), "resample": donor_acts}
    refs = {}
    if args.check:
        refs = {
            k: engine_reference(model, bases[k], feats, p["prompt"], stream(p["pid"], "engine"))
            for k in args.baselines
        }

    with real_model(model):
        # gradients with nothing ablated depend on no baseline: computed once
        t0 = time.time()
        free = Gates(model, p["prompt"], feats)
        ts = ((torch.arange(5) + 0.5) / 5)[:, None, None]
        unit = {
            "atp_clean": free.unit_gradient(metric)[0],
            # with baseline zero: donor-path gradient times the change from zero, not EAP-IG proper
            "eapig_inputs": free.unit_gradient(metric, embed=start + ts * (emb - start)).mean(0),
        }
        t["unit"] = time.time() - t0
        t0 = time.time()
        # Own-layer drop leaves a feature's gradient intact here (its write is added after the
        # cut), so the mean runs over all layers; AtP* divides by L - 1 because it is 0 there.
        drops = free.unit_gradient(metric, drop=torch.arange(model.cfg.n_layers))
        t["graddrop"] = time.time() - t0
        for name in args.baselines:
            shared = graph, unit, drops, refs.get(name)
            info = {"pid": p["pid"], "family": p["family"], "baseline": name}
            info |= {"n_active": n_active, "n_pos": n_pos, "donor_n_pos": donor.numel()}
            info["donor"] = json.dumps(donor.tolist())
            info |= {f"t_{k}": v for k, v in t.items()}
            res = run_baseline(model, p, args, feats, acts, bases[name], shared, metric, info)
            for k, df in res.items():
                out[k].append(df)
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def run_baseline(model, p, args, feats, acts, base, shared, metric, info):
    graph, unit, drops, reference = shared
    n, a, c = len(feats), p["answer_id"], p["contrast_id"]
    gates = Gates(model, p["prompt"], feats, base)
    one, zero = torch.ones(n), torch.zeros(n)
    t0 = time.time()
    if args.check:
        info["gap_engine"] = check_engine(gates, reference)
        print(f"{p['pid']} {info['baseline']}: Gates = Intervener, gap {info['gap_engine']:.2g}")
        if info["baseline"] == "zero" and args.d10:
            print(
                p["pid"],
                "vs D10:",
                check_d10(gates, feats, p["pid"], metric, args.chunk, RESULTS / args.d10),
                flush=True,
            )
    t = {"check": time.time() - t0}

    ref = gates.values(one[None], lambda x: x)
    logp = ref.log_softmax(-1)

    def full(lg):  # m, answer - contrast, KL(clean || edited), answer is top-1
        q = lg.log_softmax(-1)
        kl = (logp.exp() * (logp - q)).sum(-1)
        return torch.stack([metric(lg), lg[:, a] - lg[:, c], kl, (lg.argmax(-1) == a).float()], -1)

    t0 = time.time()
    da = acts - base  # what restoring the feature from its baseline changes
    scores = {k: s * da / acts for k, s in graph.items()}
    scores["graph_influence"] = scores["graph_influence"].abs()
    scores |= {k: u * da for k, u in unit.items()}
    scores["graddrop"] = (drops * da).abs().mean(0)
    scores["atp_base"] = gates.gradient(zero, metric)
    for steps in (5, 20):
        scores[f"path{steps}"] = path_gradient(gates, metric, steps)
    scores["layer_ig5"] = layer_path_gradient(gates, metric, 5)
    scores["activation"] = da.abs()
    scores = {k: s.numpy() for k, s in scores.items()}
    t["grad"] = time.time() - t0

    # Every cheap score nominates its top features; the exact ones and greedy only rank the pool,
    # and `random` is drawn after it. `nominated_by` lets the analysis restrict the pool.
    by: dict[int, list[str]] = {}
    for k, s in scores.items():
        top = {*np.argsort(-np.abs(s))[: args.nominate], *np.argsort(-s)[: args.nominate]}
        for i in top:
            by.setdefault(int(i), []).append(k)
    pool = sorted(by)
    np_ = len(pool)
    rng = np.random.default_rng(stream(p["pid"], "random"))
    scores["random"] = rng.standard_normal(n)
    ends = gates.values(torch.stack([one, zero]), full, args.chunk).numpy()

    t0 = time.time()
    rows = one.repeat(np_, 1)
    rows[torch.arange(np_), pool] = 0
    ex = {"exact_clean": ends[0, 0] - gates.values(rows, metric, args.chunk).numpy()}
    t["exact"] = time.time() - t0
    t0 = time.time()
    rows = zero.repeat(np_, 1)
    rows[torch.arange(np_), pool] = 1
    ex["exact_restore"] = gates.values(rows, metric, args.chunk).numpy() - ends[1, 0]
    contexts = draw_contexts(pool, n, args.contexts, stream(p["pid"], "contexts"))
    sparse = marginals(gates, pool, metric, contexts, args.chunk, dense=False)
    dense = marginals(gates, pool, metric, contexts, args.chunk, dense=True)
    ex["exact_ctx"], ex["exact_dense"] = sparse.mean(0), dense.mean(0)
    t["ctx"] = time.time() - t0

    table = {k: s[pool] for k, s in scores.items()} | ex
    circuits, sets = [], []

    def add(name, sign, order, ks):
        for k in (k for k in ks if k <= len(order)):
            keep, remove = zero.clone(), one.clone()
            keep[order[:k]], remove[order[:k]] = 1, 0
            for kind, row in (("keep", keep), ("remove", remove)):
                circuits.append({"score": name, "sign": sign, "k": k, "kind": kind})
                sets.append(row)

    t0 = time.time()
    for name, s in table.items():
        for sign, key in (("signed", s), ("abs", np.abs(s))):
            if name in UNSIGNED and sign == "signed":
                continue
            add(name, sign, [pool[i] for i in np.argsort(-key, kind="stable")], KS)
    if args.greedy:
        order = greedy(gates, pool, metric, args.greedy, args.chunk)
        add("greedy", "signed", order, [k for k in KS if k <= args.greedy])
    t["greedy"] = time.time() - t0
    t0 = time.time()
    res = gates.values(torch.stack(sets), full, args.chunk).numpy()
    t["circuits"] = time.time() - t0

    # unselected sample: is the gradient wrong where effects are large, and is it saturation?
    smp = sorted(random.Random(stream(p["pid"], "sample")).sample(range(n), min(args.sample, n)))
    off, half = one.repeat(len(smp), 1), one.repeat(len(smp), 1)
    off[torch.arange(len(smp)), smp], half[torch.arange(len(smp)), smp] = 0, 0.5
    v_off = gates.values(off, metric, args.chunk).numpy()
    v_half = gates.values(half, metric, args.chunk).numpy()

    cols = ["m", "dld", "kl", "top1"]
    info = info | {"n_cand": n, "n_pool": np_} | {f"t_{k}": v for k, v in t.items()}
    info |= {f"full_{q}": ends[0, i] for i, q in enumerate(cols)}
    info |= {f"none_{q}": ends[1, i] for i, q in enumerate(cols)}
    cdf = pd.concat([pd.DataFrame(circuits), pd.DataFrame(res, columns=cols)], axis=1)

    def describe(ix):
        f = np.array([feats[i] for i in ix])
        d = {"pid": p["pid"], "baseline": info["baseline"]}
        d |= {"layer": f[:, 0], "pos": f[:, 1], "feature": f[:, 2]}
        return pd.DataFrame(d | {"act": acts[ix].numpy(), "base": base[ix].numpy()})

    ctx = {f"ctx{r}": x for r, x in enumerate(sparse)} | {
        f"dense{r}": x for r, x in enumerate(dense)
    }
    smp_df = describe(smp).assign(
        exact=ends[0, 0] - v_off,
        half=ends[0, 0] - v_half,
        **{k: s[smp] for k, s in scores.items()},
    )
    return {
        "scores": describe(pool).assign(
            nominated_by=[",".join(by[i]) for i in pool], **table, **ctx
        ),
        "sample": smp_df,
        "circuits": cdf.assign(**info),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dict", choices=list(DICTS), required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--per-family", type=int, default=100)
    ap.add_argument("--nominate", type=int, default=30)
    ap.add_argument("--contexts", type=int, default=8, help="multiple of 4: one per size")
    ap.add_argument("--greedy", type=int, default=10, help="K of the greedy reference, 0 = off")
    ap.add_argument("--baselines", nargs="+", default=["zero", "resample"])
    ap.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--max-nodes", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=16)
    args = ap.parse_args()
    if args.contexts <= 0 or args.contexts % len(CONTEXT_SIZES):
        ap.error("--contexts must cover every context size equally often")
    stamp = config = None
    if args.split == "test":
        stamp = check_frozen()
        config = d11_config(d11_section((ROOT / "DECISIONS.md").read_text("utf-8")))
        check_config(args, config)
    args.check = True  # first prompt of the run only
    args.d10 = {"gemma2_clt": "raw_d10_clt", "gemma2_plt": "raw_d10_plt"}[args.dict]
    if stamp:
        args.d10 = None  # D10 has no test prompts
    out = RESULTS / "context" / f"{args.dict}_{args.split}_{fingerprint(args)}"
    out.mkdir(parents=True, exist_ok=True)
    shard, of = args.shard
    name, tc, hf = DICTS[args.dict]
    model = load(name, tc, hf_model=hf)
    revs = revisions()
    if config and revs != config["revisions"][args.dict]:
        raise SystemExit(f"test split refused: D11 names other checkpoints than {revs}")
    libs = ("torch", "circuit-tracer", "transformer-lens", "transformers", "numpy")
    run = vars(args) | {"d11": stamp, "revisions": revs, "libs": {k: version(k) for k in libs}}
    same_environment(out, run)
    (out / f"run_{shard}of{of}.json").write_text(json.dumps(run, indent=1))
    for p in model.parameters():
        p.requires_grad_(False)
    for p in prompts(args.split, args.per_family)[shard::of]:
        if (out / f"{p['pid']}_circuits.parquet").exists():
            continue
        t = time.time()
        res = run_prompt(model, p, args)
        args.check = False
        for kind in ("scores", "sample", "circuits"):  # circuits last: marks the prompt done
            write_parquet(res[kind], out / f"{p['pid']}_{kind}.parquet")
        print(f"{p['pid']}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
