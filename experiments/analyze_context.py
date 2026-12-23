"""Read a context sweep: which score selects faithful circuits, and is each score reliable?

    python experiments/analyze_context.py experiments/results/context/<run folder>

Loss of a circuit S of size K, both 0 at best and 1 for the empty circuit:
  keep    |m(S on, rest off) - m(clean)| / |m(clean) - m(none)|
  remove  |m(S off, rest on) - m(none)|  / |m(clean) - m(none)|
Prompts with m(clean) - m(none) < 0.5 are left out: signed scores look for features that support the
answer. ``loss`` is capped at 1, ``raw`` is not.

D11's contrasts are read on ``--baseline``. For a test run the settings come from D11's json block;
D11's density rule is read on its own dev pilot only, any other dev run needs ``--where``.
"""

from __future__ import annotations

import argparse
import json
import re
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
from common import RESULTS, ROOT
from scipy.stats import spearmanr

MIN_GAP = 0.5
KEY = ["pid", "family", "baseline"]
MAIN_KS = (10, 20, 30)  # D11: up to ``nominate``
KS = (3, 5, 10, 20, 30, 50, 100)  # every size the sweep stores
MARGIN, ALPHA = 0.05, 0.05
FAMILIES = ["ioi", "sva", "factual"]
CONTROL = "random"  # D11's positive control
SHARDS = 12  # D11: a full run is cut in 12; the json names how many of them a dictionary runs
MORE = 8  # D11: draws of the larger interior score, the first two are those of ``exact_on<P>``
MAX_FAILED = 5  # D11: more prompts that cannot be run than this = no verdict
WITHHELD = "no verdict: insensitive loss"
AVERAGE = "equal when pooled, a part is flagged"
MIN_PART = 8  # D11: a family with fewer prompts can raise no flag
KINDS = ("keep", "remove")
# D11's matched end: each half of the loss with the end whose background it is measured in
MATCHED = {"keep": ("exact_restore", "signed"), "remove": ("exact_clean", "signed")}
Arm = tuple[str, str]  # (score, sign)


def read(folder: Path, kind: str) -> pd.DataFrame:
    return pd.concat(map(pd.read_parquet, sorted(folder.glob(f"*_{kind}.parquet"))))


def losses(c: pd.DataFrame) -> pd.DataFrame:
    """``c`` with ``raw`` and ``loss`` (= raw capped at 1), without small gaps."""
    gap = c.full_m - c.none_m
    end = np.where(c.kind == "keep", c.full_m, c.none_m)
    raw = (c.m - end).abs() / gap
    raw = raw.where(np.isfinite(raw))  # never a capped loss of 1
    return c.assign(raw=raw, loss=raw.clip(upper=1))[gap >= MIN_GAP]


def paired(c: pd.DataFrame, a: str, b: str, sign: str = "signed") -> pd.DataFrame:
    """Per prompt, loss of score ``a`` minus loss of ``b`` (above 0: ``b`` is better)."""
    ix = [*KEY, "kind", "k"]
    t = c[(c.sign == sign) & c.score.isin([a, b])].pivot(index=ix, columns="score", values="loss")
    return (t[a] - t[b]).rename("diff").dropna().reset_index()


def contrasts(where: str | None, more: bool = False) -> dict[str, tuple[Arm, Arm]]:
    """D11's differences L(first) - L(second): "context" is primary, absent when no density is
    readable (``where`` None); the last is the positive control; the others are one family.
    ``more``: the run has the score of ``MORE`` draws (donor baseline only)."""
    clean, both = ("exact_clean", "signed"), ("exact_ends", "signed")
    first = {"context": (both, (f"exact_{where}", "signed"))} if where else {}
    last = {"more draws": (both, (f"exact_{where}x{MORE}", "signed"))} if where and more else {}
    return first | {
        "context, one end": (clean, both),
        "approximation": (("atp_clean", "signed"), clean),
        "sign": (("exact_clean", "abs"), clean),
        "cheap": (("path20", "signed"), both),
        "graph": (("atp_clean", "signed"), ("graph_total", "signed")),
        **last,
        CONTROL: (("random", "abs"), both),
    }


def cells(arms: list[Arm]) -> list[tuple]:
    return [(*a, kind, k) for a in arms for kind in ("keep", "remove") for k in MAIN_KS]


def status(c: pd.DataFrame, run: pd.Series, arms: list[Arm]) -> pd.Series:
    """Why each prompt of ``run`` (pid -> family) is in or out of D11's contrasts; ``c`` holds one
    baseline."""
    if extra := sorted(set(zip(c.pid, c.family, strict=True)) - set(run.items())):
        raise SystemExit(f"prompts that are not in this run: {extra}")
    out, need = {}, set(cells(arms))
    for pid in run.index:
        d = c[c.pid == pid]
        if d.empty:
            out[pid] = "missing output"
            continue
        ends = d[["full_m", "none_m", "reach_m"]].drop_duplicates()
        if len(ends) > 1 or not np.isfinite(ends.to_numpy()).all():
            out[pid] = "not finite" if len(ends) == 1 else "endpoints disagree"
            continue
        gap = float(ends.full_m.iloc[0] - ends.none_m.iloc[0])
        at = pd.MultiIndex.from_frame(d[["score", "sign", "kind", "k"]])
        if gap < MIN_GAP:
            out[pid] = "reversed gap" if gap <= -MIN_GAP else "small gap"
        elif need - set(at):
            out[pid] = "missing circuit"
        else:
            out[pid] = "included" if np.isfinite(d.m[at.isin(need)]).all() else "not finite"
    return pd.Series(out)


def wide(c: pd.DataFrame, arms: list[Arm], value: str = "loss") -> pd.DataFrame:
    """[prompt, (score, sign, kind, k)] of the included prompts of one baseline."""
    ix = ["score", "sign", "kind", "k"]
    t = c.pivot(index=["pid", "family"], columns=ix, values=value)[cells(arms)]
    if not np.isfinite(t.to_numpy()).all():
        raise ValueError("included prompts must have every cell")
    return t


def per_arm(t: pd.DataFrame) -> pd.DataFrame:
    """L of D11: mean over the columns (keep / remove and K) of each arm."""
    return t.T.groupby(level=["score", "sign"], sort=False).mean().T


def differences(level: pd.DataFrame, todo: dict[str, tuple[Arm, Arm]]) -> pd.DataFrame:
    return pd.DataFrame({k: level[x] - level[y] for k, (x, y) in todo.items()})


def boot_families(d: pd.DataFrame, cluster: pd.Series, n: int, seed: int = 0) -> dict:
    """Family -> [n, columns] means of ``d`` over its resampled clusters, one set of draws for all
    columns. One cluster per prompt = the plain bootstrap of prompts."""
    if not cluster.index.equals(d.index) or cluster.isna().any():
        raise ValueError("every prompt needs a cluster")
    if not np.isfinite(d.to_numpy()).all():
        raise ValueError("differences must be finite")
    rng, out = np.random.default_rng(seed), {}
    for f, g in d.groupby("family"):
        parts = g.groupby(cluster.loc[g.index].to_numpy())
        sums, sizes = parts.sum().to_numpy(), parts.size().to_numpy()
        ix = rng.integers(len(sizes), size=(n, len(sizes)))
        out[f] = sums[ix].sum(1) / sizes[ix].sum(1, keepdims=True)
    return out


def boot_means(d: pd.DataFrame, cluster: pd.Series, n: int, seed: int = 0) -> np.ndarray:
    """[n, columns] pooled means; each family keeps its share of the prompts in every resample."""
    share = d.groupby("family").size() / len(d)
    return sum(share[f] * b for f, b in boot_families(d, cluster, n, seed).items())


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    steps = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(steps, 1)[np.argsort(order)]


def verdict(mean: float, p_zero: float, p_same: float) -> str:
    """The three cases exclude each other: a real but small difference is never a finding."""
    if p_same < ALPHA:
        return "no difference worth having"
    if p_zero < ALPHA and abs(mean) >= MARGIN:
        return "matters" if mean > 0 else "opposite"
    return "undecided"


def tail(hits: np.ndarray) -> np.ndarray:
    return (hits.sum(0) + 1) / (len(hits) + 1)


def p_zero(b: np.ndarray) -> np.ndarray:
    """Two-sided bootstrap p against 0 of each column of the resampled means ``b``."""
    return np.minimum(2 * np.minimum(tail(b <= 0), tail(b >= 0)), 1)


def decide(
    d: pd.DataFrame, cluster: pd.Series, n: int = 10_000, alone: tuple[str, ...] = ()
) -> pd.DataFrame:
    """One row per contrast (columns of ``d``, per-prompt differences without NaN).

    ``p_zero`` two-sided against 0 and ``p_same`` the larger of the two one-sided p against
    -/+ MARGIN, both read off the tails of the percentile bootstrap; Holm over the columns not in
    ``alone``, for each of the two apart. The intervals are not corrected. ``general``: all three
    families are there with the sign of the pooled mean (only meant for a difference)."""
    b = boot_means(d, cluster, n)
    out = pd.DataFrame({"mean": d.mean(), "sd": d.std(), "prompts": len(d)})
    for name, level in (("95", 2.5), ("90", 5)):
        out[f"lo{name}"], out[f"hi{name}"] = np.percentile(b, [level, 100 - level], axis=0)
    out["p_zero"] = p_zero(b)
    out["p_same"] = np.maximum(tail(b <= -MARGIN), tail(b >= MARGIN))
    family = ~out.index.isin(alone)
    for p in ("p_zero", "p_same"):
        out.loc[family, p] = holm(out.loc[family, p].to_numpy())
    fam = d.groupby("family").mean().reindex(FAMILIES)
    out["general"] = (np.sign(fam) == np.sign(d.mean())).all()
    out["verdict"] = [verdict(*x) for x in out[["mean", "p_zero", "p_same"]].to_numpy()]
    return out


def withhold(r: pd.DataFrame, both_lost: pd.Series, control: str) -> pd.DataFrame:
    """No equivalence from a loss that cannot tell: the positive control does not matter, or both
    raw losses are >= 1 in over half of the contrast's paired cells."""
    deaf = (r.verdict == verdict(0, 1, 0)) & ((both_lost[r.index] > 0.5) | (control != "matters"))
    return r.assign(both_lost=both_lost, verdict=r.verdict.mask(deaf, WITHHELD))


def parts(d: pd.DataFrame, kinds: dict[str, pd.DataFrame], n: int) -> pd.DataFrame:
    """Each contrast (column of ``d``) in its parts: the families, and keep / remove where ``kinds``
    has them. ``p_holm``: against 0, Holm over the parts of that contrast. ``differs``: that p is
    below ALPHA and the mean of the part is at least MARGIN in size. A family with fewer than
    ``MIN_PART`` prompts cannot raise a flag (two prompts of one sign would give the smallest p
    there is): it stays among the parts with p = 1."""
    size = d.groupby("family").size().reindex(FAMILIES, fill_value=0)
    fam, rows = boot_families(d, own(d), n), []
    fam = {f: fam[f] if size[f] >= MIN_PART else np.zeros((n, d.shape[1])) for f in FAMILIES}
    half = {k: boot_means(x, own(x), n) for k, x in kinds.items()}
    for j, name in enumerate(d):
        of = d[name].groupby("family").mean().reindex(FAMILIES)
        found = [(f, of[f], b[:, j]) for f, b in fam.items()]
        for k, x in kinds.items():
            if name in x:
                found.append((k, x[name].mean(), half[k][:, list(x).index(name)]))
        p = holm(p_zero(np.column_stack([b for *_, b in found])))
        rows += [
            {"contrast": name, "part": part, "mean": mean, "p_holm": q}
            for (part, mean, _), q in zip(found, p, strict=True)
        ]
    out = pd.DataFrame(rows).set_index(["contrast", "part"])
    return out.assign(differs=(out.p_holm < ALPHA) & (out["mean"].abs() >= MARGIN))


def average_only(r: pd.DataFrame, by_part: pd.DataFrame) -> pd.DataFrame:
    """An equivalence with a flagged part gets a weaker word. The flag is a caution, no finding: it
    shows neither that the part differs from the others nor that it is not equivalent."""
    differs = by_part.differs.groupby(level="contrast").any()[r.index]
    return r.assign(verdict=r.verdict.mask((r.verdict == verdict(0, 1, 0)) & differs, AVERAGE))


def by_family(d: pd.DataFrame, cluster: pd.Series, n: int) -> pd.DataFrame:
    """Mean and 90% interval of every contrast within each family."""
    b = boot_families(d, cluster, n)
    rows = {}
    for f, g in d.groupby("family"):
        lo, hi = np.percentile(b[f], [5, 95], axis=0)
        for j, k in enumerate(d):
            rows[k, f] = {"prompts": len(g), "mean": g[k].mean(), "lo90": lo[j], "hi90": hi[j]}
    return pd.DataFrame(rows).T


def sources() -> dict[str, str]:
    """Template of each prompt: its BLiMP paradigm or relation. IOI has one source for all
    prompts, so there each prompt stands for itself."""
    data = json.loads((ROOT / "experiments" / "prompts_external_gemma2.json").read_text("utf-8"))
    rows = [
        (f"{f}-{i:02d}", f, p)
        for f, b in data["families"].items()
        for i, p in enumerate(b["prompts"])
    ]
    return {pid: pid if f == "ioi" else p["source"] for pid, f, p in rows}


def pick_density(s: pd.DataFrame, baseline: str, least: float = 0.5) -> str | None:
    """D11's rule for the context score: 50% on if two draws agree there, else the better of 10%
    and 90%, else None (unreadable). A constant draw ranks nothing: agreement 0."""
    d = s[s.baseline == baseline]
    agree = {}
    for w in ("on50", "on10", "on90"):
        if len(draws(d, w)) != 2 or not np.isfinite(d[draws(d, w)].to_numpy()).all():
            raise SystemExit(f"D11's rule needs two finite draws at {w}")
        agree[w] = reliability(d, w).agree.fillna(0).mean()
    print(
        f"\nmean agreement of two draws, {baseline}: { {k: round(v, 3) for k, v in agree.items()} }"
    )
    best = "on50" if agree["on50"] >= least else max(("on10", "on90"), key=agree.get)
    return best if agree[best] >= least else None


def lock(run: dict) -> dict[str, str]:
    """Hashes of D11 and of the sweep code that ``run`` was started under (none on the dev split);
    not of the analysis, which decides no result file."""
    from context_sweep import ANALYSIS

    sha = (run.get("d11") or {}).get("sha256", {})
    return {k: v for k, v in sha.items() if k not in ANALYSIS}


def failures(text: str, name: str, wanted: pd.Series) -> dict[str, str]:
    """Prompts of dictionary ``name`` that could not be run (pid -> reason): the json block of the
    section D11b of DECISIONS.md, where what happens after the lock is written."""
    part = re.search(r"^## D11b\..*?(?=^## |\Z)", text.replace("\r\n", "\n"), re.S | re.M)
    block = part and re.search(r"^```json\n(.*?)^```", part.group(0), re.S | re.M)
    out = json.loads(block.group(1)).get("failed", {}).get(name, {}) if block else {}
    if odd := sorted(set(out) - set(wanted.index)):
        raise SystemExit(f"D11b lists prompts that are not in this run: {odd}")
    return out


def manifest(folder: Path) -> tuple[dict, pd.Series]:
    """Settings of the run and every prompt it should have (pid -> family), from its settings and
    not from the folder's name or the files it left."""
    from context_sweep import SETTINGS, prompts

    runs = [json.loads(f.read_text("utf-8")) for f in sorted(folder.glob("run_*.json"))]
    same = ("dict", "split", "per_family", *SETTINGS, "revisions", "libs")
    # .get: the pilot that chose P is older than the settings of the ``MORE`` draws
    if len({json.dumps([[r.get(k) for k in same], lock(r)], sort_keys=True) for r in runs}) != 1:
        raise SystemExit(f"{folder}: its run_*.json files are not of one run and environment")
    ps = prompts(runs[0]["split"], runs[0]["per_family"])
    if len({json.dumps((r.get("d11") or {}).get("sha256"), sort_keys=True) for r in runs}) != 1:
        runs[0]["mixed"] = True  # the analysis file changed between shards: said by ``approved``
    return runs[0], pd.Series({p["pid"]: p["family"] for p in ps})


def complete(raw, s, sample, wanted, failed, n_sample: int) -> None:
    """Refuse a run that is not whole, before anything about its results is printed: every prompt
    in both baselines and all three files, each file with the rows its own counts promise."""
    want = {(p, b) for p in wanted.index if p not in failed for b in ("resample", "zero")}
    first = raw.drop_duplicates(["pid", "baseline"]).set_index(["pid", "baseline"])
    for name, d in (("circuits", raw), ("scores", s), ("sample", sample)):
        there = set(zip(d.pid, d.baseline, strict=True))
        if odd := sorted({p for p, _ in there} & set(failed)):
            raise SystemExit(f"D11b calls prompts failed that have output: {odd}")
        if there != want:
            left, odd = sorted(want - there), sorted(there - want)
            raise SystemExit(
                f"{name}: not finished: {len(left)} missing {left[:5]}, not of it {odd}"
            )
        key = ["score", "sign", "k", "kind"] if name == "circuits" else ["layer", "pos", "feature"]
        if d.duplicated(["pid", "baseline", *key]).any():
            raise SystemExit(f"{name}: rows are there twice")
        size = d.groupby(["pid", "baseline"]).size()
        if name == "scores":
            right = first.n_pool
        elif name == "sample":
            right = first.n_cand.clip(upper=n_sample)
        else:  # every score of the baseline, kept and removed, at every K its pool can fill
            arms = d[["baseline", "score", "sign"]].drop_duplicates().baseline.value_counts()
            right = first.n_pool.map(lambda n: 2 * sum(k <= n for k in KS))
            right = right * right.index.get_level_values("baseline").map(arms)
        if bad := sorted(size.index[size != right.loc[size.index]]):
            raise SystemExit(f"{name}: damaged, wrong number of rows: {bad[:5]}")
    info = [x for x in raw if x.startswith(("full_", "none_", "reach_", "n_"))] + ["donor"]
    if (raw.groupby(["pid", "baseline"])[info].nunique(dropna=False) > 1).any(axis=None):
        raise SystemExit("circuits: one prompt with two sets of endpoints")


def approved(run: dict, wanted: pd.Series) -> tuple[dict, pd.Series]:
    """D11's ``analysis`` block and the prompts it approves: those of shards 0..m-1 of ``SHARDS``.
    Refuses unless D11 and the code are the frozen ones and ``run`` is the run D11 approves."""
    from context_sweep import check_config, check_frozen, d11_config, d11_section

    now = check_frozen()
    if lock(run) != lock({"d11": now}):
        raise SystemExit("the run was made under another D11 or other sweep code than the stamp's")
    if run.get("mixed") or (run.get("d11") or {}).get("sha256") != now.get("sha256"):
        print("NOTE: the analysis file changed after the run was started; D11b must say why")
    config = d11_config(d11_section((ROOT / "DECISIONS.md").read_text("utf-8")))
    check_config(argparse.Namespace(**run), config)
    for what, want in (("revisions", config["revisions"][run["dict"]]), ("libs", config["libs"])):
        if run[what] != want:
            raise SystemExit(f"{what} {run[what]} are not the ones D11 names: {want}")
    m = config.get("shards", {}).get(run["dict"])
    if type(m) is not int or not 1 <= m <= SHARDS:
        raise SystemExit(f"D11 must name the shards of {run['dict']} as 1 to {SHARDS}, not {m}")
    kept = wanted[np.arange(len(wanted)) % SHARDS < m]  # the union of prompts[i::SHARDS], i < m
    print(f"D11: shards 0..{m - 1} of {SHARDS}, {len(kept)} of {len(wanted)} prompts")
    return config["analysis"], kept


def endpoints(c: pd.DataFrame) -> pd.DataFrame:
    """What the background alone costs, by family and by whether the donor has the prompt's
    length: R = |reach - full| / gap, 0 when all ranked candidates together restore the prompt."""
    e = c.drop_duplicates("pid")
    e = e.assign(R=(e.reach_m - e.full_m).abs() / (e.full_m - e.none_m), length="any length")
    split = np.where(e.n_pos == e.donor_n_pos, "same length", "other length")
    g = pd.concat([e, e.assign(length=split)]).groupby(["family", "length"])
    return pd.DataFrame(
        {
            "prompts": g.size(),
            "R": g.R.median(),
            "R max": g.R.max(),
            "R >= 1": g.R.agg(lambda r: (r >= 1).mean()),
            "none_kl": g.none_kl.median(),
            "donors": g.donor.nunique(),
            "most used": g.donor.agg(lambda x: x.value_counts().max()),
        }
    )


def sensitivity(c: pd.DataFrame, pair: dict, arms: list[Arm], n: int) -> pd.DataFrame:
    """The first contrast under other losses; ``reach`` measures keep against the circuit of all
    ranked candidates (no bound: a smaller circuit can do better), on prompts where that is at
    least MIN_GAP away from the empty circuit."""
    loss, raw = wide(c, arms), wide(c, arms, "raw")
    far = c[(c.reach_m - c.none_m).abs() >= MIN_GAP]
    near = ((far.m - far.reach_m).abs() / (far.reach_m - far.none_m).abs()).clip(upper=1)
    views = {
        "as in D11": loss,
        "keep": loss.xs("keep", axis=1, level="kind", drop_level=False),
        "remove": loss.xs("remove", axis=1, level="kind", drop_level=False),
        "uncapped": raw,
    }
    if len(far):
        keep = far.assign(near=near)
        views["keep, reach prompts"] = views["keep"].loc[wide(keep, arms).index]
        views["keep against reach"] = wide(keep, arms, "near").xs(
            "keep", axis=1, level="kind", drop_level=False
        )
    rows = {}
    for name, t in views.items():
        d = differences(per_arm(t), pair)
        b = boot_means(d, own(d), n)[:, 0]
        lo, hi = np.percentile(b, [2.5, 97.5])
        rows[name] = {"prompts": len(d), "mean": d.iloc[:, 0].mean(), "lo95": lo, "hi95": hi}
    return pd.DataFrame(rows).T


def views(c: pd.DataFrame, where: str, n: int) -> str:
    """The primary contrast, the matched end and matching on D11's prompts with one thing changed:
    the measure (logit difference to the contrast token, KL to the clean run), K, or the density.
    A measure needs a gap in its own right direction, so each comes with m on the same prompts;
    ``measure flag``: C under it has the other sign than m there and an interval without 0."""
    c = c.assign(gap_m=c.full_m - c.none_m, gap_dld=c.full_dld - c.none_dld)
    c = c.assign(gap_kl=c.none_kl - c.full_kl)
    inner, both = (f"exact_{where}", "signed"), ("exact_ends", "signed")

    def table(value: str, sizes: tuple[int, ...], inner: Arm, pids=None) -> pd.DataFrame | None:
        x = (c[value] - c[f"full_{value}"].where(c.kind == "keep", c[f"none_{value}"])).abs()
        d = c.assign(x=(x / c[f"gap_{value}"]).clip(upper=1))
        d = d[d[f"gap_{value}"] >= (0.1 if value == "kl" else MIN_GAP)]
        if pids is not None:
            d = d[d.pid.isin(pids)]
        ix = ["score", "sign", "kind", "k"]
        t = d.pivot(index=["pid", "family"], columns=ix, values="x")
        arms = dict.fromkeys((inner, both, *MATCHED.values()))
        need = [(*a, kind, k) for a in arms for kind in KINDS for k in sizes]
        if t.empty or any(q not in t for q in need):
            return None
        t = t[need].dropna()
        of = {(a, kind): t[a][kind].mean(axis=1) for a in arms for kind in KINDS}
        out = {"context": sum(of[both, q] - of[inner, q] for q in KINDS) / 2}
        out |= {f"matched end, {q}": of[MATCHED[q], q] - of[inner, q] for q in KINDS}
        swap = [
            of[MATCHED[o], q] - of[MATCHED[q], q] for q, o in zip(KINDS, KINDS[::-1], strict=True)
        ]
        return pd.DataFrame(out | {"matching": sum(swap) / 2}) if len(t) else None

    todo = {"as in D11": table("m", MAIN_KS, inner)}
    for value in ("dld", "kl"):
        todo[value] = d = table(value, MAIN_KS, inner)
        pids = [] if d is None else d.index.get_level_values("pid")
        todo[f"m, prompts of {value}"] = table("m", MAIN_KS, inner, pids)
    todo |= {f"K = {k}": table("m", (k,), inner) for k in KS}
    for w in ("on10", "on50", "on90"):
        if w != where:
            todo[w] = table("m", MAIN_KS, (f"exact_{w}", "signed"))
    rows = {k: intervals(d, own(d), n) for k, d in todo.items() if d is not None}
    out = pd.concat({k: x.assign(prompts=len(todo[k])) for k, x in rows.items()}).round(3)
    lines = [out.to_string()] + [f"{k}: NOT AVAILABLE" for k, d in todo.items() if d is None]
    for value in ("dld", "kl"):
        if value in rows:
            x, m = rows[value].loc["context"], rows[f"m, prompts of {value}"].loc["context"]
            flag = x["mean"] * m["mean"] < 0 and x.lo95 * x.hi95 > 0
            lines.append(f"measure flag, {value}: {'YES' if flag else 'no'}")
    return "\n".join(lines)


def intervals(d: pd.DataFrame, cluster: pd.Series, n: int) -> pd.DataFrame:
    lo, hi = np.percentile(boot_means(d, cluster, n), [2.5, 97.5], axis=0)
    return pd.DataFrame({"mean": d.mean(), "lo95": lo, "hi95": hi})


def own(d: pd.DataFrame) -> pd.Series:
    """Each prompt its own cluster."""
    return pd.Series(d.index.get_level_values("pid"), d.index)


def report_d11(
    raw: pd.DataFrame,
    run: pd.Series,
    baseline: str,
    where: str | None,
    boot: int,
    final: bool,
    more: bool = False,
    failed: tuple[str, ...] = (),
) -> pd.DataFrame:
    """D11's contrasts on one baseline; returns the circuits of the included prompts. ``run``: every
    prompt it should have; ``final`` (the test split) stops when one has no output; ``more``: the
    run promises the score of ``MORE`` draws, so a prompt without it lacks a circuit."""
    raw = raw[raw.baseline == baseline]
    todo = contrasts(where, more)
    arms = list(dict.fromkeys(x for pair in todo.values() for x in pair))
    arms += [x for x in MATCHED.values() if x not in arms]
    why = status(raw, run, arms)
    why[(why == "missing output") & why.index.isin(failed)] = "failed, see D11b"
    print(f"\nD11, {baseline}, context {where or 'UNREADABLE: no primary verdict'}")
    for word, g in why.groupby(why):
        print(f"{word}: {len(g)}" + ("" if word == "included" else f" {sorted(g.index)}"))
    print(pd.crosstab(run.rename("family"), why.rename("status")))
    if final and (why == "missing output").any():
        raise SystemExit("the run is not finished: no verdicts")
    c = losses(raw[raw.pid.isin(why.index[why == "included"])])
    if c.empty:
        raise SystemExit("no prompt left")
    print(f"\nthe empty circuit and the background\n{endpoints(c).round(2).to_string()}")
    level, lost = per_arm(wide(c, arms)), wide(c, arms, "raw") >= 1
    lengths = c.drop_duplicates("pid").set_index(["pid", "family"])
    same = (lengths.n_pos == lengths.donor_n_pos).loc[level.index].rename("same length")
    table = {"all": level.mean()} | {f: g.mean() for f, g in level.groupby("family")}
    table |= {f"same length {k}": g.mean() for k, g in level.groupby(same)}
    print(f"\nmean L\n{pd.DataFrame(table).round(3).to_string()}")
    shares = pd.concat({"all": lost.mean()} | {f: g.mean() for f, g in lost.groupby("family")})
    print(f"\nshare of raw losses >= 1\n{shares.unstack(['kind', 'k']).round(2).to_string()}")

    d = differences(level, todo)
    both = pd.Series({k: (lost[x] & lost[y]).to_numpy().mean() for k, (x, y) in todo.items()})
    loss = wide(c, arms)
    kinds = {
        k: differences(per_arm(loss.xs(k, axis=1, level="kind", drop_level=False)), todo)
        for k in KINDS
    }
    if where:  # the primary contrast on each half of the loss, two more secondary contrasts
        x, y = todo["context"]
        for k in KINDS:
            d[f"context, {k}"] = kinds[k]["context"]
            both[f"context, {k}"] = (lost[x][k] & lost[y][k]).to_numpy().mean()
        for k in KINDS:
            d[f"matched end, {k}"] = (loss[MATCHED[k]][k] - loss[y][k]).mean(axis=1)
            both[f"matched end, {k}"] = (lost[MATCHED[k]][k] & lost[y][k]).to_numpy().mean()
    # does the end that fits the use beat the other end, whatever the interior does
    swap = {
        k: loss[MATCHED[o]][k] - loss[MATCHED[k]][k]
        for k, o in zip(KINDS, KINDS[::-1], strict=True)
    }
    for k in KINDS:
        kinds[k]["matching"] = swap[k].mean(axis=1)
    d["matching"] = sum(kinds[k]["matching"] for k in KINDS) / 2
    both["matching"] = np.mean(
        [(lost[MATCHED["keep"]][k] & lost[MATCHED["remove"]][k]).to_numpy().mean() for k in KINDS]
    )
    alone = ("context", CONTROL)
    print(f"\nHolm over {len(set(d) - set(alone))} secondary contrasts")
    split = parts(d, kinds, boot)
    template = pd.Series(d.index.get_level_values("pid").map(sources()), d.index)
    ok = decide(d, own(d), boot, alone).verdict[CONTROL]  # sensitivity is judged on prompts
    for name, cluster in (("prompts", own(d)), ("templates (robustness)", template)):
        r = average_only(withhold(decide(d, cluster, boot, alone), both, ok), split)
        print(f"\n{name} resampled\n{r.round(3).to_string()}")
    donor = c.drop_duplicates("pid").set_index(["pid", "family"]).donor.loc[d.index]
    print("\nprompts that share a donor resampled together, no verdicts; donors per family")
    print(donor.groupby("family").agg(donors="nunique", most=lambda x: x.value_counts().max()))
    extra = d.assign(**{f"matching, {k}": kinds[k]["matching"] for k in KINDS})
    for k in KINDS:
        gain = loss[MATCHED[k]][k] - loss["exact_ends", "signed"][k]
        extra[f"matched end - both ends, {k}"] = gain.mean(axis=1)
    for name, cluster in (("donors", donor), ("prompts", own(d))):
        print(f"{name}\n{intervals(extra, cluster, boot).round(3).to_string()}")
    print(f"\nparts of each contrast, prompts resampled\n{split.round(3).to_string()}")
    print(f"\nby family, prompts resampled\n{by_family(d, own(d), boot).round(3).to_string()}")
    sizes = template.groupby("family").agg(
        templates="nunique", largest=lambda x: x.value_counts().max()
    )
    print(f"\n{sizes}")
    if where:
        pair = {"context": todo["context"]}
        print(
            "\ncontext under other losses, no verdicts\n"
            f"{sensitivity(c, pair, arms, boot).round(3).to_string()}"
        )
        print(f"\nother measures, K and densities, no verdicts\n{views(c, where, boot)}")
    pair = {"graph, unsigned": (("atp_clean", "signed"), ("graph_influence", "abs"))}
    two = [*pair["graph, unsigned"]]
    t = c[c.score.isin([s for s, _ in two])]
    left = status(t, run[run.index.isin(t.pid)], two)
    t = t[t.pid.isin(left.index[left == "included"])]
    if len(t):  # reported beside "graph", not tested
        print(f"\nnot tested\n{sensitivity(t, pair, two, boot)[:1].round(3).to_string()}")
    return c


def check_more(s: pd.DataFrame, where: str) -> None:
    """The larger score must be the mean of the two draws of C and its own six others (finite)."""
    first, x = [f"{where}_0", f"{where}_1"], f"{where}x{MORE}"
    cols = first + [f"{x}_{r}" for r in range(2, MORE)]
    if missing := [k for k in (*cols, f"exact_{x}") if k not in s]:
        raise SystemExit(f"the run promises {MORE} draws at {where} but has no {missing}")
    d = s[s.baseline == "resample"]
    for name, part in ((x, cols), (where, first)):
        if not np.allclose(
            d[f"exact_{name}"], d[part].mean(axis=1, skipna=False), rtol=0, atol=1e-6
        ):
            raise SystemExit(f"exact_{name} is not the mean of {part}")


def by_group(rows: list[dict]) -> pd.DataFrame:
    """Mean over prompts, all of them and by family."""
    t = pd.DataFrame(rows).set_index("family")
    return pd.DataFrame({"all": t.mean()} | {f: g.mean() for f, g in t.groupby(level=0)})


def overlaps(s: pd.DataFrame, where: str, more: bool) -> pd.DataFrame:
    """Share of features two scores' top K have in common, mean over prompts; ``chance`` = K / pool.
    Single draws: every pair of the draws there are."""
    single = draws(s, where) + (draws(s, f"{where}x{MORE}") if more else [])
    pairs = {f"ends, {where}": [("exact_ends", f"exact_{where}")]}
    if more:
        pairs[f"ends, {where}x{MORE}"] = [("exact_ends", f"exact_{where}x{MORE}")]
    pairs["two single draws"] = list(combinations(single, 2))
    rows = []
    for _, d in s.groupby("pid"):
        row = {"family": d.family.iloc[0]}
        for k in MAIN_KS:
            tops = {x: top(d[x].to_numpy(), k) for p in pairs.values() for xy in p for x in xy}
            for name, p in pairs.items():
                row[name, k] = np.mean([len(tops[x] & tops[y]) / k for x, y in p])
            row["chance", k] = k / len(d)
        rows.append(row)
    return by_group(rows)


def finite(pid: str, x: pd.DataFrame) -> None:
    if x.empty or not np.isfinite(x.to_numpy(float)).all():
        raise SystemExit(f"{pid}: no finite {list(x)}")


def graph_agreement(s: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Spearman with the exact clean effect of the two scores of contrast "graph", in the pool
    (selected) and in the random sample of candidates; a constant score agrees by 0."""
    rows = []
    for pid, d in s.groupby("pid"):
        u, row = sample[sample.pid == pid], {"family": d.family.iloc[0]}
        finite(pid, d[["atp_clean", "graph_total", "exact_clean"]])
        finite(pid, u[["atp_clean", "graph_total", "exact"]])
        for k in ("atp_clean", "graph_total"):
            for name, x, y in (("pool", d[k], d.exact_clean), ("sample", u[k], u.exact)):
                r = spearmanr(x, y).statistic
                row[k, name] = r if np.isfinite(r) else 0.0
        rows.append(row)
    return by_group(rows)


def coverage(s: pd.DataFrame, sample: pd.DataFrame, sizes: pd.DataFrame) -> pd.DataFrame:
    """Sampled candidates outside the pool whose exact clean effect is above the pool's K-th: how
    many, and the number per prompt that makes among all candidates. ``sizes``: pid -> n_cand."""
    ix, rows = ["layer", "pos", "feature"], []
    for pid, d in s.groupby("pid"):
        u = sample[sample.pid == pid]
        finite(pid, u[["exact"]]), finite(pid, d[["exact_clean"]])
        far = u[~pd.MultiIndex.from_frame(u[ix]).isin(pd.MultiIndex.from_frame(d[ix]))]
        best = np.sort(d.exact_clean.to_numpy())[::-1]
        for k in MAIN_KS:
            hit = int((far.exact > best[k - 1]).sum())
            all_ = hit * sizes.n_cand[pid] / len(u)
            row = {"family": d.family.iloc[0], "k": k, "outside": len(far), "above": hit}
            rows.append(row | {"missed per prompt": all_})
    t = pd.DataFrame(rows)
    t = pd.concat([t.assign(family="all"), t])
    how = {"outside": "sum", "above": "sum", "missed per prompt": "mean"}
    t = t.groupby(["family", "k"], sort=False).agg(how)
    return t.assign(share=t.above / t.outside.where(t.outside > 0))


def report_choices(
    c: pd.DataFrame, s: pd.DataFrame, sample: pd.DataFrame, where: str | None, more: bool
) -> None:
    """D11's diagnostics on the prompts of its contrasts (``c``, one baseline): never tested."""
    one = c.drop_duplicates("pid").set_index("pid")
    s, sample = (x[x.baseline.isin(one.baseline) & x.pid.isin(one.index)] for x in (s, sample))
    s = s.assign(family=s.pid.map(one.family))
    if where:
        print(f"\noverlap of the top K\n{overlaps(s, where, more).round(2).to_string()}")
    print(f"\nSpearman with exact_clean\n{graph_agreement(s, sample).round(2).to_string()}")
    print(f"\nsampled features above the pool's K-th\n{coverage(s, sample, one).round(3)}")


def densities(s: pd.DataFrame) -> list[str]:
    """``on<percent>`` of every context density in the run, sparse first."""
    found = {m.group(1) for c in s if (m := re.fullmatch(r"exact_(on[\d.]+)", c))}
    return sorted(found, key=lambda w: float(w[2:]))


def draws(s: pd.DataFrame, where: str) -> list[str]:
    return [c for c in s if re.fullmatch(rf"{re.escape(where)}_\d+", c)]


def top(x: np.ndarray, k: int) -> set[int]:
    """The k features a circuit takes, ties broken as in the sweep."""
    return {*np.argsort(-x, kind="stable")[:k].tolist()}


def reliability(s: pd.DataFrame, where: str) -> pd.DataFrame:
    """Agreement of two independent draws at one density, mean over all pairs: Spearman
    (``agree``) and overlap of their top k (no value when the pool is smaller than k)."""
    rows = []
    for (pid, base), d in s.groupby(["pid", "baseline"]):
        pairs = list(combinations(d[draws(s, where)].to_numpy().T, 2))
        row = {"pid": pid, "baseline": base}
        row["agree"] = np.mean([spearmanr(a, b).statistic for a, b in pairs])
        for k in (5, 10, 30):
            both = [len(top(a, k) & top(b, k)) / k for a, b in pairs]
            row[f"top{k}"] = np.mean(both) if k <= len(d) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def ends(s: pd.DataFrame) -> pd.DataFrame:
    """Do effects at a density go beyond the two ends? Rank agreement with a SINGLE draw, mean over
    draws, of noising (one off, all on: ``clean``), denoising (one on, all off: ``restore``),
    their linear blend fitted on another draw (``fit``) and two cheap scores."""
    rows = []
    for where in densities(s):
        agree = reliability(s, where).set_index(["pid", "baseline"]).agree
        for (pid, b), d in s.groupby(["pid", "baseline"]):
            ys = d[draws(s, where)].to_numpy().T
            row = {"pid": pid, "baseline": b, "where": where}
            for k in ("exact_clean", "exact_restore", "path20", "atp_base"):
                row[k.removeprefix("exact_")] = np.mean([spearmanr(y, d[k]).statistic for y in ys])
            X = np.column_stack([d.exact_clean, d.exact_restore, np.ones(len(d))])
            fits = [X @ np.linalg.lstsq(X, y, rcond=None)[0] for y in ys]
            row["fit"] = np.mean(
                [spearmanr(ys[j], fits[i]).statistic for i, j in permutations(range(len(ys)), 2)]
            )
            rows.append(row | {"agree": agree[pid, b]})
    return pd.DataFrame(rows)


def ceiling(e: pd.DataFrame) -> pd.DataFrame:
    """``ends`` averaged over prompts, with ``ceiling`` = sqrt(mean ``agree``): no predictor that
    does not see the draw can have a higher expected agreement with it (Cauchy-Schwarz on the rank
    vectors, whatever errors the features share). No value when the draws do not agree at all."""
    e = e.assign(agree=e.agree.fillna(0))  # a constant draw ranks nothing, as in D11's rule
    t = e.groupby(["baseline", "where"], sort=False).mean(numeric_only=True)
    n = e.groupby(["baseline", "where"], sort=False).pid.nunique()
    return t.assign(ceiling=np.sqrt(t.agree.where(t.agree > 0)), prompts=n)


def midpoint(s: pd.DataFrame) -> pd.DataFrame:
    """Share of a feature's effect that is lost when its gate goes from 1 to 0.5 with all others on,
    for pool features with a sizeable effect: 0.5 = linear, below 0 or above 1 = not monotone.
    The pool is selected by the scores, so this describes what circuits are made of, not all."""
    big = s[s.exact_clean.abs() >= 0.1]
    x = (big.half / big.exact_clean).groupby([big.pid, big.baseline])
    out = x.describe()[["count", "25%", "50%", "75%"]]
    out["below0"], out["above1"] = x.agg(lambda v: (v < 0).mean()), x.agg(lambda v: (v > 1).mean())
    return out.reset_index()


def d10_gap(s: pd.DataFrame, d10: Path) -> pd.DataFrame:
    """exact_clean against D10's stored zero ablations (T1, s = 0; exact = -real_dm)."""
    ix, rows = ["layer", "pos", "feature"], []
    for pid, d in s[s.baseline == "zero"].groupby("pid"):
        t = pd.read_parquet(d10 / f"{pid}_dose.parquet")
        j = d.merge(t[(t.truth == "T1") & (t.s == 0)].drop_duplicates(ix), on=ix)
        gap = (j.exact_clean + j.real_dm).abs().max()
        rows.append({"pid": pid, "shared": len(j), "max_gap": gap})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--baseline", choices=["resample", "zero"], help="default: D11's primary")
    ap.add_argument("--where", choices=["on50", "on10", "on90"], help="D11's P, dev runs only")
    ap.add_argument("--boot", type=int, help="dev runs only")
    a = ap.parse_args()
    run, wanted = manifest(a.folder)
    fixed = {"primary": "resample", "where": a.where, "boot": a.boot or 10_000}
    failed = {}
    if final := run["split"] == "test":
        if a.where or a.boot:
            ap.error("on the test split --where and --boot come from D11")
        fixed, wanted = approved(run, wanted)
        failed = failures((ROOT / "DECISIONS.md").read_text("utf-8"), run["dict"], wanted)
    baseline = a.baseline or fixed["primary"]
    pd.set_option("display.width", 200, "display.max_columns", 40, "display.max_rows", 200)
    raw, s = read(a.folder, "circuits"), read(a.folder, "scores")
    if final:  # before any loss is printed: no look at a part of the test run
        complete(raw, s, read(a.folder, "sample"), wanted, failed, run["sample"])
        if len(failed) > MAX_FAILED:
            raise SystemExit(f"{len(failed)} prompts failed: no verdict for this dictionary")
        if fixed["where"] and run.get("more_draws"):
            check_more(s, fixed["where"])
        print("failed, see D11b:", failed or "none")
    # without its scores a prompt counts as missing output; one of another run stays, to be refused
    scored = pd.MultiIndex.from_frame(raw[["pid", "baseline"]]).isin(
        pd.MultiIndex.from_frame(s[["pid", "baseline"]])
    )
    raw = raw[scored | ~raw.pid.isin(wanted.index)]
    c = losses(raw)
    kept = s.merge(c[["pid", "baseline"]].drop_duplicates(), on=["pid", "baseline"])
    one = raw.drop_duplicates(KEY)
    times = [x for x in one if x.startswith("t_")]
    print(
        one[[*KEY, "n_cand", "n_background", "n_pool", "full_m", "none_m", "reach_m", *times]]
        .round(2)
        .to_string()
    )
    print(
        "\nExploratory tables: every prompt with a gap and every circuit there is, not D11's set."
    )
    print(f"prompts kept per baseline: {c.groupby('baseline').pid.nunique().to_dict()}")
    for (base, kind), d in c.groupby(["baseline", "kind"]):
        t = d.pivot_table(index=["score", "sign"], columns="k", values="loss", aggfunc="median")
        print(f"\nmedian loss, {base}, {kind}\n{t.sort_values(10).round(2)}")
    pairs = [
        ("atp_clean", "exact_clean"),
        ("atp_base", "exact_restore"),
        ("exact_clean", "exact_restore"),
        *(("exact_clean", f"exact_{w}") for w in densities(s)),
        *(("exact_restore", f"exact_{w}") for w in densities(s)),
        *(("exact_ends", f"exact_{w}") for w in densities(s)),
        *(("path20", f"exact_{w}") for w in densities(s)),
    ]
    for x, y in pairs:
        t = paired(c, x, y)
        g = t.groupby(["baseline", "kind", "k"])["diff"].agg(["median", lambda v: (v > 0).mean()])
        print(f"\nloss({x}) - loss({y}): median, share of prompts above 0")
        print(g.set_axis(["median", "share"], axis=1).unstack("k").round(2))
    e = ends(kept)
    print(f"\nrank agreement with one draw\n{e.round(2)}\n\nmean\n{ceiling(e).round(2)}")
    print(f"\neffect of the half gate over the full effect, pool\n{midpoint(kept).round(2)}")
    for where in densities(s):
        print(f"\nagreement of two draws at {where}\n{reliability(kept, where).round(2)}")
    if not final and not a.where:
        if run["dict"] != "gemma2_clt" or len(wanted) != 6 or set(s.pid) != set(wanted.index):
            raise SystemExit("D11's rule is for its finished pilot (CLT, 6 prompts); give --where")
        fixed["where"] = pick_density(s, "resample")
    where = fixed["where"]
    more = bool(where and baseline == "resample" and (final or run.get("more_draws")))
    if more:
        if (run.get("more_draws"), run.get("more_at")) != (MORE, where):
            got = f"{run.get('more_draws')} draws at {run.get('more_at')}"
            raise SystemExit(f"{got}, not {MORE} at {where}")
        check_more(kept, where)
    included = report_d11(raw, wanted, baseline, where, fixed["boot"], final, more, tuple(failed))
    report_choices(included, s, read(a.folder, "sample"), where, more)
    if not final:
        d10 = RESULTS / ("raw_d10_clt" if "clt" in a.folder.name else "raw_d10_plt")
        print(f"\nexact_clean against D10\n{d10_gap(s, d10)}")


if __name__ == "__main__":
    main()
