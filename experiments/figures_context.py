"""The two figures of the context study.

    python experiments/figures_context.py OUT CLT_FOLDER CLT_REPORT PLT_FOLDER PLT_REPORT

A folder holds the sweep's output, a report the text that ``analyze_context.py`` printed for it.
The verdicts are read from the report, so a figure cannot disagree with it, and a test run has no
report before all its prompts are finished.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import analyze_context as ac
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures import CAT, GRID, INK, INK2, MUTED

# score -> share of the other features that is on
CONTEXTS = {
    "exact_restore": 0,
    "exact_on1": 1,
    "exact_on10": 10,
    "exact_on50": 50,
    "exact_on90": 90,
    "exact_on99": 99,
    "exact_clean": 100,
}
ROWS = {  # name in the report -> label with the number in the paper
    "context": "C  ENDS − HALF",
    "context, one end": "1  CLEAN − ENDS",
    "approximation": "2  ATP − CLEAN",
    "sign": "3  CLEAN: magnitude − value",
    "cheap": "4  PATH − ENDS",
    "graph": "5  ATP − GRAPH",
    "more draws": "6  ENDS − HALF, eight orders",
    "context, keep": "7  C on keep",
    "context, remove": "8  C on remove",
    "matched end, keep": "9  RESTORE − HALF on keep",
    "matched end, remove": "10  CLEAN − HALF on remove",
    "matching": "11  other end − matched end",
}
WORDS = {"no difference worth having": "no difference", ac.AVERAGE: "none on average"}
WORDS[ac.WITHHELD] = "no verdict"


def verdicts(report: str) -> pd.DataFrame:
    """D11's table of contrasts, as printed with prompts resampled."""
    lines = report.split("\nprompts resampled\n")[1].split("\n\n")[0].splitlines()
    names = lines[0].split()[:9]
    row = re.compile(r"(\S.*?)" + r"\s+(-?[\d.]+)" * 9 + r"\s+(?:True|False)\s+(.*?)\s+[\d.]+")
    parts = [row.fullmatch(x).groups() for x in lines[1:]]
    t = pd.DataFrame([p[1:-1] for p in parts], [p[0] for p in parts], names).astype(float)
    return t.assign(verdict=[p[-1] for p in parts])


def included(report: str, raw: pd.DataFrame) -> pd.DataFrame:
    """Losses of the prompts behind the contrasts (donor baseline)."""
    lines = report.split("\nD11, resample")[1].split("\nfamily")[0]
    out = {p for x in re.findall(r"\[(.*?)\]", lines) for p in re.findall(r"[\w-]+", x)}
    raw = raw[(raw.baseline == "resample") & ~raw.pid.isin(out)]
    assert f"included: {raw.pid.nunique()}\n" in lines
    return ac.losses(raw)


def by_context(ax, c: pd.DataFrame) -> None:
    """Loss of the circuits picked in each context, for the two uses."""
    t = ac.wide(c, [(s, "signed") for s in CONTEXTS])
    for kind, color, shift in zip(ac.KINDS, CAT, (-0.07, 0.07), strict=False):
        level = ac.per_arm(t.xs(kind, axis=1, level="kind", drop_level=False))
        ci = ac.intervals(level, ac.own(level), 10_000)
        y = ci["mean"]
        ax.errorbar(
            np.arange(len(y)) + shift,
            y,
            [y - ci.lo95, ci.hi95 - y],
            color=color,
            lw=1.8,
            marker="o",
            ms=5,
        )
        ax.annotate(kind, (len(y) - 1, y.iloc[-1]), (9, 0), textcoords="offset points", va="center")
    ax.set_xticks(range(len(CONTEXTS)), CONTEXTS.values())
    ax.set_xlim(-0.3, len(CONTEXTS) + 0.3)
    ax.set_xlabel("other features that are on (%)")
    ax.grid(axis="y", color=GRID, lw=0.7)


def forest(ax, t: pd.DataFrame) -> None:
    """Mean difference and 95% interval of each contrast, with its verdict."""
    ax.axvspan(-ac.MARGIN, ac.MARGIN, color=GRID, alpha=0.6, lw=0)
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, name in enumerate(ROWS):
        r = t.loc[name]
        color = CAT[0] if r.verdict in ("matters", "opposite") else MUTED
        ax.plot([r.lo95, r.hi95], [i, i], color=color, lw=1.8)
        ax.plot(r["mean"], i, "o", color=color, ms=6)
        ax.annotate(
            WORDS.get(r.verdict, r.verdict),
            (1.02, i),
            xycoords=("axes fraction", "data"),
            va="center",
            fontsize=8,
            color=INK2,
        )
    ax.set_yticks(range(len(ROWS)), ROWS.values(), ha="left")
    ax.tick_params(axis="y", length=0, pad=165, labelcolor=INK)
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.set_xlabel("difference in loss (95% interval)")


def main() -> None:
    out, *rest = map(Path, sys.argv[1:])
    runs = [("CLT", *rest[:2]), ("PLT", *rest[2:])]
    white = dict.fromkeys(("figure.facecolor", "axes.facecolor", "savefig.facecolor"), "white")
    plt.rcParams.update(white | {"font.size": 9})
    reports = {name: report.read_text("utf-8") for name, _, report in runs}

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True, layout="constrained")
    for ax, (name, folder, _) in zip(axes, runs, strict=True):
        by_context(ax, included(reports[name], ac.read(folder, "circuits")))
        ax.set_title(name, loc="left")
    axes[0].set_ylabel("circuit loss")
    fig.savefig(out / "contexts.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.6), sharey=True, sharex=True)
    for ax, (name, *_) in zip(axes, runs, strict=True):
        forest(ax, verdicts(reports[name]))
        ax.set_title(name, loc="left")
    fig.subplots_adjust(left=0.27, right=0.85, wspace=0.5, bottom=0.14, top=0.92)
    fig.savefig(out / "contrasts.pdf")


if __name__ == "__main__":
    main()
