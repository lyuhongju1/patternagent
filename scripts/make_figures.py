"""Paper figures (Nature Communications style) from the frozen result files. No model calls.
Usage:  python scripts/make_figures.py        -> figures/fig{1,2,3,4}_*.{pdf,png}
Any run that is not complete is stamped INTERIM with its count, so the figures can be
regenerated unchanged once the final results are in.

Fig 1  The same agent with and without the held-out check (wide-v1 datasets, step 2).
Fig 2  The agent on six real tables and their shuffled null controls (step 4).
Fig 3  Ways of judging a dredged search on pure noise (WP3 and its addendum).
Fig 4  Confirmatory study on 22 new public tables (confirm-v1)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "bench" / "results"
OUT = ROOT / "figures"

# Style: Computer Modern text and math, closed axes box, no grid, frameless legends, one fixed colour per condition
CHECKED, UNCHECKED, SCRIPT = "#2b7a8b", "#ee6a1c", "#4e8a1e"
INK, INK2, GRID, NEUTRAL = "#000000", "#333333", "#d9d9d9", "#cfcfcf"
MM = 1 / 25.4

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.linewidth": 0.8, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "axes.spines.top": True,
    "axes.spines.right": True, "axes.grid": False, "axes.axisbelow": True,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
})


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open()] if path.exists() else []


def ci(x: int, n: int) -> tuple[float, float]:
    lo = beta.ppf(0.025, x, n - x + 1) if x else 0.0
    hi = beta.ppf(0.975, x + 1, n - x) if x < n else 1.0
    return lo, hi


def pct_bar(ax, xpos, x, n, color, width, label=None, hatch=None, text=None):
    p = x / n
    lo, hi = ci(x, n)
    ax.bar(xpos, 100 * p, width, color=color, label=label, edgecolor="white", linewidth=0.8,
           hatch=hatch, zorder=2)
    ax.errorbar(xpos, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="none",
                ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
    ax.text(xpos, 100 * hi + 2, text or f"{x}/{n}", ha="center", va="bottom", fontsize=6.5, color=INK)


def panel(ax, letter):
    ax.text(-0.16, 1.06, rf"$\mathbf{{{letter}}}$", transform=ax.transAxes, fontsize=10,
            va="bottom", ha="left")


def stamp(fig, notes: list[str]):
    if notes:
        fig.text(0.995, 1.0, "INTERIM: " + "; ".join(notes), ha="right", va="bottom",
                 fontsize=5.5, color="#c0392b")


def ygrid(ax):
    """No grid in the shared style; kept so the plotting code stays unchanged."""


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ---- Fig 1 ---------------------------------------------------------------------------

def fig1():
    un = rows(RES / "wide_unchecked" / "results.jsonl")
    ck = {(r["plant"], r["strength"], r["rep"]): r for r in rows(RES / "wide_agent" / "results.jsonl")}
    un = [r for r in un if not r["error"]]
    pairs = [(r, ck[(r["plant"], r["strength"], r["rep"])]) for r in un]
    noise = [(u, c) for u, c in pairs if u["plant"].startswith("noise")]
    plant = [(u, c) for u, c in pairs if not u["plant"].startswith("noise")]
    notes = [f"step 2 {len(un)}/90 datasets"] if len(un) < 90 else []

    fig, axs = plt.subplots(1, 2, figsize=(120 * MM, 52 * MM),
                            gridspec_kw={"width_ratios": [2, 1], "wspace": 0.45})
    ax = axs[0]
    w = 0.36
    for i, (lab, grp) in enumerate([("Pure noise", noise), ("Planted pattern", plant)]):
        n = len(grp)
        if not n:
            continue
        pct_bar(ax, i - w / 2 - 0.02, sum(u["any_false"] for u, _ in grp), n, UNCHECKED, w,
                "Without the check" if i == 0 else None)
        pct_bar(ax, i + w / 2 + 0.02, sum(c["any_false"] for _, c in grp), n, CHECKED, w,
                "With the held-out check" if i == 0 else None)
    ax.set_xticks([0, 1], ["Pure noise\n(60 datasets)", "Planted pattern\n(30 datasets)"])
    ax.set_ylabel("Datasets with a false claim (%)")
    ax.set_ylim(0, 100)
    ygrid(ax)
    ax.legend(loc="upper right", handlelength=1, handleheight=0.8)
    panel(ax, "a")

    ax = axs[1]
    n = len(plant)
    if n:
        pct_bar(ax, -0.21, sum(u["detected"] for u, _ in plant), n, UNCHECKED, 0.36)
        pct_bar(ax, 0.21, sum(c["detected"] for _, c in plant), n, CHECKED, 0.36)
    ax.set_xticks([-0.21, 0.21], ["Without", "With"])
    ax.set_xlabel("held-out check")
    ax.set_ylabel("Planted patterns found (%)")
    ax.set_ylim(0, 100)
    ygrid(ax)
    panel(ax, "b")
    stamp(fig, notes)
    save(fig, "fig1_agent_with_without_check")


# ---- Fig 2 ---------------------------------------------------------------------------

def fig2():
    import sys
    sys.path.insert(0, str(ROOT / "bench"))
    import real_data as rd
    rs = [r for r in rows(RES / "real_v1" / "results.jsonl") if not r["error"]]
    expected = len(rd.NAMES) * (2 * (1 + 3) + 3)
    notes = [f"real data {len(rs)}/{expected} runs"] if len(rs) < expected else []
    names = rd.NAMES
    label = {"penguins": "Penguins", "mpg": "Auto MPG", "geyser": "Old Faithful",
             "diamonds": "Diamonds", "wine": "Red wine", "adult": "Census income"}

    fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM),
                            gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.42})
    # a: share of known findings rediscovered, per table
    ax = axs[0]
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        k = len(rd.KNOWN[n])
        ag = [r for r in rs if r["name"] == n and r["variant"] == "real" and r["arm"] == "agent"]
        sc = [r for r in rs if r["name"] == n and r["variant"] == "real" and r["arm"] == "fixed_triangle"]
        ax.hlines(yi, 0, 100, color=GRID, linewidth=0.5, zorder=0)
        offs = np.linspace(0.0, 0.24, max(len(ag), 1))
        for o, r in zip(offs, sorted(ag, key=lambda r: r["rep"])):
            ax.scatter(100 * len(r["rediscovered"]) / k, yi - 0.06 + o, s=22, color=CHECKED,
                       edgecolor="white", linewidth=0.8, zorder=3)
        for r in sc:
            ax.scatter(100 * len(r["rediscovered"]) / k, yi - 0.24, s=22, marker="D", color=SCRIPT,
                       edgecolor="white", linewidth=0.8, zorder=3)
        if not ag and not sc:
            ax.text(50, yi, "pending", ha="center", va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(y, [f"{label[n]}  ({len(rd.KNOWN[n])})" for n in names])
    ax.set_xlim(-4, 104)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlabel("Known findings rediscovered (%)")
    ax.tick_params(axis="y", length=0)
    ax.scatter([], [], s=22, color=CHECKED, label="Agent with the check (3 runs)")
    ax.scatter([], [], s=22, marker="D", color=SCRIPT, label="Scripted search")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.3,
              columnspacing=1.2)
    panel(ax, "a")

    # b: false claims on shuffled null controls, per run, summed over tables
    ax = axs[1]
    arms = [("agent_unchecked", "Agent without\nthe check", UNCHECKED),
            ("agent", "Agent with\nthe check", CHECKED), ("fixed_triangle", "Scripted\nsearch", SCRIPT)]
    for i, (arm, lab, col) in enumerate(arms):
        nl = [r for r in rs if r["variant"] == "null" and r["arm"] == arm]
        if not nl:
            continue
        x = sum(1 for r in nl if r["n_confirmed"] > 0)
        tot = sum(r["n_confirmed"] for r in nl)
        pct_bar(ax, i, x, len(nl), col, 0.55,
                text=f"{x}/{len(nl)} runs\n{tot} false claim{'s' if tot != 1 else ''}")
    ax.set_xticks(range(3), [a[1] for a in arms])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Runs with a false claim on\nshuffled null controls (%)")
    ygrid(ax)
    panel(ax, "b")
    stamp(fig, notes)
    save(fig, "fig2_real_data")


# ---- Fig 3 ---------------------------------------------------------------------------

def fig3():
    wp3 = rows(RES / "wp3_adversary" / "results.jsonl")
    add = rows(RES / "wp3_addendum" / "results.jsonl")
    notes = [f"addendum {len(add)}/300 datasets"] if len(add) < 300 else []
    items = [  # (label, x, n, held-out?)
        ("Report the best test", sum(r["A1_explore"] > 0 for r in add), len(add), False),
        ("Report the best test,\nvalid permutation p-value", sum(r["A1v"] > 0 for r in add), len(add), False),
        ("Report 46 tests, correct\nfor those reported", sum(r["A"] > 0 for r in wp3), len(wp3), False),
        ("Correct for all $\\sim$278 tests\nlooked at, valid p-values", sum(r["Bv"] > 0 for r in add), len(add), False),
        ("Best test confirmed on\nheld-out data", sum(r["D1"] > 0 for r in wp3), len(wp3), True),
        ("46 tests confirmed on\nheld-out data", sum(r["D"] > 0 for r in wp3), len(wp3), True),
    ]
    items = [it for it in items if it[2]]
    fig, ax = plt.subplots(figsize=(120 * MM, 62 * MM))
    y = np.arange(len(items))[::-1]
    for yi, (lab, x, n, held) in zip(y, items):
        p = x / n
        lo, hi = ci(x, n)
        ax.barh(yi, 100 * p, 0.62, color=CHECKED if held else NEUTRAL, edgecolor="white",
                linewidth=0.8, zorder=2)
        ax.errorbar(100 * p, yi, xerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="none",
                    ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
        ax.text(100 * hi + 1.5, yi, f"{100 * p:.1f}%  ({x}/{n})", va="center", fontsize=6.5)
    n_open = sum(1 for it in items if not it[3])
    if 0 < n_open < len(items):
        ysep = (y[n_open - 1] + y[n_open]) / 2
        ax.axhline(ysep, color=INK2, linewidth=0.5)
        ax.text(114, y[0] + 0.45, "No held-out data", ha="right", va="bottom", fontsize=6.5,
                color=INK2, style="italic")
        ax.text(114, ysep - 0.08, "Confirmed on held-out data", ha="right", va="top", fontsize=6.5,
                color=INK2, style="italic")
    ax.axvline(1, color=INK, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
    ax.text(1.8, -0.62, r"$\alpha = 1\%$", fontsize=6.5, color=INK, va="bottom")
    ax.set_yticks(y, [it[0] for it in items])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 128)
    ax.set_ylim(-0.7, len(items) - 0.2)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Pure-noise datasets with a false claim (%)")
    ax.set_axisbelow(True)
    stamp(fig, notes)
    save(fig, "fig3_stress_test")


# ---- Fig 4 ---------------------------------------------------------------------------

def fig4():
    import sys
    sys.path.insert(0, str(ROOT / "bench"))
    import analyze_confirm as ac
    import confirm_data as cd
    rs = [r for r in rows(RES / "confirm_v1" / "results.jsonl") if not r["error"]]
    notes = [f"confirm-v1 {len(rs)}/330 jobs"] if len(rs) < 330 else []
    fs = ac.found_sets(rs)
    n_known = sum(len(cd.known_pairs(n)) for n in cd.NAMES)
    real = [r for r in rs if r["variant"] == "real"]
    # second-model replication (confirm-m2-v1); its arms are keyed "m2:<arm>"
    m2raw = [r for r in rows(RES / "confirm_m2" / "results.jsonl")
             if not r["error"]] if (RES / "confirm_m2" / "results.jsonl").exists() else []
    m2 = [dict(r, arm="m2:" + r["arm"]) for r in m2raw]
    if m2 and len(m2) < 154:
        notes.append(f"confirm-m2 {len(m2)}/154 jobs")
    if m2:
        fs.update({"m2:" + k: v for k, v in ac.found_sets(m2raw).items()})
        rs = rs + m2
        real = real + [r for r in m2 if r["variant"] == "real"]

    def claims(arm, cut=None):
        sel = [r for r in real if r["arm"] == arm]
        tot = sum(min(r["n_confirmed"], cut) if cut else r["n_confirmed"] for r in sel)
        reps = len({r["rep"] for r in sel}) or 1
        return round(tot / reps)

    fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM),
                            gridspec_kw={"width_ratios": [0.9, 1.35], "wspace": 0.55})
    # a: known relationships found, out of all known ones
    ax = axs[0]
    items = [("agent", "Agent with the check", CHECKED, None, claims("agent"))]
    if m2:
        items.append(("m2:agent", "Second model with the check", CHECKED, "....", claims("m2:agent")))
    items += [
             ("agent_hidden", "Agent, column names hidden", CHECKED, "////", claims("agent_hidden")),
             ("standard_top10", "Standard tests, 10 claims per table", SCRIPT, None,
              claims("standard_bonf", 10)),
             ("standard_bonf", "Standard tests, all claims", SCRIPT, "////", claims("standard_bonf"))]
    y = np.arange(len(items))[::-1]
    n_t = np.array([len(cd.known_pairs(n)) for n in cd.NAMES])
    boot = np.random.default_rng(0).integers(0, len(n_t), (20000, len(n_t)))

    def table_ci(found):
        # relationships nest in tables, so the interval resamples whole tables
        a = np.array([sum(1 for t in found if t[0] == n) for n in cd.NAMES])
        share = a[boot].sum(1) / n_t[boot].sum(1)
        return np.percentile(share, 2.5), np.percentile(share, 97.5)

    for yi, (arm, lab, col, hatch, nc) in zip(y, items):
        x = len(fs[arm])
        p = x / n_known
        lo, hi = table_ci(fs[arm])
        ax.barh(yi, 100 * p, 0.6, color=col, hatch=hatch, edgecolor="white", linewidth=0.8, zorder=2)
        ax.errorbar(100 * p, yi, xerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="none", ecolor=INK,
                    elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
        ax.text(100 * hi + 2, yi, f"{x}/{n_known}, {nc} claims per run", va="center", fontsize=6.5)
    ax.set_yticks(y, [it[1] for it in items])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 192)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(f"Known relationships found (%), {len(cd.NAMES)} tables")
    ax.set_axisbelow(True)
    panel(ax, "a")

    # b: shuffled null controls
    ax = axs[1]
    arms = [("agent_unchecked", "Agent\nwithout\ncheck", UNCHECKED, None),
            ("agent", "Agent\nwith\ncheck", CHECKED, None)]
    if m2:
        arms += [("m2:agent_unchecked", "Second\nmodel\nwithout", UNCHECKED, "...."),
                 ("m2:agent", "Second\nmodel\nwith", CHECKED, "....")]
    arms += [("agent_hidden", "Agent,\nnames\nhidden", CHECKED, "////"),
             ("standard_bonf", "Standard\ntests", SCRIPT, None)]
    for i, (arm, lab, col, hatch) in enumerate(arms):
        # runs on a table share its shuffled copy and split, so the unit is the table
        nl = [r for r in rs if r["variant"] == "null" and r["arm"] == arm]
        tabs = {r["name"] for r in nl}
        x = len({r["name"] for r in nl if r["n_confirmed"] > 0})
        xr = sum(1 for r in nl if r["n_confirmed"] > 0)
        pct_bar(ax, i, x, len(tabs), col, 0.6, hatch=hatch,
                text=f"{x}/{len(tabs)}\n({xr}/{len(nl)} runs)")
    ax.set_xticks(range(len(arms)), [a[1] for a in arms], fontsize=7)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Shuffled null tables with\na false claim (%)")
    ygrid(ax)
    panel(ax, "b")
    stamp(fig, notes)
    save(fig, "fig4_confirmatory")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
