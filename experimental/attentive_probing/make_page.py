"""Write docs/experimental.md and its blue heatmap from results.csv.

The heatmap follows the leaderboard overview: models as columns, one block per dataset, the best
value of each row boxed; blue instead of green so it is never mistaken for the leaderboard.
Run from the repository root after adding rows to results.csv:
  python experimental/attentive_probing/make_page.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

RESULTS = "experimental/attentive_probing/results.csv"
FIG = "docs/assets/fig/attentive_probing.png"
PAGE = "docs/experimental.md"
N = {"HBN": 997, "NKI": 958}
LO, HI = 0.70, 0.95                     # color range for balanced accuracy
CMAP = LinearSegmentedColormap.from_list("bfb_blue", ["#f3f6f9", "#4a7fb5"])
INK, MUTED = "#22344a", "#8a96a3"


def two_lines(name, width=11):
    """Split long names at the space or hyphen nearest the middle, like the overview."""
    if len(name) <= width:
        return name
    cuts = [(i, i + 1) for i, c in enumerate(name) if c == " "] + \
           [(i + 1, i + 1) for i, c in enumerate(name[:-1]) if c == "-"]
    if not cuts:
        return name
    a, b = min(cuts, key=lambda c: max(c[0], len(name) - c[1]))
    return name[:a] + "\n" + name[b:]


def heatmap(rows):
    models = list(dict.fromkeys(r["model"] for r in rows))
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    get = {(r["model"], r["dataset"]): r for r in rows}
    probes = [("Linear probe", "linear"), ("Attentive probe", "attentive")]
    cw, ch, gap, left, top = 1.25, 0.5, 0.55, 2.6, 0.9
    height = top + len(datasets) * (gap + len(probes) * ch) + 0.2
    fig = plt.figure(figsize=(left + cw * len(models) + 0.3, height))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.set_xlim(0, left + cw * len(models) + 0.3); ax.set_ylim(height, 0)
    for j, m in enumerate(models):
        ax.text(left + (j + 0.5) * cw, top - 0.12, two_lines(m), ha="center", va="bottom", fontsize=10, color=INK)
    y = top
    for d in datasets:
        y += gap
        ax.text(left, y - 0.12, f"{d}", fontsize=13, fontweight="bold", color=INK, va="bottom")
        ax.text(left + 0.55, y - 0.12, f"n={N.get(d, '')}", fontsize=12, color=MUTED, va="bottom")
        ax.plot([left, left + cw * len(models)], [y - 0.04, y - 0.04], color="#c9d1da", lw=1)
        for label, key in probes:
            vals = [float(get[(m, d)][key]) for m in models]
            best = max(vals)
            ax.text(left - 0.1, y + ch / 2, f"Sex · {label}", ha="right", va="center", fontsize=10, color=INK)
            for j, v in enumerate(vals):
                t = min(max((v - LO) / (HI - LO), 0), 1)
                x = left + j * cw
                ax.add_patch(Rectangle((x + 0.03, y + 0.03), cw - 0.06, ch - 0.06, color=CMAP(t)))
                if v == best:
                    ax.add_patch(Rectangle((x + 0.04, y + 0.04), cw - 0.08, ch - 0.08, fill=False, ec="#1d3557", lw=2))
                sd = get[(models[j], d)]["attentive_sd"] if key == "attentive" else ""
                ax.text(x + cw / 2, y + ch / 2, f"{v:.3f}" + (f" ±{float(sd):.3f}" if sd else ""),
                        ha="center", va="center", fontsize=9.5, color="#ffffff" if t > 0.75 else INK)
            y += ch
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, dpi=200)
    plt.close(fig)


def main():
    rows = list(csv.DictReader(open(RESULTS)))
    heatmap(rows)
    n = len(dict.fromkeys(r["model"] for r in rows))
    page = f"""# Experimental: attentive probing

!!! warning "Not part of the leaderboard"
    These results test whether a learned attentive pooling over each model's tokens does better
    than the leaderboard's mean pooled features with a linear probe. They do not change any
    leaderboard score.

![Attentive probing next to the linear probe, sex, balanced accuracy](assets/fig/attentive_probing.png)

Balanced accuracy for sex on the held out test set, mean over the leaderboard's 5 seeds and splits,
with the standard deviation over seeds for the attentive probe. The best value in each row is boxed.

## Result

Across {n} models, attentive probing never clearly beats mean pooling with a linear probe. Most
differences are within one standard deviation. For nnFoundationViT it is clearly worse with the
shared setup below: a linear probe on the mean of the same tokens matches its leaderboard score,
so the gap comes from the attentive setup, not from the tokens.

## Setup

- **Probe:** the V-JEPA style attentive pooler from Brain2Vec, with one query attending over all
  tokens of a subject.
- **Training:** the same settings for every model, not tuned per model: depth 1, 8 heads, AdamW
  with learning rate 1e-4, 30 epochs, batch 8, tokens standardized per channel on the training
  subjects, and a class balanced loss.
- **Splits:** identical to the leaderboard, so the two probes are scored on the same subjects.
- **Tokens:** each model's final tokens on its leaderboard inputs, before the pooling its
  leaderboard features apply. nnFoundationViT's block 30 tokens are averaged in 2×2×2 cells over
  the brain to fit in memory, keeping the cells that hold brain in at least half of the subjects.

Code and scripts: [experimental/attentive_probing](https://github.com/epics-lab/BrainFMBench/tree/main/experimental/attentive_probing).
"""
    open(PAGE, "w").write(page)
    print(f"wrote {PAGE} and {FIG}")


if __name__ == "__main__":
    main()
