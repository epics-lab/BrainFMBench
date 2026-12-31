#!/usr/bin/env python3

import functools
import glob
import json
import os
import re
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.dummy import DummyClassifier, DummyRegressor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASETS = ["HBN", "NKI", "PNC", "BHRC", "CCNP"]
# labels are in the repo, model features are not there yet: shown in the docs and in a table of their own under the
# leaderboard. Move a dataset to DATASETS once the models are scored on it; before that it would count as zero for
# them in the column order
NEXT_DATASETS = ["ADHD200", "UCLA", "ABIDE", "PAN", "MIND"]
NEXT_WHEN = "January 5, 2027"   # the foundation models are scored on them after this day
SEEDS = [0, 1, 2, 3, 42]

# model display order + exact paper colors
MODEL_ORDER = [
    "AnatCL (Global)", "AnatCL (Local)", "BrainIAC", "SwinBrain",
    "3D-Neuro-SimCLR", "Dinov3D-neuro", "un-CNN", "FS Schaefer", "FS aparc",
]
MODEL_COLORS = {
    "AnatCL (Global)": "#BA68C8",
    "AnatCL (Local)":  "#4A148C",
    "BrainIAC":        "#E67E22",
    "SwinBrain":       "#1ABC9C",
    "3D-Neuro-SimCLR": "#E91E63",
    "Dinov3D-neuro":   "#7CB342",
    "un-CNN":          "#1E88E5",
    "FS Schaefer":     "#959EA7",
    "FS aparc":        "#22282d",
}
DISPLAY_NAMES = {
    "AnatCL (Global)": "AnatCL\n(Global)",
    "AnatCL (Local)":  "AnatCL\n(Local)",
    "BrainIAC":        "BrainIAC",
    "SwinBrain":       "SwinBrain",
    "3D-Neuro-SimCLR": "3D-Neuro\nSimCLR",
    "Dinov3D-neuro":   "Dinov3D\nneuro",
    "un-CNN":          "un-CNN",
    "FS Schaefer":     "FS:\nSchaefer",
    "FS aparc":        "FS:\naparc",
    "NiChart-Brain2Vec": "NiChart-\nBrain2Vec",
}


def display_name(m, width=11):
    """Two line column label. Names not in DISPLAY_NAMES split at the space nearest the middle,
    or after the hyphen nearest the middle, so neighbouring columns never overlap"""
    if m in DISPLAY_NAMES:
        return DISPLAY_NAMES[m]
    if len(m) <= width:
        return m
    cuts = [(i, i + 1) for i, ch in enumerate(m) if ch == " "] + [(i + 1, i + 1) for i, ch in enumerate(m[:-1]) if ch == "-"]
    if not cuts:
        return m
    a, b = min(cuts, key=lambda c: max(c[0], len(m) - c[1]))
    return m[:a] + "\n" + m[b:]

# (row_label, task, is_cls, metric_ylabel, box_key, dot_key)
BOX_ROWS = [
    ("Sex Classification", "sex", True,  "Balanced Accuracy", "cv_acc_values", "test_acc_seeds"),
    ("Age Prediction",     "age", False, "MAE (years)",       "cv_mae_values", "test_mae_seeds"),
    ("BMI Prediction",     "bmi", False, "MAE",               "cv_mae_values", "test_mae_seeds"),
    ("p factor ≠ 0 (PNC)", "p_factor_nonzero", True, "Balanced Accuracy", "cv_acc_values", "test_acc_seeds"),
    ("p factor",           "p_factor", False, "MAE",                 "cv_mae_values", "test_mae_seeds"),
    ("Internalizing",      "internalizing", False, "MAE",            "cv_mae_values", "test_mae_seeds"),
    ("Externalizing",      "externalizing", False, "MAE",            "cv_mae_values", "test_mae_seeds"),
    ("Handedness",         "handedness", True, "Balanced Accuracy",  "cv_acc_values", "test_acc_seeds"),
    ("Cognition",          "cognition", False, "MAE",                "cv_mae_values", "test_mae_seeds"),
    ("Symptoms",           "symptoms", False, "MAE",                 "cv_mae_values", "test_mae_seeds"),
    ("ADHD",               "adhd", True, "Balanced Accuracy",        "cv_acc_values", "test_acc_seeds"),
    ("Autism",             "autism", True, "Balanced Accuracy",      "cv_acc_values", "test_acc_seeds"),
    ("Diagnosis",          "diagnosis", True, "Balanced Accuracy",   "cv_acc_values", "test_acc_seeds"),
    ("MCI",                "mci", True, "Balanced Accuracy",         "cv_acc_values", "test_acc_seeds"),
]


def box_rows():
    """The box plot rows with a label in at least one dataset of the leaderboard."""
    cols = {c for ds in DATASETS for c in open(os.path.join(REPO, "labels", ds + ".csv")).readline().strip().split(",")}
    return [r for r in BOX_ROWS if r[1] in cols]


SEP_COLOR = "black"; SEP_LW = 1.5
XTICK_FS = 16; YTICK_FS = 11; YTITLE_FS = 18; DS_FS = 24; LEGEND_FS = 13


def fmt(mean, std, places=3):
    if mean is None:
        return "-"
    return f"{mean:.{places}f} ± {std:.{places}f}"


# Two leaderboards. The main one takes skull stripped input only. A model folder with `skull_stripped: false` in
# model.yaml reads the whole head and is listed on its own. The FreeSurfer baselines are on both.
WHOLE = "whole-head"


def prep_of(meta):
    """A model folder's preprocessing, or WHOLE when its input is not skull stripped."""
    return WHOLE if meta.get("skull_stripped") is False else meta.get("preprocessing", "turboprep")


def load_rows():
    rows = []
    import yaml
    for path in sorted(glob.glob(os.path.join(REPO, "models", "*", "results.json"))):
        try:
            # several folders can share a model name, one per preprocessing; take the
            # preprocessing from each folder's own model.yaml when a row lacks it
            ypath = os.path.join(os.path.dirname(path), "model.yaml")
            prep = prep_of(yaml.safe_load(open(ypath)) or {}) if os.path.isfile(ypath) else None
            for r in json.load(open(path)):
                if prep and (prep == WHOLE or not r.get("preprocessing")):
                    r["preprocessing"] = prep
                rows.append(r)
        except Exception as e:
            print(f"skip {path}: {e}")
    return rows


def dummy_baseline(dataset, task, is_cls):
    """Score of always predicting the training mean or the larger group, on the same test people as the models: ordered by
    subject_id as in eval/scorer.py, and only those with FreeSurfer features."""
    lab_path = os.path.join(REPO, "labels", dataset + ".csv")
    if not os.path.isfile(lab_path):
        return None
    lab = pd.read_csv(lab_path).sort_values("subject_id")
    if task not in lab.columns:
        return None
    for ext, read in ((".csv", pd.read_csv), (".parquet", pd.read_parquet)):
        feats = os.path.join(REPO, "models", "fs_aparc", "features", dataset + ext)
        if os.path.isfile(feats):
            lab = lab[lab["subject_id"].isin(read(feats)["subject_id"])]
            break
    y = lab[task].to_numpy()
    y = y[~pd.isna(y)]
    if len(y) == 0:
        return None
    vals = []
    for seed in SEEDS:
        if is_cls:
            y2 = y.astype(int)
            cv, te = train_test_split(np.arange(len(y2)), test_size=int(0.1 * len(y2)),
                                      stratify=y2, random_state=seed)
            d = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(cv), 1)), y2[cv])
            vals.append(balanced_accuracy_score(y2[te], d.predict(np.zeros((len(te), 1)))))
        else:
            y2 = y.astype(float)
            cv, te = train_test_split(np.arange(len(y2)), test_size=int(0.1 * len(y2)),
                                      random_state=seed)
            d = DummyRegressor(strategy="mean").fit(np.zeros((len(cv), 1)), y2[cv])
            vals.append(mean_absolute_error(y2[te], d.predict(np.zeros((len(te), 1)))))
    return float(np.mean(vals))



import matplotlib.cm as _cm
import matplotlib.colors as _mcolors

# All models present across results (known keep paper colors; new ones get
# auto-assigned distinct colors + appended to the order, so a contributor's
# model always appears in the figure and legend).
def _all_models_in(table):
    return {m for (m, _ds) in table.keys()}

def _png_v():
    import hashlib
    try:
        return hashlib.sha1(open(os.path.join(REPO, "figures", "leaderboard_boxplots.png"), "rb").read()).hexdigest()[:8]
    except OSError:
        return "0"


def _file_v(name):
    import hashlib
    try:
        return hashlib.sha1(open(os.path.join(REPO, "figures", name), "rb").read()).hexdigest()[:8]
    except OSError:
        return "0"


def _order_and_colors(table):
    present = _all_models_in(table)
    known = [m for m in MODEL_ORDER if m in present]
    unknown = sorted(m for m in present if m not in MODEL_COLORS)
    colors = dict(MODEL_COLORS)
    cmap = matplotlib.colormaps["tab20"]
    pool = [_mcolors.to_hex(matplotlib.colormaps["tab10"](k)) for k in range(10)] + [_mcolors.to_hex(cmap(k)) for k in range(1, 20, 2)]
    def _gap(c):
        r = _mcolors.to_rgb(c)
        return min(sum((x - y) ** 2 for x, y in zip(r, _mcolors.to_rgb(u)))
                   for u in colors.values())
    for m in unknown:
        free = [c for c in pool if c not in colors.values()]
        strong = [c for c in free if c in pool[:10]]
        pick = max(strong or free, key=_gap)
        colors[m] = pick
    return known + unknown, colors


def _collect_group(table, dataset, box_key, dot_key, task, order, colors):
    positions, box_data, box_colors, heldout_data, xpos, xlbl = [], [], [], [], [], []
    pos = 1
    for m in order:
        row = table.get((m, dataset), {}).get(task)
        if not row:
            continue
        vals = row.get(box_key)
        if not vals:
            continue
        hvals = row.get(dot_key) or []
        positions.append(pos); box_data.append(np.asarray(vals, float))
        box_colors.append(colors[m])
        heldout_data.append(np.asarray(hvals, float))
        xpos.append(pos); xlbl.append(display_name(m))
        pos += 1
    return positions, box_data, box_colors, heldout_data, xpos, xlbl


def _draw_boxes_core(ax, positions, box_data, box_colors, heldout_data, xpos, xlbl, bv, ylim):
    bp = ax.boxplot(box_data, positions=positions, widths=0.6,
                    patch_artist=True, showfliers=False,
                    boxprops={"linewidth": 1.2},
                    whiskerprops={"linewidth": 1.0},
                    capprops={"linewidth": 1.0},
                    medianprops={"color": "black", "linewidth": 1.5})
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col); patch.set_edgecolor(col); patch.set_alpha(0.55)

    for px, hvals, col in zip(positions, heldout_data, box_colors):
        if len(hvals) == 0:
            continue
        jitter = np.random.default_rng(42).uniform(-0.15, 0.15, size=len(hvals))
        ax.scatter(px + jitter, hvals, color=col, edgecolors="black",
                   linewidths=0.6, s=30, zorder=5, alpha=0.85)

    if bv is not None and np.isfinite(bv):
        ax.axhline(bv, color="#AAAAAA", linestyle=":", linewidth=2, zorder=0)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.3)
    for sp in ax.spines.values():
        sp.set_linewidth(SEP_LW); sp.set_color(SEP_COLOR)

    ax.set_xticks(xpos)
    ax.set_xticklabels(xlbl, rotation=90, fontsize=XTICK_FS, ha="center")
    ax.tick_params(axis="x", pad=3)


def make_boxplots(table, out_png):
    order, colors = _order_and_colors(table)
    plot_rows = box_rows()
    fig = plt.figure(figsize=(16, 6.7 * len(plot_rows)))
    outer = GridSpec(len(plot_rows), 1, figure=fig, hspace=0.55,
                     left=0.10, right=0.97, top=0.94, bottom=0.12)

    # shared sex y-limits
    _sex_vals, _sex_bvs = [], []
    for ds in DATASETS:
        p, d, c, h, xp, xl = _collect_group(table, ds, "cv_acc_values", "test_acc_seeds", "sex", order, colors)
        if d:
            _sex_vals.extend(np.concatenate(d))
            for hv in h:
                if len(hv):
                    _sex_vals.extend(hv)
            bv = dummy_baseline(ds, "sex", True)
            if bv is not None:
                _sex_bvs.append(bv)
    if _sex_vals:
        gmin = min(min(_sex_vals), min(_sex_bvs) if _sex_bvs else min(_sex_vals))
        gmax = max(_sex_vals)
        dr = gmax - gmin if gmax > gmin else 0.01
        sex_ylim = (gmin - dr * 0.08, gmax + dr * 0.20)
    else:
        sex_ylim = (0.45, 0.95)

    _row0_seen = set()
    wratios = [1] * len(DATASETS)
    for row_i, (row_label, task, is_cls, metric_ylabel, box_key, dot_key) in enumerate(plot_rows):
        inner = GridSpecFromSubplotSpec(1, len(DATASETS), subplot_spec=outer[row_i],
                                        wspace=0.05, width_ratios=wratios)
        shared_sex_ax = None
        have = [ds for ds in DATASETS if _collect_group(table, ds, box_key, dot_key, task, order, colors)[1]]
        first_ds = have[0] if have else DATASETS[0]
        for col_i, ds in enumerate(DATASETS):
            p, d, c, h, xp, xl = _collect_group(table, ds, box_key, dot_key, task, order, colors)

            if is_cls:
                if shared_sex_ax is None:
                    ax = fig.add_subplot(inner[col_i]); shared_sex_ax = ax
                else:
                    ax = fig.add_subplot(inner[col_i], sharey=shared_sex_ax)
            else:
                ax = fig.add_subplot(inner[col_i])

            if not d:
                ax.set_visible(False); continue

            bv = dummy_baseline(ds, task, is_cls)
            if is_cls and task == "sex":
                ylim = sex_ylim
            elif is_cls:
                vals = list(np.concatenate(d)) + [v for hv in h for v in hv]
                if bv is not None and np.isfinite(bv):
                    vals.append(bv)
                lo, hi = min(vals), max(vals)
                rng = hi - lo if hi > lo else 0.02
                ylim = (lo - rng * 0.10, hi + rng * 0.20)
            else:
                vals = list(np.concatenate(d))
                for hv in h:
                    if len(hv):
                        vals += list(hv)
                if bv is not None and np.isfinite(bv):
                    vals.append(bv)
                lo, hi = min(vals), max(vals)
                rng = hi - lo if hi > lo else 1.0
                ylim = (max(0, lo - rng * 0.08), hi + rng * 0.20)

            _draw_boxes_core(ax, p, d, c, h, xp, xl, bv=bv, ylim=ylim)
            ax.set_xlim(min(p) - 0.7, max(p) + 0.7)

            if row_i == 0 or ds not in _row0_seen:
                _row0_seen.add(ds)
                ax.text(0.5, 1.04, ds, transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=DS_FS, fontweight="bold")

            if ds == first_ds:
                ax.tick_params(axis="y", labelsize=YTICK_FS, left=True, labelleft=True)
                ax.set_ylabel(row_label + "\n" + metric_ylabel,
                              fontsize=YTITLE_FS, weight="bold", labelpad=8, linespacing=1.5)
            else:
                ax.tick_params(axis="y", labelsize=YTICK_FS,
                               left=True, labelleft=(not is_cls))

    legend_handles = [mpatches.Patch(color=colors[m], label=m) for m in order]
    legend_handles += [
        Line2D([0], [0], color="#AAAAAA", linewidth=2, linestyle=":", label="Chance / dummy"),
        Line2D([0], [0], color="white", marker="o", markerfacecolor="gray",
               markeredgecolor="black", markersize=7, linestyle="None", label="Held-out seeds"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=LEGEND_FS,
               frameon=True, bbox_to_anchor=(0.5, 0.03),
               handlelength=2.2, handletextpad=0.6, columnspacing=1.4)

    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")


PAGES_URL = "https://www.epics-lab.ca/BrainFMBench/"

SITE_DESCRIPTION = ("BrainFMBench is an open, living benchmark of structural brain MRI foundation models. "
                    "Every model is evaluated with the same probes, splits and metrics on open neuroimaging cohorts, "
                    "against FreeSurfer baselines.")
# search terms people use for this field: used in the page metadata and llms.txt
KEYWORDS = ["brain MRI foundation models", "structural MRI foundation models", "sMRI foundation models",
            "neuroimaging foundation models", "brain foundation models", "T1-weighted MRI", "structural brain MRI",
            "brain MRI benchmark", "foundation model benchmark", "leaderboard", "frozen features", "linear probing",
            "self-supervised learning", "representation learning", "transfer learning", "brain age prediction",
            "sex classification", "BMI prediction", "p factor", "FreeSurfer", "neuroimaging", "medical imaging"]
DOCS_URL = "https://www.epics-lab.ca/BrainFMBench/docs/"



def write_llms_txt(path):
    """llms.txt at the site root: a plain text summary for AI assistants, rebuilt with the models"""
    import yaml
    fms, base, seen = [], [], set()
    for y in sorted(glob.glob(os.path.join(REPO, "models", "*", "model.yaml"))):
        d = os.path.dirname(y)
        if not os.path.isfile(os.path.join(d, "results.json")):
            continue
        m = yaml.safe_load(open(y)) or {}
        name = m.get("name") or os.path.basename(d)
        if name in seen:
            continue
        seen.add(name)
        links = [str(m.get(k) or "") for k in ("paper", "model_card", "code")]
        link = next((l for l in links if l.startswith("http") and " " not in l), None)
        if m.get("preprocessing") == "freesurfer":
            base.append(f"- {name}: FreeSurfer morphometry")
        else:
            fms.append(f"- [{name}]({link})" if link else f"- {name}")
    fms.sort(key=str.lower)
    base.sort(key=str.lower)
    out = [
        "# BrainFMBench", "",
        "> " + SITE_DESCRIPTION, "",
        "Authors: Arel Encin, Asa Gilmore, Ariel Rokem, Erin Dickie, Tristan Glatard.", "",
        "Led and maintained by Arel Encin at the EPICS Lab, Krembil Centre for Neuroinformatics, CAMH, Toronto, "
        "under the supervision of Tristan Glatard. "
        "It evaluates frozen features: one feature vector per subject from each model, with no fine tuning. "
        "Every model gets the same probes, splits and metrics. New models are added by pull request on GitHub; "
        "features are extracted on a Digital Research Alliance of Canada cluster and only feature vectors leave the cluster. "
        "There is no single overall score: results are reported per dataset and task.", "",
        "Topics: " + ", ".join(KEYWORDS) + ".", "",
        "## Main pages", "",
        f"- [Interactive leaderboard]({PAGES_URL}): heatmap and tables for every model, dataset, task and probe",
        "- [Full results as Markdown](https://raw.githubusercontent.com/epics-lab/BrainFMBench/main/LEADERBOARD.md): "
        "every number, rebuilt on each update",
        f"- [Documentation]({DOCS_URL})",
        f"- [Protocol]({DOCS_URL}protocol/): probes, data splits and metrics used for every model",
        f"- [Tasks]({DOCS_URL}tasks/)",
        f"- [Submit a model]({DOCS_URL}submit/)",
        f"- [Cite]({DOCS_URL}cite/)",
        "- [GitHub repository](https://github.com/epics-lab/BrainFMBench)", "",
        "## Datasets", "",
        "Current cohorts: " + ", ".join(DATASETS) + ". More datasets, tasks and probes may be added over time.", "",
        "## Models evaluated", "", *fms, "",
        "## Baselines", "", *base, "",
        "## Paper", "",
        "Encin, A., Gilmore, A., Rokem, A., Dickie, E., Glatard, T. A Comparative Evaluation of Structural MRI "
        "Foundation Models for Age, Sex, and Body-Mass Index Predictions. MICCAI 2026 Workshops and Challenges, "
        "MedAGI workshop. https://papers.miccai.org/miccai-2026-sat/MedAGI_025.html", "",
    ]
    open(path, "w").write("\n".join(out))


def write_site_root_files(site):
    """sitemap.xml for search engines, plus any file in site_root/, such as a Search Console verification file"""
    import shutil
    open(os.path.join(site, "sitemap.xml"), "w").write(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f'  <url><loc>{PAGES_URL}</loc></url>\n  <url><loc>{PAGES_URL}llms.txt</loc></url>\n</urlset>\n')
    src = os.path.join(REPO, "site_root")
    if os.path.isdir(src):
        for f in os.listdir(src):
            if not f.startswith(".") and f != "README.md":
                shutil.copy(os.path.join(src, f), os.path.join(site, f))

def _model_pages():
    """(display name, docs page folder) per model, foundation models first; the page is the model's own preprocessing"""
    import yaml
    by = {}
    for y in sorted(glob.glob(os.path.join(REPO, "models", "*", "model.yaml"))):
        d = os.path.dirname(y)
        if not os.path.isfile(os.path.join(d, "results.json")):
            continue
        m = yaml.safe_load(open(y)) or {}
        name = m.get("name") or os.path.basename(d)
        by.setdefault(name, {})[prep_of(m)] = os.path.basename(d)
    out = []
    for name, preps in by.items():
        nat = _NATIVE.get(name, (None,))[0] if name in _NATIVE else None
        out.append((name, preps.get(nat) or preps[sorted(preps)[0]]))
    return sorted(out, key=lambda x: (x[0].startswith("FS "), x[0].lower()))


# pin colors per model family, in docs/institutions.yaml order; the docs map uses the same list
# one clearly different color per model family (Tableau 10 without grey, then charcoal, magenta, navy, lime, maroon,
# olive, dark green);
# add more before the list runs out, or two families will share a color
MAP_COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#59a14f", "#b07aa1", "#76b7b2", "#ff9da7", "#9c755f", "#edc948",
              "#3b3b3b", "#d81b60", "#1f3a93", "#a6c936", "#7f1d1d", "#6b6b00", "#0b5d3b"]


def map_families(names):
    """docs/institutions.yaml families that have at least one model in names, each with its pin color"""
    import yaml
    path = os.path.join(REPO, "docs", "institutions.yaml")
    if not os.path.isfile(path):
        return []
    fams = []
    for fam in yaml.safe_load(open(path)) or []:
        ms = [n for n in fam["models"] if n in names]
        if ms:
            fams.append(dict(fam, models=ms, color=MAP_COLORS[len(fams) % len(MAP_COLORS)]))
    return fams


def _map_block():
    """README map: a static image in the docs map style, linking to the interactive map in the docs"""
    fams = map_families(dict(_model_pages()))
    if not fams:
        return None
    from matplotlib.patches import Polygon
    from matplotlib.collections import PatchCollection
    geo = json.load(open(os.path.join(REPO, "docs", "assets", "map", "countries.geo.json")))
    x0, x1, y0, y1, k = -128, 116, 8, 68, 1.3   # lon/lat window; k stretches latitude like the docs map
    ncol = 3
    mh = 12 * (y1 - y0) * k / (x1 - x0)          # map height, inches
    lh = 0.26 * -(-len(fams) // ncol) + 0.12      # legend height grows with its rows, so it never covers the map
    fig = plt.figure(figsize=(12, mh + lh), dpi=160)
    ax = fig.add_axes([0, lh / (mh + lh), 1, mh / (mh + lh)])
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f1f6f9")
    patches = []
    for f in geo["features"]:
        g = f["geometry"]
        for poly in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            patches.append(Polygon(poly[0], closed=True))
    ax.add_collection(PatchCollection(patches, facecolor="#dde8e2", edgecolor="#ffffff", linewidth=0.5, zorder=1))
    names, placed = set(), []
    for fam in fams:
        for p in fam["institutions"]:
            names.add(p["name"])
            x, y = p["lon"], p["lat"]
            # at world scale nearby pins of different families sit on top of each other: shift later ones east
            n = sum(1 for a, b, c in placed if c != fam["color"] and abs(a - x) < 1.5 and abs(b - y) < 1.5)
            x += 1.8 * n
            placed.append((x, y, fam["color"]))
            ax.scatter(x, y, s=70, color=fam["color"], edgecolor="#ffffff", linewidth=1.2, zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(k)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=8, markerfacecolor=f["color"], markeredgecolor="#ffffff",
                      label=" / ".join(f["models"])) for f in fams]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=ncol, frameon=False, fontsize=9,
               labelcolor="#1f3b4d", handletextpad=0.3, columnspacing=1.4)
    fig.savefig(os.path.join(REPO, "figures", "models_map.png"), facecolor=fig.get_facecolor())
    plt.close(fig)
    countries = {p["city"].split(",")[-1].strip() for f in fams for p in f["institutions"]}
    return "\n".join(["<!-- MAP:START -->", "",
                      f"[![Map of the institutions behind the models](figures/models_map.png?v={_file_v('models_map.png')})]({DOCS_URL})", "",
                      f"{len(names)} institutions in {len(countries)} countries, from the affiliations of each model's authors. "
                      f"**[Interactive map]({DOCS_URL})** with links to every model page.", "",
                      "<!-- MAP:END -->"])

SOCIAL_IMAGE = "https://www.epics-lab.ca/BrainFMBench/docs/assets/social.png?v=2"


def jsonld(date_modified):
    """schema.org Dataset record, so the benchmark shows up in Google Dataset Search."""
    return json.dumps({
        "@context": "https://schema.org", "@type": "Dataset",
        "name": "BrainFMBench",
        "alternateName": "BrainFMBench: a living benchmark for brain structural MRI foundation models",
        "description": SITE_DESCRIPTION,
        "url": PAGES_URL,
        "sameAs": ["https://github.com/epics-lab/BrainFMBench",
                   "https://huggingface.co/spaces/epics-lab/BrainFMBench",
                   "https://www.epics-lab.ca/BrainFMBench/docs/"],
        "keywords": KEYWORDS,
        "license": "https://github.com/epics-lab/BrainFMBench/blob/main/LICENSE",
        "isAccessibleForFree": True,
        "creator": {"@type": "Organization", "name": "EPICS Lab", "url": "https://www.epics-lab.ca"},
        "citation": "Encin, A., Gilmore, A., Rokem, A., Dickie, E., Glatard, T. A Comparative Evaluation of Structural "
                    "MRI Foundation Models for Age, Sex, and Body-Mass Index Predictions. MICCAI 2026 Workshops and Challenges, "
                    "MedAGI workshop, accepted version. https://papers.miccai.org/miccai-2026-sat/MedAGI_025.html",
        "isBasedOn": "https://reprobrainchart.github.io/",
        "measurementTechnique": "Structural T1-weighted MRI",
        "variableMeasured": ["sex", "age", "body mass index", "p factor", "internalizing",
                             "externalizing", "handedness", "cognition", "psychiatric symptoms",
                             "ADHD", "autism", "psychiatric diagnosis", "mild cognitive impairment"],
        "distribution": [{"@type": "DataDownload", "encodingFormat": "text/markdown",
                          "contentUrl": "https://raw.githubusercontent.com/epics-lab/BrainFMBench/main/LEADERBOARD.md"}],
        "dateModified": date_modified,
    }, ensure_ascii=False).replace("</", "<\\/")


def seo_head(title, url):
    """meta description, canonical link, link preview tags and the Dataset record"""
    import datetime
    from html import escape as e
    d = e(SITE_DESCRIPTION)
    return (f'<meta name="description" content="{d}">'
            f'<link rel="canonical" href="{e(url)}">'
            f'<meta property="og:type" content="website"><meta property="og:site_name" content="BrainFMBench">'
            f'<meta property="og:title" content="{e(title)}"><meta property="og:description" content="{d}">'
            f'<meta property="og:url" content="{e(url)}"><meta property="og:image" content="{SOCIAL_IMAGE}">'
            f'<meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="{SOCIAL_IMAGE}">'
            f'<script type="application/ld+json">{jsonld(datetime.date.today().isoformat())}</script>')



def _box_stats(v):
    # same quartiles and 1.5 IQR whiskers as matplotlib's boxplot
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    return q1, med, q3, v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()


# Three views. "native": every model on its own preprocessing (rigid turboprep for models
# submitted that way, affine for Neuro-JEPA, CAT12, FreeSurfer, raw). "alt": models that we
# also ran on the other turboprep registration switch to it; everything else stays.
# "whole": the whole head leaderboard.
VIEW_PREPS = [("native", "own preprocessing"), ("alt", "other turboprep registration"), ("whole", "whole head")]
TURBO = ("turboprep", "turboprep-affine")
_NATIVE = {}


def _set_native(itable):
    """model -> (native, alt) turboprep variant; rigid is native when a model has both."""
    have = {}
    for (_p, m, pp, _ds) in itable:
        have.setdefault(m, set()).add(pp)
    _NATIVE.clear()
    for m, ps in have.items():
        t = [x for x in TURBO if x in ps]
        if t:
            _NATIVE[m] = (t[0], t[-1])


def _in_view(m, prep, view):
    if m.startswith("FS "):
        return True
    if prep == WHOLE or view == "whole":
        return prep == WHOLE and view == "whole"
    if prep not in TURBO:
        return True
    nat, alt = _NATIVE.get(m, (prep, prep))
    return prep == (alt if view == "alt" else nat)


def _modes(m, prep):
    return [v for v, _ in VIEW_PREPS if _in_view(m, prep, v)]


def _ilabel(m):
    return display_name(m).replace("-\n", "-").replace("\n", " ")


OV_TASKS = [("sex", "Sex", True), ("age", "Age", False), ("bmi", "BMI", False),
            ("p_factor_nonzero", "p factor ≠ 0", True), ("p_factor", "p factor", False),
            ("internalizing", "Internalizing", False), ("externalizing", "Externalizing", False),
            ("handedness", "Handedness", True), ("cognition", "Cognition", False), ("symptoms", "Symptoms", False),
            ("adhd", "ADHD", True), ("autism", "Autism", True), ("diagnosis", "Diagnosis", True), ("mci", "MCI", True)]
# a classification task with fewer people than this in its smaller group is shown but never ranked: its test
# set holds only a few of them, so one lucky model could look clearly above chance
MIN_RANKED = 80
# metric set -> (classification, regression): (result key, label)
OV_METRICS = {"main": (("test_acc", "bal acc ↑"), ("test_mae", "MAE ↓")),
              "alt": (("test_auc", "AUC ↑"), ("test_r2", "R² ↑"))}
OV_METRIC_NAMES = [("main", "balanced accuracy and MAE"), ("alt", "AUC and R²")]
OV_PREP = {"turboprep": "rigid", "turboprep-affine": "affine", "cat12": "CAT12", "freesurfer": "FreeSurfer", "raw": "own pipeline", WHOLE: "whole head"}


_DUMMY = {}
_NSUB = {}


def _n_subjects(ds, task=None):
    """Subjects in labels/<ds>.csv, or those with a value for one task."""
    if ds not in _NSUB:
        import csv
        path = os.path.join(REPO, "labels", f"{ds}.csv")
        rows = list(csv.DictReader(open(path))) if os.path.isfile(path) else []
        cnt = {"": len(rows)}
        for c in (rows[0].keys() if rows else []):
            cnt[c] = sum(1 for r in rows if (r.get(c) or "").strip() != "")
        _NSUB[ds] = cnt
    return _NSUB[ds].get(task or "", 0)


@functools.lru_cache(maxsize=None)
def too_small(ds, t, is_cls):
    """True for a classification task whose smaller group has fewer than MIN_RANKED people."""
    if not is_cls:
        return False
    import csv
    v = [r[t] for r in csv.DictReader(open(os.path.join(REPO, "labels", f"{ds}.csv"))) if (r.get(t) or "").strip()]
    return min(v.count(c) for c in set(v)) < MIN_RANKED if len(set(v)) > 1 else True


def _ov_chance(ds, t, key):
    """Chance level: 0.5 for balanced accuracy and AUC, 0 for R², a mean predictor's MAE for MAE."""
    if key == "test_mae":
        if (ds, t) not in _DUMMY:
            _DUMMY[(ds, t)] = dummy_baseline(ds, t, False)
        return _DUMMY[(ds, t)]
    return 0.0 if key == "test_r2" else 0.5


def overview_data(itable, probe, view, metric="main"):
    """Scores for one probe, one turboprep view and one metric set, in leaderboard order. S is the improvement
    over chance relative to the best model in the row (0 to 1); sig marks rows where some model is clearly
    above chance; best lists the best models of the row. Used by the README heatmap and the site table."""
    cls_m, reg_m = OV_METRICS[metric]
    val, sd, cols = {}, {}, []
    for (p, m, pp, ds), tasks in itable.items():
        if p != probe or not _in_view(m, pp, view):
            continue
        col = (m, OV_PREP.get(pp, pp))
        for t, _n, is_cls in OV_TASKS:
            r = tasks.get(t)
            k = (cls_m if is_cls else reg_m)[0]
            if not r or r.get(k + "_mean") is None:
                continue
            if col not in cols:
                cols.append(col)
            val[(col, ds, t)] = float(r[k + "_mean"])
            sd[(col, ds, t)] = float(r.get(k + "_std") or 0.0)
    if not cols:
        return None
    rows = []
    for ds in DATASETS:
        for t, n, is_cls in OV_TASKS:
            key, lab = cls_m if is_cls else reg_m
            if any((c, ds, t) in val for c in cols) and _ov_chance(ds, t, key) is not None:
                rows.append(dict(ds=ds, task=t, name=n, key=key, metric=lab, small=too_small(ds, t, is_cls)))
    nan = float("nan")
    M = np.array([[val.get((c, r["ds"], r["task"]), nan) for c in cols] for r in rows])
    SD = np.array([[sd.get((c, r["ds"], r["task"]), nan) for c in cols] for r in rows])
    S = np.zeros_like(M)
    G = np.zeros_like(M)
    for i, r in enumerate(rows):
        ch = _ov_chance(r["ds"], r["task"], r["key"])
        # MAE: lower is better, gain is the fraction of the mean predictor's error removed
        g = (ch - M[i]) / ch if r["key"] == "test_mae" else M[i] - ch
        G[i] = g
        best = np.nanmax(g)
        S[i] = np.clip(g / best, 0, None) if best > 0 else 0
        if best < 0.1:
            S[i] = S[i] * max(best, 0) / 0.1
        S[i][np.isnan(M[i])] = nan
        r["sig"] = bool(best >= 0.1) and not r["small"]
    # column order: average only over rows where some model is clearly above chance (best gain of
    # at least 0.1); rows where everyone is near chance do not decide the order
    sig = [i for i, r in enumerate(rows) if r["sig"]] or list(range(len(rows)))
    order = np.argsort(-np.nanmean(np.where(np.isnan(S[sig]), 0, S[sig]), axis=0), kind="stable")
    M, SD, S = M[:, order], SD[:, order], S[:, order]
    cols = [cols[j] for j in order]
    for i, r in enumerate(rows):
        # 2 decimals, more (up to 4) when the best and the runner up would otherwise print the same
        vals = np.sort(M[i][~np.isnan(M[i])])
        if r["key"] != "test_mae":
            vals = vals[::-1]
        dec = 2
        while dec < 4 and len(vals) > 1 and vals[0] != vals[1] and f"{vals[0]:.{dec}f}" == f"{vals[1]:.{dec}f}":
            dec += 1
        r["txt"] = ["" if np.isnan(v) else f"{v:.{dec}f}" for v in M[i]]
        r["hov"] = ["" if np.isnan(v) else f"{v:.3f} ± {s:.3f}" for v, s in zip(M[i], SD[i])]
        r["val"], r["s"], r["best"] = M[i], S[i], []
        if np.all(np.isnan(M[i])):
            continue
        # the best model in the row for its metric (lowest MAE, highest otherwise)
        best_v = np.nanmin(M[i]) if r["key"] == "test_mae" else np.nanmax(M[i])
        tied = np.where(np.isclose(M[i], best_v, rtol=0, atol=1e-12))[0]
        if len(tied) == np.sum(~np.isnan(M[i])) or (r["key"] == "test_acc" and np.isclose(best_v, 0.5)):
            continue  # all tied, or the top balanced accuracy is exactly 0.5 (majority class): no best model
        r["best"] = [int(j) for j in tied]
    return cols, rows


def leaderboard_screenshot(page, out_png):
    """A picture of the leaderboard page in its dark theme for the README and the docs, taken with the Chrome that also draws the plotly figures."""
    import pathlib
    import subprocess
    import tempfile
    from PIL import Image, ImageChops
    chrome = next(filter(None, map(shutil.which, ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"))), None)
    if chrome is None:
        raise RuntimeError("no Chrome found")
    # header, switches, table, key and the datasets that come next; everything below them is left out
    only_top = "<style>main > :not(.tools, .state, .key, .scroll:has(#heat), .next), footer { display:none !important }</style>" \
               "<script>document.documentElement.dataset.theme = 'dark'; addEventListener('load', function () {" \
               " document.documentElement.dataset.table = document.getElementById('heat').offsetWidth; });</script></head>"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:   # Chrome may still be closing
        html, shot = pathlib.Path(d, "page.html"), pathlib.Path(d, "shot.png")
        html.write_text(open(page).read().replace("</head>", only_top, 1))
        run = lambda width, job: subprocess.run(
            [chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", f"--window-size={width},3000",
             "--force-device-scale-factor=1.5", "--virtual-time-budget=5000", f"--user-data-dir={d}/profile", job, html.as_uri()],
            check=True, capture_output=True, timeout=120).stdout.decode()
        # with many datasets the table is wider than the page, so the window grows until every column is in the picture
        table = int(re.search(r'data-table="(\d+)"', run(1280, "--dump-dom")).group(1))
        run(max(1280, table + 50), f"--screenshot={shot}")
        img = Image.open(shot).convert("RGB")
    empty = Image.new("RGB", img.size, img.getpixel((0, img.height - 1)))
    bottom = ImageChops.difference(img, empty).getbbox()[3]
    if bottom < 900:
        raise RuntimeError("the table is missing in the picture")
    img.crop((0, 0, img.width, min(img.height, bottom + 36))).save(out_png)


def next_data(itable):
    """FreeSurfer scores of NEXT_DATASETS for the table under the leaderboard."""
    sets = [dict(ds=ds, url=f"{DOCS_URL}datasets/{ds.lower()}/", n=_n_subjects(ds),
                 tasks=[(t, n, is_cls) for t, n, is_cls in OV_TASKS if _n_subjects(ds, t)]) for ds in NEXT_DATASETS]
    models = [m for m in ("FS aparc", "FS Schaefer") if any(k[1] == m and k[3] in NEXT_DATASETS for k in itable)]
    rows = {(p, m, ds, t): r for (p, m, _pp, ds), tasks in itable.items() if m in models for t, r in tasks.items()}
    cells = {}
    for p, _ in PROBES:
        for metric, (cls_m, reg_m) in OV_METRICS.items():
            cells[f"{p}|{metric}"] = [[
                [(lambda r, key: [f"{r[key + '_mean']:.2f}", f"{r[key + '_mean']:.3f} ± {r[key + '_std']:.3f}"] if r else None)(
                    rows.get((p, m, s["ds"], t)), (cls_m if is_cls else reg_m)[0]) for t, _n, is_cls in s["tasks"]]
                for s in sets] for m in models]
    chance = {metric: [[f"{_ov_chance(s['ds'], t, (cls_m if is_cls else reg_m)[0]):.2f}" for t, _n, is_cls in s["tasks"]] for s in sets]
              for metric, (cls_m, reg_m) in OV_METRICS.items()}
    return dict(models=models, when=NEXT_WHEN.split(",")[0], cells=cells, chance=chance,
                sets=[dict(ds=s["ds"], url=s["url"], n=s["n"], tasks=[[n, is_cls, _n_subjects(s["ds"], t)] for t, n, is_cls in s["tasks"]]) for s in sets],
                metrics={k: [cls_m[1], reg_m[1]] for k, (cls_m, reg_m) in OV_METRICS.items()})


def make_overview(itable, probe, view, metric="main"):
    """Task by model heatmap of overview_data(), used for the README figure."""
    import plotly.graph_objects as go
    data = overview_data(itable, probe, view, metric)
    if data is None:
        return None
    # model names wrap onto two lines, as in the boxplots, so neighbouring columns never overlap
    cols = [display_name(m).replace("\n", "<br>") + f"<br><span style='font-size:10px;color:#777'>{pp}</span>" for m, pp in data[0]]
    rows = data[1]
    heads, y = [], 0.0
    for ds in DATASETS:
        drows = [r for r in rows if r["ds"] == ds]
        if not drows:
            continue
        heads.append((y, ds)); y += 1
        for r in drows:
            r["y"] = y
            r["lab"] = f"{r['name']}  <span style='color:#999'>{r['metric']} · n={_n_subjects(ds, r['task'])}</span>"; y += 1
        y += 0.35
    fig = go.Figure()
    for r in rows:
        yy = r["y"]
        fig.add_trace(go.Heatmap(
            z=[r["s"]], x=cols, y=[yy], text=[r["txt"]], customdata=[r["hov"]], texttemplate="%{text}",
            textfont=dict(size=12, color="#222"), xgap=3, ygap=3, showscale=False, hoverongaps=False,
            colorscale=[[0, "#f4f4f2"], [0.5, "#bfd9cf"], [1, "#5fa58c"]], zmin=0, zmax=1,
            hovertemplate="%{x}<br>" + r["ds"] + " " + r["lab"] + ": %{customdata} over 5 seeds<extra></extra>"))
        for j in r["best"]:
            fig.add_shape(type="rect", x0=j - 0.47, x1=j + 0.47, y0=yy - 0.45, y1=yy + 0.45,
                          line=dict(color="#1f4e3d", width=2))
    for yy, ds in heads:
        fig.add_annotation(x=-0.5, y=yy + 0.15, xref="x", yref="y", text=f"<b>{ds}</b>  <span style='color:#777'>n={_n_subjects(ds)}</span>", showarrow=False,
                           xanchor="left", font=dict(size=15, color="#1f3b4d"))
        fig.add_shape(type="line", x0=-0.5, x1=len(cols) - 0.5, y0=yy + 0.48, y1=yy + 0.48,
                      line=dict(color="#9aa8b1", width=1))
    fig.update_layout(
        xaxis=dict(side="top", tickangle=0, tickfont=dict(size=11), showgrid=False, zeroline=False),
        yaxis=dict(autorange="reversed", tickvals=[r["y"] for r in rows], ticktext=[r["lab"] for r in rows], tickfont=dict(size=12), showgrid=False, zeroline=False),
        height=int(36 * (y + 1)) + 90, width=96 * len(cols) + 200, margin=dict(l=10, r=10, t=85, b=10),
        plot_bgcolor="white", paper_bgcolor="white")
    return fig


def make_interactive(itable, out_html, extra_html=""):
    """itable: {(probe, model, preprocessing, dataset): {task: row}}. Every (probe, model,
    preprocessing) gets its own traces; dropdowns above the plot pick the probe and the
    preprocessing, and the same selection filters the table below."""
    import json as _json
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    order, colors = _order_and_colors({(m, ds): v for (_p, m, _pp, ds), v in itable.items()})
    probes = [p for p, _ in PROBES if any(k[0] == p for k in itable)]
    preps = sorted({k[2] for k in itable})
    _set_native(itable)
    # own preprocessing is the default; the checkbox swaps models that have both registrations
    swap_models = [m for m in order if m in _NATIVE and _NATIVE[m][0] != _NATIVE[m][1]]
    views = ["native"] + ["alt"] * bool(swap_models) + ["whole"] * (WHOLE in preps)
    default_view = "native"
    default_probe = "linear" if "linear" in probes else probes[0]

    ncol = len(DATASETS)
    plot_rows = box_rows()
    fig = make_subplots(rows=len(plot_rows), cols=ncol,
                        subplot_titles=DATASETS + [""] * ncol * (len(plot_rows) - 1),
                        horizontal_spacing=min(0.05, 0.25 / ncol), vertical_spacing=min(0.09, 0.9 / len(plot_rows)))
    in_legend = set()
    default_cats = {}
    for r, (row_label, task, is_cls, metric_ylabel, box_key, dot_key) in enumerate(plot_rows, 1):
        have = [c for c, ds in enumerate(DATASETS, 1)
                if any(k[3] == ds and task in v for k, v in itable.items())] or [1]
        for c, ds in enumerate(DATASETS, 1):
            for probe in probes:
                for m in order:
                    for pp in sorted({k[2] for k in itable if k[0] == probe and k[1] == m},
                                     key=lambda x: x):
                        row = itable.get((probe, m, pp, ds), {}).get(task)
                        if not row or not row.get(box_key):
                            continue
                        lbl = _ilabel(m)
                        vis = probe == default_probe and _in_view(m, pp, default_view)
                        if vis:
                            default_cats.setdefault((r, c), []).append(lbl)
                        rgb = _mcolors.to_rgb(colors[m])
                        fill = "rgba(%d,%d,%d,0.55)" % tuple(int(255 * x) for x in rgb)
                        tag = dict(probe=probe, prep=pp, modes=_modes(m, pp))
                        q1, med, q3, lo, hi = _box_stats(np.asarray(row[box_key], float))
                        show = vis and m not in in_legend
                        fig.add_trace(go.Box(
                            x=[lbl], q1=[q1], median=[med], q3=[q3], lowerfence=[lo], upperfence=[hi],
                            name=m, legendgroup=m, showlegend=show, visible=vis, meta=tag,
                            fillcolor=fill, line=dict(color=colors[m], width=1.5),
                        ), row=r, col=c)
                        if show:
                            in_legend.add(m)
                        hvals = row.get(dot_key) or []
                        if hvals:
                            fig.add_trace(go.Box(
                                x=[lbl] * len(hvals), y=hvals, name=m, legendgroup=m, showlegend=False,
                                visible=vis, meta=tag,
                                boxpoints="all", jitter=0.5, pointpos=0, hoveron="points",
                                fillcolor="rgba(0,0,0,0)", line=dict(color="rgba(0,0,0,0)"),
                                marker=dict(color=colors[m], size=8, line=dict(color="black", width=1)),
                                text=[f"seed {s_}" for s_ in SEEDS[:len(hvals)]],
                                hovertemplate=f"<b>{m}</b> · {pp} · {probe}<br>held out test, %{{text}}<br>"
                                              f"{metric_ylabel}: %{{y:.3f}}<extra></extra>",
                            ), row=r, col=c)

            fig.update_xaxes(categoryorder="array", categoryarray=default_cats.get((r, c), []), row=r, col=c)
            bv = dummy_baseline(ds, task, is_cls)
            if bv is not None and np.isfinite(bv):
                fig.add_hline(y=bv, line=dict(color="#AAAAAA", dash="dot", width=2), row=r, col=c)
            if c == have[0]:
                fig.update_yaxes(title_text=f"<b>{row_label}</b><br>{metric_ylabel}", row=r, col=c)
            elif is_cls and c > have[0]:
                first = (r - 1) * ncol + 1
                fig.update_yaxes(matches="y" if first == 1 else f"y{first}", row=r, col=c)

    fig.update_annotations(font_size=20)
    fig.update_layout(
        template="plotly_white", boxmode="overlay", height=430 * len(plot_rows),
        title=dict(text="BrainFMBench leaderboard<br><sup>Boxes: 5 fold CV over 5 seeds. "
                        "Points: held out test per seed. Dotted line: chance or dummy baseline. "
                        "Click legend entries to hide or show models.</sup>"),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.06, yanchor="top"),
        margin=dict(l=90, r=20, t=110, b=60),
    )

    try:
        static = go.Figure(fig)
        s_probe = "linear" if "linear" in probes else default_probe
        s_view = "native"
        cats, seen = {}, set()
        for t in static.data:
            on = bool(t.meta) and t.meta["probe"] == s_probe and s_view in t.meta["modes"]
            t.visible = on
            t.showlegend = bool(on and t.q1 is not None and t.name not in seen)
            if t.showlegend:
                seen.add(t.name)
            ax = (t.xaxis or "x").replace("x", "xaxis")
            cats.setdefault(ax, [])
            if on and t.q1 is not None and t.x[0] not in cats[ax]:
                cats[ax].append(t.x[0])
        static.update_layout({f"{ax}.categoryarray": v for ax, v in cats.items()})
        static.update_layout(title_text=f"BrainFMBench leaderboard ({dict(PROBES)[s_probe]}, skull stripped input, each model on its own preprocessing)", width=260 * ncol)
        static.write_image(os.path.join(REPO, "figures", "leaderboard_boxplots.png"), scale=2)
        print("wrote plotly png")
    except Exception as e:
        print(f"plotly png export failed, keeping matplotlib png: {e}")

    pages = {n: f"{DOCS_URL}models/{f}/" for n, f in _model_pages()}
    notes = load_meta()
    ov = {}
    for p_ in probes:
        for v_ in views:
            for m_, _ in OV_METRIC_NAMES:
                d_ = overview_data(itable, p_, v_, m_)
                if d_ is None:
                    continue
                num = lambda x, k: None if np.isnan(x) else round(float(x), k)
                ov[f"{p_}|{v_}|{m_}"] = dict(
                    models=[dict(name=m, prep=pp, url=pages.get(m, ""), note=(notes.get(m, {}).get("note") or "").strip()) for m, pp in d_[0]],
                    cols=[dict(ds=r["ds"], task=r["name"], metric=r["metric"], n=_n_subjects(r["ds"], r["task"]), sig=r["sig"],
                               chance=f"{_ov_chance(r['ds'], r['task'], r['key']):.2f}",
                               low=r["key"] == "test_mae", txt=r["txt"], hov=r["hov"], best=r["best"],
                               val=[num(x, 6) for x in r["val"]], s=[num(x, 4) for x in r["s"]]) for r in d_[1]])
    try:
        sf = make_overview(itable, "linear" if "linear" in probes else default_probe, "native")
        if sf is not None:
            sf.update_layout(title=dict(text="BrainFMBench overview · linear probe · skull stripped input · held out test", x=0.01), margin=dict(t=110))
            sf.write_image(os.path.join(REPO, "figures", "leaderboard_overview.png"), scale=2)
            print("wrote overview png")
    except Exception as e:
        print(f"overview png export failed: {e}")
    os.makedirs(os.path.dirname(out_html), exist_ok=True)
    src_png = os.path.join(REPO, "figures", "leaderboard_overview.png")
    if os.path.isfile(src_png):
        shutil.copyfile(src_png, os.path.join(os.path.dirname(out_html), "overview.png"))
    for f_ in ("favicon.png", "favicon.svg", "apple-touch-icon.png"):
        shutil.copyfile(os.path.join(REPO, "docs", "assets", f_), os.path.join(os.path.dirname(out_html), f_))
    import datetime
    import html as _h
    # the page loads plotly.js itself, after the table; take the matching version from plotly's own script tag
    tag = re.search(r'src="(https://cdn[^"]+)"(?: integrity="([^"]+)")?', go.Figure().to_html(full_html=False, include_plotlyjs="cdn"))
    n_fs = sum(1 for m in order if m.startswith("FS "))
    here = os.path.join(REPO, "scripts", "page")
    read = lambda f_: open(os.path.join(here, f_)).read()
    fill = {
        "SEO": seo_head("BrainFMBench Leaderboard: brain MRI foundation models", PAGES_URL),
        "CSS": read("leaderboard.css"), "JS": read("leaderboard.js"), "DOCS": DOCS_URL, "HOME": PAGES_URL,
        "MARK": open(os.path.join(REPO, "docs", "assets", "logo.svg")).read().strip(),
        "N_MODELS": str(len(order) - n_fs), "N_FS": str(n_fs), "N_DATASETS": str(len(DATASETS)),
        "N_SUBJECTS": f"{sum(_n_subjects(ds) for ds in DATASETS):,}",
        "SWAP": ", ".join(_h.escape(m) for m in swap_models), "SWAP_HIDDEN": "" if "alt" in views else " hidden",
        "BOARDS_HIDDEN": "" if "whole" in views else " hidden",
        **{k: str(len({k_[1] for k_ in itable if not k_[1].startswith("FS ") and (k_[2] == WHOLE) == w}))
           for k, w in (("N_BRAIN", False), ("N_WHOLE", True))},
        "NEXT_HIDDEN": "" if NEXT_DATASETS else " hidden", "NEXT_WHEN": NEXT_WHEN,
        "NEXT_DATA": _json.dumps(next_data(itable), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"),
        "NEXT": (f' <a href="#next">{", ".join(NEXT_DATASETS[:-1])} and {NEXT_DATASETS[-1]}</a> come next.'
                 if len(NEXT_DATASETS) > 1 else ""),
        "DATE": datetime.date.today().strftime("%B %-d, %Y"),
        "PLOT": fig.to_json().replace("</", "<\\/"), "PLOTLY": tag.group(1), "PLOTLY_SRI": tag.group(2) or "",
        "TABLES": extra_html, "DATA": _json.dumps(ov, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"),
    }
    page = read("leaderboard.html")
    page = re.sub(r"\{\{(\w+)\}\}", lambda m_: fill[m_.group(1)], page)
    with open(out_html, "w") as f:
        f.write(page)
    print(f"Wrote {out_html}")
    try:
        leaderboard_screenshot(out_html, os.path.join(REPO, "figures", "leaderboard.png"))
        print("wrote leaderboard picture")
    except Exception as e:
        print(f"leaderboard picture failed, keeping the old one: {e}")


# every task reports all of its metrics: (result key, label, decimals, higher is better)
CLS_METRICS = [("test_acc", "bal acc", 3, True), ("test_auc", "AUC", 3, True)]
REG_METRICS = [("test_mae", "MAE", 2, False), ("test_r2", "R²", 3, True)]
TASK_TABLES = [
    ("sex", "Sex", CLS_METRICS),
    ("age", "Age", REG_METRICS),
    ("bmi", "BMI", REG_METRICS),
    ("p_factor_nonzero", "p factor ≠ 0", CLS_METRICS),
    ("p_factor", "p factor", REG_METRICS),
    ("internalizing", "Internalizing", REG_METRICS),
    ("externalizing", "Externalizing", REG_METRICS),
    ("handedness", "Handedness", CLS_METRICS),
    ("cognition", "Cognition", REG_METRICS),
    ("symptoms", "Symptoms", REG_METRICS),
    ("adhd", "ADHD", CLS_METRICS),
    ("autism", "Autism", CLS_METRICS),
    ("diagnosis", "Diagnosis", CLS_METRICS),
    ("mci", "MCI", CLS_METRICS),
]


def load_meta():
    import yaml
    meta = {}
    for path in sorted(glob.glob(os.path.join(REPO, "models", "*", "model.yaml"))):
        try:
            y = yaml.safe_load(open(path)) or {}
        except Exception as e:
            print(f"skip {path}: {e}")
            continue
        if y.get("name"):
            meta[y["name"]] = y
    return meta


def _links(y):
    out = []
    for key, label in (("paper", "paper"), ("model_card", "model card"), ("code", "code"), ("project", "project")):
        v = str(y.get(key) or "").split()[0] if y.get(key) else ""
        if v.startswith("http") and "private" not in str(y.get(key)):
            out.append((label, v))
    return out


PROBES = [("linear", "Linear probe"), ("rf", "RandomForest probe")]
TASK_TITLE = {task: title for task, title, _ in TASK_TABLES}
METRIC = {(task, key): dict(label=label, places=places, higher=higher)
          for task, _, metrics in TASK_TABLES for key, label, places, higher in metrics}


def _mlabel(t, key):
    m = METRIC[(t, key)]
    return f"{m['label']} {'↑' if m['higher'] else '↓'}"


def build_entries(rows, meta):
    """One leaderboard row per (probe, model, preprocessing): {(dataset, task, metric): (mean, text)}."""
    ent = {}
    for r in rows:
        t = r.get("task")
        m = r["model"]
        prep = r.get("preprocessing") or meta.get(m, {}).get("preprocessing", "turboprep")
        for (task, key), spec in METRIC.items():
            if task != t or r.get(key + "_mean") is None:
                continue
            mu = r[key + "_mean"]
            cell = (mu, fmt(mu, r.get(key + "_std"), spec["places"]))
            ent.setdefault((r.get("probe", "rf"), m, prep), {})[(r["dataset"], t, key)] = cell
    return ent


def _cols(ent):
    """(dataset, task, metric) columns that have at least one result."""
    have = {c for cells in ent.values() for c in cells}
    return [(ds, t, key) for ds in DATASETS for t, _, metrics in TASK_TABLES
            for key, *_ in metrics if (ds, t, key) in have]


def _best(ent):
    """Best mean per (probe, dataset, task, metric)."""
    best = {}
    for (probe, _m, _p), cells in ent.items():
        for (ds, t, key), (mu, _txt) in cells.items():
            k = (probe, ds, t, key)
            hi = METRIC[(t, key)]["higher"]
            if k not in best or (mu > best[k] if hi else mu < best[k]):
                best[k] = mu
    return best


def _boards(ent):
    """(title, rows, best) of the skull stripped and the whole head leaderboard, so that bold never crosses the two"""
    for title, whole in (("Skull stripped", False), ("Whole head", True)):
        sub = {k: v for k, v in ent.items() if k[1].startswith("FS ") or (k[2] == WHOLE) == whole}
        if any(not k[1].startswith("FS ") for k in sub):
            yield title, sub, _best(sub)


def _probe_keys(ent, probe):
    return sorted((k for k in ent if k[0] == probe), key=lambda k: (k[1].lower(), k[2]))


def task_tables_md(ent, meta):
    cols, lines = _cols(ent), []
    for title, sub, best in _boards(ent):
        lines += [f"## {title}", "", "| Probe | Model | Preprocessing | "
                  + " | ".join(f"{ds} {TASK_TITLE[t]} {_mlabel(t, key)}" for ds, t, key in cols) + " |",
                  "|---|---|---|" + "---|" * len(cols)]
        for probe, label in PROBES:
            for k in _probe_keys(sub, probe):
                _, m, prep = k
                name = m + (" †" if meta.get(m, {}).get("note") else "")
                vals = []
                for c in cols:
                    mu, txt = sub[k].get(c, (None, "-"))
                    vals.append(f"**{txt}**" if mu is not None and mu == best.get((probe,) + c) else txt)
                lines.append(f"| {label.split()[0]} | {name} | {prep} | " + " | ".join(vals) + " |")
        lines += ["", "_Bold: best per column within each probe._", ""]
    return lines


def notes_md(meta):
    return [f"† **{n}:** {y['note'].strip()}" for n, y in sorted(meta.items()) if y.get("note")]


def models_md(meta, present):
    lines = ["| Model | Preprocessing | Dim | Links |", "|---|---|---|---|"]
    for n in sorted(present):
        y = meta.get(n, {})
        links = " · ".join(f"[{l}]({u})" for l, u in _links(y)) or "-"
        lines.append(f"| {n} | {(y.get('preprocessing_label') or y.get('preprocessing', '-'))} | {y.get('embedding_dim', '-')} | {links} |")
    return lines


def tables_html(ent, meta, present):
    import html as _h
    e = _h.escape
    cols, boards = _cols(ent), list(_boards(ent))
    ncol = 2 + len(cols)
    span = lambda pred: sum(1 for c in cols if pred(c))
    ds_hdr = [ds for ds in DATASETS if span(lambda c: c[0] == ds)]
    task_hdr = [(ds, t) for ds in ds_hdr for t, *_ in TASK_TABLES if span(lambda c: c[:2] == (ds, t))]
    out = ["<h2 id=\"scores\">All scores</h2>",
           "<p class=\"sub\">Held out test, mean ± std over 5 seeds. Rows are grouped by probe; "
           "click a column to sort within each probe, click again to reverse. Bold marks the best "
           "value per column within a probe and leaderboard. There is no single overall score.</p>",
           "<div class=\"scroll\"><table id=\"lb\"><thead><tr>"
           "<th rowspan=\"3\" data-col=\"0\" data-dir=\"1\">Model <span class=\"arr\">&#8645;</span></th>"
           "<th rowspan=\"3\" data-col=\"1\" data-dir=\"1\">Preprocessing <span class=\"arr\">&#8645;</span></th>"
           + "".join(f"<th colspan=\"{span(lambda c: c[0] == ds)}\" class=\"ds\">{e(ds)}</th>" for ds in ds_hdr)
           + "</tr><tr>"
           + "".join(f"<th colspan=\"{span(lambda c: c[:2] == (ds, t))}\" class=\"ds\">{e(TASK_TITLE[t])}</th>"
                     for ds, t in task_hdr)
           + "</tr><tr>"
           + "".join(f"<th data-col=\"{k}\" data-dir=\"{-1 if METRIC[(t, key)]['higher'] else 1}\">"
                     f"{e(_mlabel(t, key))} <span class=\"arr\">&#8645;</span></th>"
                     for k, (ds, t, key) in enumerate(cols, 2)) + "</tr></thead>"]
    for probe, label in PROBES:
        keys = [(k, title == "Whole head", best) for title, sub, best in boards for k in _probe_keys(sub, probe)]
        if not keys:
            continue
        out.append(f"<tbody data-probe=\"{e(probe)}\"><tr class=\"grp\"><th colspan=\"{ncol}\">{e(label)}</th></tr>")
        for k, whole, best in keys:
            _, m, prep = k
            name = e(m) + (" &dagger;" if meta.get(m, {}).get("note") else "")
            tds = []
            for c in cols:
                mu, txt = ent[k].get(c, (None, "-"))
                key = "" if mu is None else repr(mu)
                cls = ' class="best"' if mu is not None and mu == best.get((probe,) + c) else ""
                tds.append(f"<td data-v=\"{key}\"{cls}>{e(txt)}</td>")
            out.append(f"<tr data-prep=\"{e(prep)}\" data-modes=\"{' '.join(v for v in _modes(m, prep) if (v == 'whole') == whole)}\"><td data-v=\"{e(m.lower())}\">{name}</td>"
                       f"<td data-v=\"{e(prep)}\">{e(prep)}</td>{''.join(tds)}</tr>")
        out.append("</tbody>")
    out.append("</table></div>")
    out.append("""<script>
document.querySelectorAll('#lb th[data-col]').forEach(function (th) {
  th.style.cursor = 'pointer';
  th.addEventListener('click', function () {
    var c = +th.dataset.col, d = +th.dataset.dir;
    document.querySelectorAll('#lb tbody').forEach(function (tb) {
      var rows = Array.from(tb.rows).filter(function (r) { return !r.classList.contains('grp'); });
      rows.sort(function (a, b) {
        var x = a.cells[c].dataset.v, y = b.cells[c].dataset.v;
        if (x === '') return 1; if (y === '') return -1;
        var nx = parseFloat(x), ny = parseFloat(y);
        return (isNaN(nx) ? x.localeCompare(y) : nx - ny) * d;
      });
      rows.forEach(function (r) { tb.appendChild(r); });
    });
    document.querySelectorAll('#lb th').forEach(function (h) {
      h.classList.remove('on');
      var a = h.querySelector('.arr'); if (a) a.innerHTML = '&#8645;';
    });
    th.classList.add('on'); th.querySelector('.arr').innerHTML = d > 0 ? '&#9650;' : '&#9660;';
    th.dataset.dir = -d;
  });
});
</script>""")
    out.append("<div id=\"notes\"></div>")
    for n, y in sorted(meta.items()):
        if y.get("note"):
            out.append(f"<p class=\"note\">&dagger; <b>{e(n)}:</b> {e(y['note'].strip())}</p>")
    out.append("<h2 id=\"models\">Models</h2><div class=\"scroll\"><table class=\"plain\"><thead><tr><th>Model</th><th>Preprocessing</th>"
               "<th>Dim</th><th>Links</th></tr></thead><tbody>")
    for n in sorted(present):
        y = meta.get(n, {})
        links = " &middot; ".join(f"<a href=\"{e(u)}\">{e(l)}</a>" for l, u in _links(y)) or "-"
        out.append(f"<tr><td>{e(n)}</td><td>{e(str((y.get('preprocessing_label') or y.get('preprocessing', '-'))))}</td>"
                   f"<td>{e(str(y.get('embedding_dim', '-')))}</td><td>{links}</td></tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def main():
    rows = load_rows()
    table, itable = {}, {}
    for r in rows:
        prep = r.get("preprocessing", "turboprep")
        itable.setdefault((r.get("probe", "rf"), r["model"], prep, r["dataset"]), {})[r["task"]] = r
    _set_native(itable)
    # the static figure shows the linear probe on each model's own preprocessing
    for r in rows:
        prep = r.get("preprocessing", "turboprep")
        if r.get("probe", "rf") == "linear" and _in_view(r["model"], prep, "native"):
            table.setdefault((r["model"], r["dataset"]), {})[r["task"]] = r

    display = []
    for (model, dataset), tasks in table.items():
        sex = tasks.get("sex", {}); age = tasks.get("age", {}); bmi = tasks.get("bmi", {})
        display.append({
            "model": model, "dataset": dataset,
            "sex_acc": sex.get("test_acc_mean"),
            "sex_cell": fmt(sex.get("test_acc_mean"), sex.get("test_acc_std")),
            "age_cell": fmt(age.get("test_mae_mean"), age.get("test_mae_std"), 2),
            "bmi_cell": fmt(bmi.get("test_mae_mean"), bmi.get("test_mae_std"), 2),
        })
    display.sort(key=lambda d: (d["sex_acc"] is not None, d["sex_acc"] or 0), reverse=True)

    fig_path = os.path.join(REPO, "figures", "leaderboard_boxplots.png")
    try:
        make_boxplots(table, fig_path)
        fig_ok = True
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"figure generation failed: {e}")
        fig_ok = False

    meta = load_meta()
    present = {r["model"] for r in rows}
    ent = build_entries(rows, meta)
    try:
        make_interactive(itable, os.path.join(REPO, "site", "index.html"),
                         tables_html(ent, meta, present))
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"interactive figure failed: {e}")
    os.makedirs(os.path.join(REPO, "site"), exist_ok=True)
    write_llms_txt(os.path.join(REPO, "site", "llms.txt"))
    write_site_root_files(os.path.join(REPO, "site"))

    lines = [
        "# BrainFMBench Leaderboard", "",
        "Downstream probing of frozen features with a linear and a RandomForest probe, held out test. The static figures show the linear probe on the skull stripped leaderboard, each model on its own preprocessing; the interactive site switches leaderboard, probe and preprocessing.",
        "Classification reports balanced accuracy and AUC; regression reports MAE and R². Arrows mark the better direction.", "",
    ]
    if os.path.isfile(os.path.join(REPO, "figures", "leaderboard_overview.png")):
        lines += [f"[![BrainFMBench overview](figures/leaderboard_overview.png?v={_file_v('leaderboard_overview.png')})]({PAGES_URL})", ""]
    if fig_ok:
        lines += [
            f"[![Leaderboard boxplots](figures/leaderboard_boxplots.png?v={_png_v()})]({PAGES_URL})", "",
            "_Boxes show 5-fold cross-validation across 5 seeds (25 values); "
            "overlaid points show held-out test results for the same 5 seeds._", "",
            f"**[Interactive version]({PAGES_URL})**", "",
        ]
    lines += [f"_Held out test, mean ± std over 5 seeds. There is no single overall score; "
              f"sort by task on the [interactive site]({PAGES_URL})._", ""]
    lines += task_tables_md(ent, meta) + notes_md(meta) + ["", "### Models", ""] + models_md(meta, present)
    lines += ["", "_Auto-generated from `models/*/results.json`. Do not edit by hand._"]

    with open(os.path.join(REPO, "LEADERBOARD.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote LEADERBOARD.md  ({len(ent)} leaderboard rows)")

    # inject leaderboard (figure + table) into README.md between markers
    readme = os.path.join(REPO, "README.md")
    if os.path.isfile(readme):
        blk = ["<!-- LEADERBOARD:START -->", ""]
        if fig_ok:
            shot = os.path.isfile(os.path.join(REPO, "figures", "leaderboard.png"))
            img = (f"[![The BrainFMBench leaderboard: one row per model, one column per task and dataset, the best score of each column boxed"
                   f"{'. Below it, the datasets that come next with their FreeSurfer scores' if NEXT_DATASETS else ''}]"
                   f"(figures/leaderboard.png?v={_file_v('leaderboard.png')})]({PAGES_URL})" if shot
                   else f"[![Leaderboard boxplots](figures/leaderboard_boxplots.png?v={_png_v()})]({PAGES_URL})")
            blk += [img, "",
                    f"**[Interactive version]({PAGES_URL})**", ""]
        # name every model in plain text, so searches for a model name find the benchmark
        blk += ["**Models:** " + " · ".join(f"[{n}]({DOCS_URL}models/{f}/)" for n, f in _model_pages()), "",
                f"**Paper ready LaTeX table** of every model: [use in your paper]({DOCS_URL}results/#use-in-your-paper)", ""]
        # keep the README first screen short: figure and links only; full tables live in LEADERBOARD.md
        blk += [f"Full tables with every dataset, task and probe, plus model details: [`LEADERBOARD.md`](LEADERBOARD.md).",
                "", "<!-- LEADERBOARD:END -->"]
        blk_text = "\n".join(blk)
        c = open(readme).read()
        a, b = "<!-- LEADERBOARD:START -->", "<!-- LEADERBOARD:END -->"
        if a in c and b in c:
            c = c.split(a)[0] + blk_text + c.split(b)[1]
            mb = _map_block()
            if mb and "<!-- MAP:START -->" in c and "<!-- MAP:END -->" in c:
                c = c.split("<!-- MAP:START -->")[0] + mb + c.split("<!-- MAP:END -->")[1]
            open(readme, "w").write(c)
            print(f"Injected leaderboard into {readme}")
            import glob, re
            root = os.path.dirname(os.path.abspath(readme))
            # count distinct model names, not folders: one model can have several preprocessing folders
            import yaml
            n = len({(yaml.safe_load(open(os.path.join(os.path.dirname(r), "model.yaml"))) or {}).get("name", r)
                     for r in glob.glob(os.path.join(root, "models", "*", "results.json"))})
            c2 = re.sub(r"_Models-\d+-", f"_Models-{n}-", c)
            c2 = re.sub(r"_Datasets-\d+-", f"_Datasets-{len(DATASETS) + len(NEXT_DATASETS)}-", c2)
            preps = {(yaml.safe_load(open(p)) or {}).get("preprocessing")
                     for p in glob.glob(os.path.join(root, "models", "*", "model.yaml"))} - {None, "freesurfer"}
            c2 = re.sub(r"/Preprocessing_options-\d+-", f"/Preprocessing_options-{len(preps)}-", c2)
            if c2 != c:
                open(readme, "w").write(c2)
                print(f"Models badge -> {n}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
