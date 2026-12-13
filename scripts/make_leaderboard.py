#!/usr/bin/env python3

import glob
import json
import os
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
]

SEP_COLOR = "black"; SEP_LW = 1.5
XTICK_FS = 16; YTICK_FS = 11; YTITLE_FS = 18; DS_FS = 24; LEGEND_FS = 13


def fmt(mean, std, places=3):
    if mean is None:
        return "-"
    return f"{mean:.{places}f} ± {std:.{places}f}"


def load_rows():
    rows = []
    import yaml
    for path in sorted(glob.glob(os.path.join(REPO, "models", "*", "results.json"))):
        try:
            # several folders can share a model name, one per preprocessing; take the
            # preprocessing from each folder's own model.yaml when a row lacks it
            ypath = os.path.join(os.path.dirname(path), "model.yaml")
            prep = (yaml.safe_load(open(ypath)) or {}).get("preprocessing") if os.path.isfile(ypath) else None
            for r in json.load(open(path)):
                if prep and not r.get("preprocessing"):
                    r["preprocessing"] = prep
                rows.append(r)
        except Exception as e:
            print(f"skip {path}: {e}")
    return rows


def dummy_baseline(dataset, task, is_cls):
    lab_path = os.path.join(REPO, "labels", dataset + ".csv")
    if not os.path.isfile(lab_path):
        return None
    lab = pd.read_csv(lab_path)
    if task not in lab.columns:
        return None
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
    fig = plt.figure(figsize=(16, 6.7 * len(BOX_ROWS)))
    outer = GridSpec(len(BOX_ROWS), 1, figure=fig, hspace=0.55,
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
    for row_i, (row_label, task, is_cls, metric_ylabel, box_key, dot_key) in enumerate(BOX_ROWS):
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

SITE_DESCRIPTION = ("BrainFMBench is an open, living benchmark of frozen structural brain MRI foundation models. "
                    "Every model is probed with the same linear and random forest probes on open Reproducible Brain Charts "
                    "cohorts for sex, age, BMI and mental health, next to FreeSurfer and untrained baselines.")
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
        elif name == "un-CNN":
            base.append(f"- [un-CNN]({link}): untrained 3D CNN with frozen random weights" if link else "- un-CNN")
        else:
            fms.append(f"- [{name}]({link})" if link else f"- {name}")
    fms.sort(key=str.lower)
    base.sort(key=str.lower)
    out = [
        "# BrainFMBench", "",
        "> " + SITE_DESCRIPTION, "",
        "BrainFMBench is maintained by the EPICS Lab at the Krembil Centre for Neuroinformatics, CAMH, Toronto. "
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
        f"- [Protocol]({DOCS_URL}protocol/): 10 percent held out test set over five seeds, 5 fold cross validation, "
        "linear and random forest probes, balanced accuracy and AUC for classification, MAE and R2 for regression",
        f"- [Tasks]({DOCS_URL}tasks/)",
        f"- [Submit a model]({DOCS_URL}submit/)",
        f"- [Cite]({DOCS_URL}cite/)",
        "- [GitHub repository](https://github.com/epics-lab/BrainFMBench)", "",
        "## Datasets", "",
        "Open cohorts from Reproducible Brain Charts (https://reprobrainchart.github.io/): " + ", ".join(DATASETS) + ".", "",
        "## Foundation models evaluated", "", *fms, "",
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
        by.setdefault(name, {})[m.get("preprocessing", "turboprep")] = os.path.basename(d)
    out = []
    for name, preps in by.items():
        nat = _NATIVE.get(name, (None,))[0] if name in _NATIVE else None
        out.append((name, preps.get(nat) or preps[sorted(preps)[0]]))
    return sorted(out, key=lambda x: (x[0].startswith("FS "), x[0].lower()))


# pin colors per model family, in docs/institutions.yaml order; the docs map uses the same list
# one clearly different color per model family (Tableau 10 without grey, then charcoal, magenta, navy);
# add more before the list runs out, or two families will share a color
MAP_COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#59a14f", "#b07aa1", "#76b7b2", "#ff9da7", "#9c755f", "#edc948",
              "#3b3b3b", "#d81b60", "#1f3a93"]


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
                      f"{len(names)} institutions in {len(countries)} countries, from each model's paper. "
                      f"**[Interactive map]({DOCS_URL})** with links to every model page.", "",
                      "<!-- MAP:END -->"])

SOCIAL_IMAGE = "https://www.epics-lab.ca/BrainFMBench/docs/assets/social.png"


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
                             "externalizing", "handedness"],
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


# Two views. "native": every model on its own preprocessing (rigid turboprep for models
# submitted that way, affine for Neuro-JEPA, CAT12, FreeSurfer, raw). "alt": models that we
# also ran on the other turboprep registration switch to it; everything else stays.
VIEW_PREPS = [("native", "own preprocessing"), ("alt", "other turboprep registration")]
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
            ("handedness", "Handedness", True)]
# metric set -> (classification, regression): (result key, label)
OV_METRICS = {"main": (("test_acc", "bal acc ↑"), ("test_mae", "MAE ↓")),
              "alt": (("test_auc", "AUC ↑"), ("test_r2", "R² ↑"))}
OV_METRIC_NAMES = [("main", "balanced accuracy and MAE"), ("alt", "AUC and R²")]
OV_PREP = {"turboprep": "rigid", "turboprep-affine": "affine", "cat12": "CAT12", "freesurfer": "FreeSurfer", "raw": "raw"}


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


def _ov_chance(ds, t, key):
    """Chance level: 0.5 for balanced accuracy and AUC, 0 for R², a mean predictor's MAE for MAE."""
    if key == "test_mae":
        if (ds, t) not in _DUMMY:
            _DUMMY[(ds, t)] = dummy_baseline(ds, t, False)
        return _DUMMY[(ds, t)]
    return 0.0 if key == "test_r2" else 0.5


def make_overview(itable, probe, view, metric="main"):
    """Task by model heatmap for one probe, one turboprep view and one metric set. Color is improvement
    over chance relative to the best model in the row; boxes mark the best model and any within one
    seed SD of it."""
    import plotly.graph_objects as go
    cls_m, reg_m = OV_METRICS[metric]
    val, sd, cols = {}, {}, []
    for (p, m, pp, ds), tasks in itable.items():
        if p != probe or not _in_view(m, pp, view):
            continue
        # model names wrap onto two lines, as in the boxplots, so neighbouring columns never overlap
        name = display_name(m).replace("\n", "<br>")
        col = f"{name}<br><span style='font-size:10px;color:#777'>{OV_PREP.get(pp, pp)}</span>"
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
    rkey, ypos, ylab, heads, y = [], [], [], [], 0.0
    for ds in DATASETS:
        trows = [(t, n, (cls_m if c_ else reg_m)) for t, n, c_ in OV_TASKS if any((c, ds, t) in val for c in cols)]
        trows = [(t, n, mt) for t, n, mt in trows if _ov_chance(ds, t, mt[0]) is not None]
        if not trows:
            continue
        heads.append((y, ds)); y += 1
        for t, n, mt in trows:
            rkey.append((ds, t, mt[0])); ypos.append(y)
            ylab.append(f"{n}  <span style='color:#999'>{mt[1]} · n={_n_subjects(ds, t)}</span>"); y += 1
        y += 0.35
    nan = float("nan")
    M = np.array([[val.get((c, ds, t), nan) for c in cols] for ds, t, _ in rkey])
    SD = np.array([[sd.get((c, ds, t), nan) for c in cols] for ds, t, _ in rkey])
    S = np.zeros_like(M)
    G = np.zeros_like(M)
    for i, (ds_, t_, mk) in enumerate(rkey):
        ch = _ov_chance(ds_, t_, mk)
        # MAE: lower is better, gain is the fraction of the mean predictor's error removed
        g = (ch - M[i]) / ch if mk == "test_mae" else M[i] - ch
        G[i] = g
        best = np.nanmax(g)
        S[i] = np.clip(g / best, 0, None) if best > 0 else 0
        if best < 0.1:
            S[i] = S[i] * max(best, 0) / 0.1
        S[i][np.isnan(M[i])] = nan
    # column order: average only over rows where some model is clearly above chance (best gain of
    # at least 0.1); rows where everyone is near chance do not decide the order
    sig = [i for i in range(len(rkey)) if np.nanmax(G[i]) >= 0.1] or list(range(len(rkey)))
    order = np.argsort(-np.nanmean(np.where(np.isnan(S[sig]), 0, S[sig]), axis=0), kind="stable")
    M, SD, S = M[:, order], SD[:, order], S[:, order]
    cols = [cols[j] for j in order]
    fig = go.Figure()
    for i, yy in enumerate(ypos):
        # 2 decimals, more (up to 4) when the best and the runner up would otherwise print the same
        vals = np.sort(M[i][~np.isnan(M[i])])
        if rkey[i][2] != "test_mae":
            vals = vals[::-1]
        dec = 2
        while dec < 4 and len(vals) > 1 and vals[0] != vals[1] and f"{vals[0]:.{dec}f}" == f"{vals[1]:.{dec}f}":
            dec += 1
        txt = ["" if np.isnan(v) else f"{v:.{dec}f}" for v in M[i]]
        hov = ["" if np.isnan(v) else f"{v:.3f} ± {s:.3f}" for v, s in zip(M[i], SD[i])]
        fig.add_trace(go.Heatmap(
            z=[S[i]], x=cols, y=[yy], text=[txt], customdata=[hov], texttemplate="%{text}",
            textfont=dict(size=12, color="#222"), xgap=3, ygap=3, showscale=False, hoverongaps=False,
            colorscale=[[0, "#f4f4f2"], [0.5, "#bfd9cf"], [1, "#5fa58c"]], zmin=0, zmax=1,
            hovertemplate="%{x}<br>" + rkey[i][0] + " " + ylab[i] + ": %{customdata} over 5 seeds<extra></extra>"))
        if np.all(np.isnan(M[i])):
            continue
        # Box: the best model in the row for its metric (lowest MAE, highest otherwise)
        low = rkey[i][2] == "test_mae"
        best_v = np.nanmin(M[i]) if low else np.nanmax(M[i])
        tied = np.where(np.isclose(M[i], best_v, rtol=0, atol=1e-12))[0]
        if len(tied) == np.sum(~np.isnan(M[i])) or (rkey[i][2] == "test_acc" and np.isclose(best_v, 0.5)):
            continue  # all tied, or the top balanced accuracy is exactly 0.5 (majority class): no best model
        for j in tied:
            fig.add_shape(type="rect", x0=j - 0.47, x1=j + 0.47, y0=yy - 0.45, y1=yy + 0.45,
                          line=dict(color="#1f4e3d", width=2))
    for yy, ds in heads:
        fig.add_annotation(x=-0.5, y=yy + 0.15, xref="x", yref="y", text=f"<b>{ds}</b>  <span style='color:#777'>n={_n_subjects(ds)}</span>", showarrow=False,
                           xanchor="left", font=dict(size=15, color="#1f3b4d"))
        fig.add_shape(type="line", x0=-0.5, x1=len(cols) - 0.5, y0=yy + 0.48, y1=yy + 0.48,
                      line=dict(color="#9aa8b1", width=1))
    fig.update_layout(
        xaxis=dict(side="top", tickangle=0, tickfont=dict(size=11), showgrid=False, zeroline=False),
        yaxis=dict(autorange="reversed", tickvals=ypos, ticktext=ylab, tickfont=dict(size=12), showgrid=False, zeroline=False),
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
    views = ["native", "alt"] if swap_models else ["native"]
    default_view = "native"
    default_probe = "linear" if "linear" in probes else probes[0]

    ncol = len(DATASETS)
    fig = make_subplots(rows=len(BOX_ROWS), cols=ncol,
                        subplot_titles=DATASETS + [""] * ncol * (len(BOX_ROWS) - 1),
                        horizontal_spacing=0.05, vertical_spacing=0.09)
    in_legend = set()
    default_cats = {}
    for r, (row_label, task, is_cls, metric_ylabel, box_key, dot_key) in enumerate(BOX_ROWS, 1):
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
        template="plotly_white", boxmode="overlay", height=430 * len(BOX_ROWS),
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
        static.update_layout(title_text=f"BrainFMBench leaderboard ({dict(PROBES)[s_probe]}, each model on its own preprocessing)", width=1300)
        static.write_image(os.path.join(REPO, "figures", "leaderboard_boxplots.png"), scale=2)
        print("wrote plotly png")
    except Exception as e:
        print(f"plotly png export failed, keeping matplotlib png: {e}")

    ov = {}
    for p_ in probes:
        for v_ in views:
            for m_, _ in OV_METRIC_NAMES:
                f_ = make_overview(itable, p_, v_, m_)
                if f_ is not None:
                    ov[f"{p_}|{v_}|{m_}"] = _json.loads(f_.to_json())
    try:
        sf = make_overview(itable, "linear" if "linear" in probes else default_probe, "native")
        if sf is not None:
            sf.update_layout(title=dict(text="BrainFMBench overview · linear probe · own preprocessing · held out test", x=0.01), margin=dict(t=110))
            sf.write_image(os.path.join(REPO, "figures", "leaderboard_overview.png"), scale=2)
            print("wrote overview png")
    except Exception as e:
        print(f"overview png export failed: {e}")
    # static overview shown until Plotly has loaded and drawn the interactive heatmap
    ph = ""
    src_png = os.path.join(REPO, "figures", "leaderboard_overview.png")
    if os.path.isfile(src_png):
        os.makedirs(os.path.dirname(out_html), exist_ok=True)
        shutil.copyfile(src_png, os.path.join(os.path.dirname(out_html), "overview.png"))
        ph = (f'<img id="ovph" src="overview.png?v={_file_v("leaderboard_overview.png")}" '
              'alt="BrainFMBench overview heatmap, loading the interactive version" style="width:100%;height:auto">')
    ovhtml = ('<h2 style="margin:18px 0 2px">Overview</h2><div class="ctl"><label>Metric <select id="selMetric">'
              + "".join(f'<option value="{m_}"{" selected" if m_ == "main" else ""}>{t_}</option>' for m_, t_ in OV_METRIC_NAMES)
              + '</select></label></div><div class="sub">Held out test. Color: improvement over chance, relative to the best '
              'model in each row; pale rows are near chance. Arrows give the direction: ↑ higher is better, ↓ lower is better. Chance is 0.5 for balanced accuracy and AUC, 0 for R², and for '
              'MAE the error of predicting the training mean, so MAE color is the fraction of that error removed. Boxed: the best '
              'model in each row. Columns are ordered by the average over rows where at least one model is clearly above chance; rows near chance for every model do not affect the order. n is the number of subjects with that label. Hover for mean ± SD over 5 seeds.</div><div id="ovplot">' + ph + '</div>')
    plot = fig.to_html(full_html=False, include_plotlyjs="cdn", div_id="lbplot",
                       config={"responsive": True, "displaylogo": False})
    import html as _h
    opt = lambda v, t, sel: f'<option value="{_h.escape(v)}"{" selected" if sel else ""}>{_h.escape(t)}</option>'
    controls = (
        '<div class="ctl"><label>Probe <select id="selProbe">'
        + "".join(opt(p, dict(PROBES)[p], p == default_probe) for p in probes)
        + "</select></label></div>")
    names = ", ".join(_h.escape(display_name(m).replace("-\n", "-").replace("\n", " ")) for m in swap_models)
    prep_ctl = "" if "alt" not in views else (
        '<div class="prepctl"><label><input type="checkbox" id="chkAlt"'
        '> <b>Registration sensitivity</b>: swap rigid and affine turboprep</label>'
        '<div class="sub">Unchecked, every model uses its own preprocessing. Checked, the models we also ran '
        f"on the other turboprep registration ({names}) switch from rigid to affine registration to MNI 1 mm. "
        "Models with only one registration or their own pipeline (CAT12, FreeSurfer, raw) do not change. "
        "The table below follows the same setting.</div></div>")
    script = """<script>
(function () {
  var gd = document.getElementById('lbplot');
  var VIEWS = """ + _json.dumps([v for v, _ in VIEW_PREPS]) + """;
  var OV = """ + _json.dumps(ov) + """;
  function apply() {
    var probe = document.getElementById('selProbe').value;
    var chk = document.getElementById('chkAlt');
    var prep = chk && chk.checked ? 'alt' : 'native';
    var vis = [], cats = {}, seen = {}, legend = [];
    gd.data.forEach(function (t) {
      var on = t.meta && t.meta.probe === probe && t.meta.modes.indexOf(prep) >= 0;
      vis.push(on);
      var ax = (t.xaxis || 'x').replace('x', 'xaxis');
      cats[ax] = cats[ax] || [];
      if (on && t.q1 && cats[ax].indexOf(t.x[0]) < 0) cats[ax].push(t.x[0]);
      var show = on && !!t.q1 && !seen[t.name];
      if (show) seen[t.name] = true;
      legend.push(show);
    });
    var ms = document.getElementById('selMetric');
    var k = probe + '|' + prep + '|' + (ms ? ms.value : 'main');
    var ph = document.getElementById('ovph');
    if (OV[k] && ph) ph.remove();
    if (OV[k]) Plotly.react('ovplot', OV[k].data, OV[k].layout, {displayModeBar: false, responsive: true});
    Plotly.restyle(gd, {visible: vis, showlegend: legend});
    var lay = {};
    Object.keys(cats).forEach(function (ax) { lay[ax + '.categoryarray'] = cats[ax]; });
    Plotly.relayout(gd, lay);
    document.querySelectorAll('#lb tbody').forEach(function (tb) {
      var pOk = tb.dataset.probe === probe, any = false;
      Array.from(tb.rows).forEach(function (r) {
        if (r.classList.contains('grp')) return;
        var on = pOk && r.dataset.modes.split(' ').indexOf(prep) >= 0;
        r.style.display = on ? '' : 'none'; any = any || on;
      });
      tb.style.display = any ? '' : 'none';
    });
  }
  document.getElementById('selProbe').addEventListener('change', apply);
  var ms = document.getElementById('selMetric'); if (ms) ms.addEventListener('change', apply);
  var chk = document.getElementById('chkAlt'); if (chk) chk.addEventListener('change', apply);
  if (window.Plotly && gd.data) apply(); else window.addEventListener('load', apply);
})();
</script>"""
    os.makedirs(os.path.dirname(out_html), exist_ok=True)
    with open(out_html, "w") as f:
        f.write(
            "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<title>BrainFMBench: brain MRI foundation model benchmark and leaderboard</title>"
            + seo_head("BrainFMBench Leaderboard: brain MRI foundation models", PAGES_URL) +
            "<style>body{font-family:system-ui,sans-serif;max-width:1400px;margin:0 auto;padding:16px;color:#222}table{border-collapse:collapse;margin:8px 0 20px;font-size:14px}th,td{border:1px solid #ddd;padding:6px 10px;text-align:left}th{background:#f4f6f8}tr:nth-child(even) td{background:#fafbfc}.sub{color:#666;font-weight:normal;font-size:0.9em}.note{max-width:900px;color:#444}th.on{background:#e3e9f0}.arr{color:#889;font-size:0.85em;margin-left:4px}th.on .arr{color:#1a5fb4}th[data-col]:hover{background:#eaeef3}tr.grp th{background:#e8edf2;text-align:left;font-size:13px;letter-spacing:.02em}th.ds{text-align:center}td.best{font-weight:600}"
            ".ctl{position:sticky;top:0;z-index:5;background:#fff;padding:8px 0;border-bottom:1px solid #eee;display:flex;gap:18px;flex-wrap:wrap}.ctl select{font-size:14px;padding:3px 6px;margin-left:6px}"
            ".prepctl{margin:4px 0 18px;padding:10px 14px;border:1px solid #dde3ea;border-radius:6px;background:#f7f9fb;max-width:900px}.prepctl label{font-size:15px;cursor:pointer}.prepctl .sub{margin-top:4px}</style>"
            "</head><body>\n"
            "<p><a href=\"https://github.com/epics-lab/BrainFMBench\">epics-lab/BrainFMBench</a>"
            " &middot; <a href=\"https://www.epics-lab.ca/BrainFMBench/docs/\">Docs</a>"
            " &middot; auto generated from <code>models/*/results.json</code></p>\n"
            + controls + "\n" + ovhtml + "\n" + prep_ctl + "\n<h2 style=\"margin:18px 0 2px\">Detail</h2>\n" + plot + "\n" + extra_html + "\n" + script + "\n</body></html>\n")
    print(f"Wrote {out_html}")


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


def _probe_keys(ent, probe):
    return sorted((k for k in ent if k[0] == probe), key=lambda k: (k[1].lower(), k[2]))


def task_tables_md(ent, meta):
    cols, best = _cols(ent), _best(ent)
    lines = ["| Probe | Model | Preprocessing | "
             + " | ".join(f"{ds} {TASK_TITLE[t]} {_mlabel(t, key)}" for ds, t, key in cols) + " |",
             "|---|---|---|" + "---|" * len(cols)]
    for probe, label in PROBES:
        for k in _probe_keys(ent, probe):
            _, m, prep = k
            name = m + (" †" if meta.get(m, {}).get("note") else "")
            vals = []
            for c in cols:
                mu, txt = ent[k].get(c, (None, "-"))
                vals.append(f"**{txt}**" if mu is not None and mu == best.get((probe,) + c) else txt)
            lines.append(f"| {label.split()[0]} | {name} | {prep} | " + " | ".join(vals) + " |")
    return lines + ["", "_Bold: best per column within each probe._", ""]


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
    cols, best = _cols(ent), _best(ent)
    ncol = 2 + len(cols)
    span = lambda pred: sum(1 for c in cols if pred(c))
    ds_hdr = [ds for ds in DATASETS if span(lambda c: c[0] == ds)]
    task_hdr = [(ds, t) for ds in ds_hdr for t, *_ in TASK_TABLES if span(lambda c: c[:2] == (ds, t))]
    out = ["<h2>Leaderboard</h2>",
           "<p class=\"sub\">Held out test, mean ± std over 5 seeds. Rows are grouped by probe; "
           "click a column to sort within each probe, click again to reverse. Bold marks the best "
           "value per column within a probe. There is no single overall score.</p>",
           "<table id=\"lb\"><thead><tr>"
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
        keys = _probe_keys(ent, probe)
        if not keys:
            continue
        out.append(f"<tbody data-probe=\"{e(probe)}\"><tr class=\"grp\"><th colspan=\"{ncol}\">{e(label)}</th></tr>")
        for k in keys:
            _, m, prep = k
            name = e(m) + (" &dagger;" if meta.get(m, {}).get("note") else "")
            tds = []
            for c in cols:
                mu, txt = ent[k].get(c, (None, "-"))
                key = "" if mu is None else repr(mu)
                cls = ' class="best"' if mu is not None and mu == best.get((probe,) + c) else ""
                tds.append(f"<td data-v=\"{key}\"{cls}>{e(txt)}</td>")
            out.append(f"<tr data-prep=\"{e(prep)}\" data-modes=\"{' '.join(_modes(m, prep))}\"><td data-v=\"{e(m.lower())}\">{name}</td>"
                       f"<td data-v=\"{e(prep)}\">{e(prep)}</td>{''.join(tds)}</tr>")
        out.append("</tbody>")
    out.append("</table>")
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
    for n, y in sorted(meta.items()):
        if y.get("note"):
            out.append(f"<p class=\"note\">&dagger; <b>{e(n)}:</b> {e(y['note'].strip())}</p>")
    out.append("<h2>Models</h2><table><thead><tr><th>Model</th><th>Preprocessing</th>"
               "<th>Dim</th><th>Links</th></tr></thead><tbody>")
    for n in sorted(present):
        y = meta.get(n, {})
        links = " &middot; ".join(f"<a href=\"{e(u)}\">{e(l)}</a>" for l, u in _links(y)) or "-"
        out.append(f"<tr><td>{e(n)}</td><td>{e(str((y.get('preprocessing_label') or y.get('preprocessing', '-'))))}</td>"
                   f"<td>{e(str(y.get('embedding_dim', '-')))}</td><td>{links}</td></tr>")
    out.append("</tbody></table>")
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
    present = {m for (m, _ds) in table}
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
        "Downstream probing of frozen features with a linear and a RandomForest probe, held out test. The static figure shows the linear probe on rigid turboprep; the interactive site switches probe and preprocessing.",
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
            ovp = os.path.isfile(os.path.join(REPO, "figures", "leaderboard_overview.png"))
            img = (f"[![BrainFMBench overview](figures/leaderboard_overview.png?v={_file_v('leaderboard_overview.png')})]({PAGES_URL})" if ovp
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
            c2 = re.sub(r"/Datasets-\d+-", f"/Datasets-{len(DATASETS)}-", c2)
            preps = {(yaml.safe_load(open(p)) or {}).get("preprocessing")
                     for p in glob.glob(os.path.join(root, "models", "*", "model.yaml"))} - {None, "freesurfer"}
            c2 = re.sub(r"/Preprocessing_options-\d+-", f"/Preprocessing_options-{len(preps)}-", c2)
            if c2 != c:
                open(readme, "w").write(c2)
                print(f"Models badge -> {n}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
