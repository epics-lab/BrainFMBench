"""Build the BrainFMBench docs source.

Copies docs/ into .docs_build/, then generates the pages that come from the repo itself:
the landing page with live numbers, one page per model and per dataset, the results page,
the submission reference (from CONTRIBUTING.md) and the release notes (from CHANGELOG.md).
Writes mkdocs.gen.yml with the generated pages in the navigation. Then run:

    python scripts/build_docs.py && mkdocs build -f mkdocs.gen.yml
"""
import csv
import datetime
import glob
import json
import os
import re
import shutil
import sys

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import make_leaderboard as L  # noqa: E402

SRC = os.path.join(REPO, "docs")
OUT = os.path.join(REPO, ".docs_build")
GH = "https://github.com/epics-lab/BrainFMBench"
SITE = L.PAGES_URL

RBC = "https://reprobrainchart.github.io/docs/datasets/"
# names as given on each dataset's Reproducible Brain Charts page; citations match labels/README.md
DATASETS = {
    "NKI": dict(full="Rockland Sample", url=RBC + "NKI",
                cite="Nooner, K. B. et al. The NKI-Rockland Sample: a model for accelerating the pace of discovery science in psychiatry. *Front. Neurosci.* 6, 152 (2012).",
                doi="https://doi.org/10.3389/fnins.2012.00152",
                note="The only cohort here with people over 25. Mental health scores exist for 139 children only."),
    "HBN": dict(full="Healthy Brain Network", url=RBC + "HBN",
                cite="Alexander, L. M. et al. An open resource for transdiagnostic research in pediatric mental health and learning disorders. *Sci. Data* 4, 170181 (2017).",
                doi="https://doi.org/10.1038/sdata.2017.181", note=""),
    "PNC": dict(full="Philadelphia Neurodevelopmental Cohort", url=RBC + "PNC",
                cite="Satterthwaite, T. D. et al. Neuroimaging of the Philadelphia Neurodevelopmental Cohort. *NeuroImage* 86, 544–553 (2014).",
                doi="https://doi.org/10.1016/j.neuroimage.2013.07.064",
                note="The largest cohort here, and the only one with the p factor zero vs nonzero task."),
    "BHRC": dict(full="Brazil High Risk Cohort", url=RBC + "BHRC",
                 cite="Salum, G. A. et al. High risk cohort study for psychiatric disorders in childhood: rationale, design, methods and preliminary results. *Int. J. Methods Psychiatr. Res.* 24, 58–73 (2015).",
                 doi="https://doi.org/10.1002/mpr.1459", note=""),
    "CCNP": dict(full="Developmental Chinese Color Nest Project", url=RBC + "dCCNP",
                 cite="Liu, S. et al. Chinese Color Nest Project: an accelerated longitudinal brain-mind cohort. *Dev. Cogn. Neurosci.* 52, 101020 (2021).",
                 doi="https://doi.org/10.1016/j.dcn.2021.101020", note=""),
    # shared outside Reproducible Brain Charts: these name their host and the terms of the labels
    "ADHD200": dict(full="ADHD-200 Sample", url="https://fcon_1000.projects.nitrc.org/indi/adhd200/", host="INDI",
                    cite="ADHD-200 Consortium. The ADHD-200 Consortium: a model to advance the translational potential of neuroimaging in clinical neuroscience. *Front. Syst. Neurosci.* 6, 62 (2012).",
                    doi="https://doi.org/10.3389/fnsys.2012.00062",
                    note="Children, teenagers and young adults with and without ADHD. The ADHD label exists for matched pairs only: a person with ADHD and a control "
                         "from the same site, with the same type of scan, of the same sex and at most two years apart. Site alone would otherwise predict the diagnosis. "
                         "Both people of a pair always stay on the same side of a split, see [Protocol](../protocol.md#splits-and-seeds). "
                         "Cognition is the full scale IQ, measured with different tests per site.",
                    baseline="From the FreeSurfer 5.3 results that INDI shares. "
                             "The sites differ in age and in the share of girls, so part of the sex and age scores is about the site: "
                             "site and age alone reach an AUC of about 0.65 for sex, and site and sex alone an error of about 2 years for age. For ADHD, site, type of scan and sex give 0.5. "
                             "For cognition, site alone explains nothing (R² 0.00) and the total cortical area an R² of 0.04. Only 25 people are left handed, so handedness is not ranked.",
                    terms="Labels are derived from the tables of the ADHD-200 Sample, which INDI shares for non commercial research"),
    "ABIDE": dict(full="Autism Brain Imaging Data Exchange I", url="https://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html", host="INDI",
                  cite="Di Martino, A. et al. The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism. *Mol. Psychiatry* 19, 659–667 (2014).",
                  doi="https://doi.org/10.1038/mp.2013.78",
                  note="Children, teenagers and adults with and without autism spectrum disorder, from 17 sites. The autism label exists for matched pairs only: a person with autism and a "
                       "control from the same site, with the same type of scan, of the same sex and at most two years apart. "
                       "Both people of a pair always stay on the same side of a split, see [Protocol](../protocol.md#splits-and-seeds). "
                       "63 controls who also seem to be in [ADHD200](adhd200.md) are left out. Cognition is the full scale IQ, measured with different tests per site. "
                       "Symptoms is the Social Responsiveness Scale, which five sites used. "
                       "Papers that use this dataset have to name the samples and acknowledge their funding, both are listed on the ABIDE I page.",
                  baseline="From the public [FreeSurfer 6 results](https://github.com/dfsp-spirit/abide_preproc_smri_freesurfer6) of Tim Schäfer. "
                           "The sites differ a lot in age, so most of the age score is about the site: site alone reaches an error of about 3.7 years and an R² of 0.54. "
                           "For sex, site alone reaches an AUC of about 0.69 and the total cortical area 0.77. For autism, site, age and sex give 0.5. "
                           "Site, age and sex say nothing about cognition or symptoms.",
                  terms="Labels are derived from the phenotypic file of ABIDE I, which INDI shares under CC BY-NC-SA 3.0. The label file and every table of features made from the scans stay under that license"),
    "PAN": dict(full="Precision Aging Network", url="https://doi.org/10.18112/openneuro.ds007522.v3.0.2", host="OpenNeuro",
                cite="Barnes, C. A. et al. Precision Aging Network: Closing the Gap Between Cognitive Healthspan and Human Lifespan. OpenNeuro, ds007522, version 3.0.2.",
                doi="https://doi.org/10.18112/openneuro.ds007522.v3.0.2",
                note="Adults from four sites, first visit only. Papers that use this dataset have to include the network's writing block, which is in the README on OpenNeuro.",
                terms="Labels come from the dataset's own tables under CC0"),
    "UCLA": dict(full="UCLA Consortium for Neuropsychiatric Phenomics", url="https://doi.org/10.18112/openneuro.ds000030.v1.0.0", host="OpenNeuro",
                 cite="Poldrack, R. A. et al. A phenome-wide examination of neural and cognitive function. *Sci. Data* 3, 160110 (2016).",
                 doi="https://doi.org/10.1038/sdata.2016.110",
                 note="Adults with and without a psychiatric diagnosis. The 48 scans with a known ghost artifact are left out. Patients and controls were not "
                      "spread evenly over the two scanners, so the diagnosis label exists for matched pairs only: a patient with schizophrenia, bipolar disorder or ADHD and a "
                      "control from the same scanner, of the same sex and at most three years apart. With 63 pairs it is shown but not ranked.",
                 baseline="From the public FreeSurfer 6.0 results of [Gorgolewski et al. 2017](https://doi.org/10.12688/f1000research.11964.2), for all 217 people. "
                          "Scanner and age alone reach an AUC of about 0.55 for sex, and scanner and sex alone say nothing about age. "
                          "Scanner, age and sex say nothing about BMI, cognition or symptoms, and give 0.5 for the diagnosis.",
                 terms="Labels come from the dataset's own tables under CC0"),
    "MIND": dict(full="Michigan Neural Distinctiveness Study", url="https://doi.org/10.18112/openneuro.ds007857.v1.0.4", host="OpenNeuro",
                 cite="Gagnon, H. et al. Michigan Neural Distinctiveness (MiND) study protocol: investigating the scope, causes, and consequences of age-related neural dedifferentiation. *BMC Neurol.* 19, 61 (2019).",
                 doi="https://doi.org/10.1186/s12883-019-1294-6",
                 note="Adults of 65 and older, all scanned after the scanner upgrade. The label for mild cognitive impairment (MCI) exists for matched pairs only: a person with MCI "
                      "and a cognitively normal one of the same sex and at most two years apart. With 50 pairs it is shown but not ranked.",
                 terms="Labels come from the dataset's own tables under CC0"),
}
RBC_TERMS = "Labels come from [Reproducible Brain Charts](https://reprobrainchart.github.io/) under CC BY-NC-SA 4.0"
RBC_CITE = ("Shafiei, G. et al. Reproducible Brain Charts: An open data resource for mapping brain development "
            "and its associations with mental health. *Neuron* 113(22), 3758–3779 (2025). "
            "[doi](https://doi.org/10.1016/j.neuron.2025.08.026)")
TASK_NAME = {t: n for t, n, _ in L.OV_TASKS}
IS_CLS = {t: c for t, _, c in L.OV_TASKS}
PREP_CHIP = {"turboprep": ("rigid", ""), "turboprep-affine": ("affine", "affine"), "cat12": ("CAT12", "cat12"),
             "freesurfer": ("FreeSurfer", "freesurfer"), "raw": ("own pipeline", "raw"), L.WHOLE: ("whole head", "raw")}


def chip(prep):
    label, cls = PREP_CHIP.get(prep, (prep, ""))
    return f'<span class="bfb-chip {cls}">{label}</span>'


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def write(rel, text):
    p = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(text)


# ---------------------------------------------------------------- data
def load_models():
    """name -> {"folders": {prep: folder}, "meta": yaml of the native folder}"""
    out = {}
    for y in sorted(glob.glob(os.path.join(REPO, "models", "*", "model.yaml"))):
        folder = os.path.basename(os.path.dirname(y))
        meta = yaml.safe_load(open(y)) or {}
        name = meta.get("name") or folder
        if not os.path.isfile(os.path.join(os.path.dirname(y), "results.json")):
            continue
        e = out.setdefault(name, {"folders": {}, "metas": {}})
        prep = L.prep_of(meta)
        e["folders"][prep] = folder
        e["metas"][prep] = meta
    return out


def native_prep(m, preps):
    return L._NATIVE.get(m, (None, None))[0] if m in L._NATIVE else sorted(preps)[0]


def build_tables(rows):
    """(probe, ds, task) -> {model: (mean, std)} on each model's own preprocessing for the skull stripped and for the
    whole head leaderboard, plus the same for every prep."""
    itable = {}
    for r in rows:
        itable.setdefault((r.get("probe", "rf"), r["model"], r.get("preprocessing", "turboprep"), r["dataset"]), {})[r["task"]] = r
    L._set_native(itable)
    native, whole, allprep = {}, {}, {}
    for (probe, m, prep, ds), tasks in itable.items():
        for t, r in tasks.items():
            if t not in IS_CLS:
                continue
            key = "test_acc" if IS_CLS[t] else "test_mae"
            if r.get(key + "_mean") is None:
                continue
            v = (r[key + "_mean"], r.get(key + "_std") or 0.0)
            allprep.setdefault((probe, ds, t, prep), {})[m] = v
            for view, table in (("native", native), ("whole", whole)):
                if L._in_view(m, prep, view):
                    table.setdefault((probe, ds, t), {})[m] = v
    return native, whole, allprep


def gain(ds, t, v):
    key = "test_acc" if IS_CLS[t] else "test_mae"
    ch = L._ov_chance(ds, t, key)
    if ch is None:
        return None
    return v - ch if IS_CLS[t] else (ch - v) / ch


def ranked(native, probe, ds, t):
    """Models sorted best first, and whether the row has signal (best gain >= 0.1)."""
    d = native.get((probe, ds, t), {})
    order = sorted(d, key=lambda m: -d[m][0] if IS_CLS[t] else d[m][0])
    gains = [gain(ds, t, d[m][0]) for m in order]
    best = max([g for g in gains if g is not None], default=0)
    return order, d, best >= 0.1 and not L.too_small(ds, t, IS_CLS[t])


def fmt(t, v):
    mu, sd = v
    return f"{mu:.3f} ± {sd:.3f}" if IS_CLS[t] else f"{mu:.2f} ± {sd:.2f}"


def metric_name(t):
    return "bal acc ↑" if IS_CLS[t] else "MAE ↓"


def labels_info(ds):
    rows = list(csv.DictReader(open(os.path.join(REPO, "labels", f"{ds}.csv"))))
    ages = np.array([float(r["age"]) for r in rows if r.get("age")])
    fem = sum(1 for r in rows if r.get("sex") == "1")
    cov = {c: sum(1 for r in rows if (r.get(c) or "").strip()) for c in rows[0] if c != "subject_id"}
    left = sum(1 for r in rows if r.get("handedness") == "1")
    return dict(n=len(rows), ages=ages, female=fem, cov=cov, left=left)


def age_plot(ds, ages, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 2.2), dpi=160)
    ax.hist(ages, bins=30, color="#5fa58c", edgecolor="#1f4e3d", linewidth=0.6)
    ax.set_xlabel("Age, years", color="#1f3b4d")
    ax.set_ylabel("Subjects", color="#1f3b4d")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#1f3b4d")
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    fig.tight_layout()
    fig.savefig(path, transparent=True)
    plt.close(fig)


# ---------------------------------------------------------------- paper tables
TABLE_TASKS = [("sex", "Sex"), ("age", "Age"), ("bmi", "BMI")]


def overall_order(native, probe):
    """models in leaderboard order: mean relative gain over rows where some model is clearly above chance"""
    sc = {}
    for ds in L.DATASETS:
        for t, _, is_cls in L.OV_TASKS:
            d = native.get((probe, ds, t), {})
            g = {m: gain(ds, t, v[0]) for m, v in d.items()}
            g = {m: x for m, x in g.items() if x is not None}
            if not g or max(g.values()) < 0.1 or L.too_small(ds, t, is_cls):
                continue
            best = max(g.values())
            for m, x in g.items():
                sc.setdefault(m, []).append(max(x / best, 0))
    return sorted(sc, key=lambda m: -sum(sc[m]) / len(sc[m]))


def _tex(s):
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")):
        s = s.replace(a, b)
    return s


def latex_table(native, probe, highlight=None, board="skull stripped"):
    """booktabs table: every model on sex, age and BMI in all five cohorts; the highlighted model goes last, as in a paper"""
    plabel = {"linear": "linear probe", "rf": "random forest probe"}[probe]
    order = overall_order(native, probe)
    fs = [m for m in order if m.startswith("FS ")]
    fm = [m for m in order if m not in fs and m != highlight]
    blocks = [fm, [m for m in fs if m != highlight]] + ([[highlight]] if highlight else [])
    cols = [(ds, t) for ds in L.DATASETS for t, _ in TABLE_TASKS]
    flat = {c for c in cols if not ranked(native, probe, *c)[2]}
    best = {}
    for ds, t in cols:
        d = native.get((probe, ds, t), {})
        vals = sorted({round(v[0], 3 if IS_CLS[t] else 2) for v in d.values()}, reverse=IS_CLS[t])
        best[(ds, t)] = vals[:2]

    def cell(m, ds, t):
        v = native.get((probe, ds, t), {}).get(m)
        if v is None:
            return "--"
        r = round(v[0], 3 if IS_CLS[t] else 2)
        txt = f"{r:.3f}" if IS_CLS[t] else f"{r:.2f}"
        b = best[(ds, t)]
        if r == b[0]:
            return f"\\textbf{{{txt}}}"
        if len(b) > 1 and r == b[1]:
            return f"\\underline{{{txt}}}"
        return txt

    today = datetime.date.today()
    n = len(L.DATASETS)
    out = [f"% BrainFMBench comparison, {plabel}, generated {today.isoformat()} from {SITE}",
           "% Needs \\usepackage{booktabs} and \\usepackage{graphicx}",
           "\\begin{table*}[t]", "\\centering",
           f"\\caption{{Comparison on BrainFMBench~\\cite{{encin2026comparative}}, {plabel} on frozen features. "
           f"Held out test mean over 5 seeds, {board} input, each model on its own preprocessing. "
           "Sex: balanced accuracy ($\\uparrow$); age: mean absolute error in years ($\\downarrow$); "
           "BMI: mean absolute error ($\\downarrow$). Best in bold, second underlined. "
           f"Results as of {today.strftime('%B %-d, %Y')}."
           + (" $^\\dagger$Every model is near chance." if flat else "") + "}",
           "\\label{tab:brainfmbench}",
           "\\resizebox{\\textwidth}{!}{%",
           "\\begin{tabular}{l" + " ccc" * n + "}", "\\toprule",
           " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{ds}}}" for ds in L.DATASETS) + " \\\\",
           " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(n)),
           "Model & " + " & ".join(lab + ("$^\\dagger$" if (ds, t) in flat else "")
                                   for ds in L.DATASETS for t, lab in TABLE_TASKS) + " \\\\"]
    for blk in blocks:
        if not blk:
            continue
        out.append("\\midrule")
        for m in blk:
            out.append(_tex(m) + " & " + " & ".join(cell(m, ds, t) for ds, t in cols) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]
    return "\n".join(out)


def bibtex():
    """the citation block from the README, so the docs never drift from it"""
    txt = open(os.path.join(REPO, "README.md")).read()
    m = re.search(r"```bibtex\n(.*?)```", txt, re.S)
    return m.group(1).strip() if m else ""


def paper_section(name, slug, native, board="skull stripped"):
    """name None gives the table of every model in leaderboard order, for the leaderboard page"""
    intro = (f"A ready to paste LaTeX table comparing {name} with every model on the {board} leaderboard, with {name} in the last row. " if name else
             "A ready to paste LaTeX table of every model on the skull stripped leaderboard, in leaderboard order. "
             "Each model page has a version with that model in the last row. ")
    lines = ["## Use in your paper", "",
             intro + "It needs `booktabs` and `graphicx`. Numbers are a snapshot of today's leaderboard; please cite BrainFMBench when you use them.", ""]
    for probe, plabel in (("linear", "Linear probe"), ("rf", "Random forest")):
        tex = latex_table(native, probe, highlight=name, board=board)
        write(f"assets/tables/{slug}_{probe}.tex", tex)
        lines += [f'=== "{plabel}"', "", "    ```latex"] + ["    " + ln for ln in tex.rstrip().splitlines()] + ["    ```", "",
                  f"    [:material-download: Download {slug}_{probe}.tex](../assets/tables/{slug}_{probe}.tex){{ .md-button download }}", ""]
    lines += ["```bibtex", bibtex(), "```", ""]
    return lines


def badge_section(slug):
    """README badge linking to the model's page; carries no score or rank"""
    md = (f"[![Evaluated on BrainFMBench](https://img.shields.io/badge/evaluated_on-BrainFMBench-2e8b57)]"
          f"({SITE}docs/models/{slug}/)")
    return ["## Badge", "", "For the model's README or model card. It links to this page.", "", md, "",
            "```markdown", md, "```", ""]


# ---------------------------------------------------------------- pages
def page_model(name, e, native, whole, allprep):
    preps = list(e["folders"])
    nat = native_prep(name, preps)
    # an entry that exists only on the whole head is ranked on that leaderboard
    board = "whole head" if nat == L.WHOLE else "skull stripped"
    native = whole if nat == L.WHOLE else native
    meta = e["metas"][nat]
    folder = e["folders"][nat]
    links = " ".join(f"[{lab}]({url}){{ .md-button }}" for lab, url in L._links(meta))
    desc = f"{name} on BrainFMBench: frozen embedding scores and ranks for sex, age, BMI and mental health on five open brain MRI cohorts."
    lines = ["---", f"description: {json.dumps(desc)}", "---", "", f"# {name}", "", " ".join(chip(p) for p in [nat] + [p for p in preps if p != nat]), ""]
    if meta.get("description"):
        lines += [f"**{meta['description']}**", ""]
    if links:
        lines += [links, ""]
    facts = [("Authors", ", ".join(meta.get("authors") or []) if isinstance(meta.get("authors"), list) else meta.get("authors")),
             ("Submitted by", meta.get("submitted_by")),
             ("Architecture", meta.get("architecture")),
             ("Embedding size", meta.get("embedding_dim")),
             ("Input", meta.get("preprocessing_label") or PREP_CHIP.get(nat, (nat,))[0]),
             ("Note", meta.get("note")),
             ("Benchmark data in pretraining", (", ".join(meta["pretraining_overlap"]) + ". Scores on these datasets may be optimistic")
              if meta.get("pretraining_overlap") else None),
             ("Source", f"[`models/{folder}`]({GH}/tree/main/models/{folder})")]
    lines += ["| | |", "|---|---|"] + [f"| **{k}** | {v} |" for k, v in facts if v not in (None, "", [])] + [""]

    lines += ["## Results", "",
              f"Held out test, mean ± std over 5 seeds, on this model's own preprocessing. Rank is on the "
              f"[{board} leaderboard]({SITE}{'#whole-head' if nat == L.WHOLE else ''}), see [Two leaderboards](../protocol.md#two-leaderboards). "
              f"Rows marked *near chance* do not count toward the [ranking](../protocol.md#ranking). Compare every model on the [interactive leaderboard]({SITE}).", ""]
    for probe, plabel in (("linear", "Linear probe"), ("rf", "Random forest")):
        lines += [f'=== "{plabel}"', "", "    | Dataset | Task | Score | Rank |", "    |---|---|---|---|"]
        for ds in L.DATASETS:
            for t, tname, _ in L.OV_TASKS:
                order, d, sig = ranked(native, probe, ds, t)
                if name not in d:
                    continue
                r = order.index(name) + 1
                score = f"{fmt(t, d[name])} <span class='bfb-muted'>{metric_name(t)}</span>"
                rank = f"**{r}** of {len(order)}" if sig else f"<span class='bfb-muted'>{r} of {len(order)}, near chance</span>"
                lines.append(f"    | {ds} | {tname} | {score} | {rank} |")
        lines.append("")

    for o in [p for p in preps if p != nat and p in L.TURBO + (L.WHOLE,)]:
        here, there = PREP_CHIP[nat][0], PREP_CHIP[o][0]
        if o == L.WHOLE:
            here = "skull stripped"
            lines += ["## Skull stripped against whole head", "", "The same model on both inputs, linear probe.", ""]
        else:
            lines += ["## Registration sensitivity", "", f"The same model on {there} instead of {here} registration, linear probe.", ""]
        lines += [f"| Dataset | Task | {here} | {there} |", "|---|---|---|---|"]
        for ds in L.DATASETS:
            for t, tname, _ in L.OV_TASKS[:3]:
                a = allprep.get(("linear", ds, t, nat), {}).get(name)
                b = allprep.get(("linear", ds, t, o), {}).get(name)
                if a and b:
                    lines.append(f"| {ds} | {tname} | {fmt(t, a)} | {fmt(t, b)} |")
        lines.append("")
    if not name.startswith("FS "):
        lines += badge_section(folder)
    lines += paper_section(name, folder, native, board)
    return "\n".join(lines)




def map_section(models, root="../", models_dir=""):
    """World map of the institutions behind each model, from docs/institutions.yaml.
    root: path from the page to the docs root; models_dir: path from the page to the model pages"""
    fams = [{"label": " / ".join(f["models"]), "color": f["color"],
             "models": [{"name": n, "url": f"{models_dir}{models[n]['slug']}/"} for n in f["models"]],
             "source": f.get("source", ""), "note": f.get("note", ""), "places": f["institutions"]}
            for f in L.map_families(models)]
    if not fams:
        return []
    n_inst = len({p["name"] for f in fams for p in f["places"]})
    n_country = len({p["city"].split(",")[-1].strip() for f in fams for p in f["places"]})
    return ["## Where the models come from", "",
            f"{n_inst} institutions in {n_country} countries, taken from the affiliations of each model's authors. "
            "Click a pin to open the paper and the model pages; click a model below to show only its pins.", "",
            f'<link rel="stylesheet" href="{root}assets/map/leaflet.css">',
            '<div id="bfb-map" class="bfb-map"></div>',
            '<div id="bfb-map-legend" class="bfb-map-legend"></div>',
            f'<script src="{root}assets/map/leaflet.js"></script>',
            "<script>",
            "(function () {",
            f"  var FAMS = {json.dumps(fams)};",
            "  var map = L.map('bfb-map', {worldCopyJump: false, minZoom: 1, maxZoom: 8, scrollWheelZoom: false, zoomSnap: 0.25,",
            "    maxBounds: [[-70, -230], [85, 230]]});",
            "  map.attributionControl.setPrefix('<a href=\"https://leafletjs.com\" target=\"_blank\" rel=\"noopener\">Leaflet</a>');",
            "  map.attributionControl.addAttribution('Countries: Natural Earth');",
            "  var land = function () { var d = document.body.getAttribute('data-md-color-scheme') === 'slate';",
            "    return {color: d ? '#2c4a3d' : '#ffffff', weight: 0.6, fillColor: d ? '#1c2e26' : '#dde8e2', fillOpacity: 1}; };",
            "  var countries = L.geoJSON(null, {style: land, interactive: false}).addTo(map);",
            "  fetch('" + root + "assets/map/countries.geo.json').then(function (r) { return r.json(); }).then(function (g) {",
            "    countries.addData(g); countries.bringToBack(); });",
            "  new MutationObserver(function () { countries.setStyle(land); })",
            "    .observe(document.body, {attributes: true, attributeFilter: ['data-md-color-scheme']});",
            "  var esc = function (s) { return String(s).replace(/[&<>\"]/g, function (c) { return {'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;'}[c]; }); };",
            "  var layers = [], all = [];",
            "  // institutions of one city lie on top of each other, so a pin shows every one that is under it",
            "  var under = function (pin) { var at = map.latLngToContainerPoint(pin.getLatLng()), by = {}, list = [];",
            "    all.forEach(function (m) {",
            "      if (!map.hasLayer(m) || at.distanceTo(map.latLngToContainerPoint(m.getLatLng())) > 7) { return; }",
            "      var k = m.place.name + m.place.city;",
            "      if (!by[k]) { by[k] = {place: m.place, fams: []}; list.push(by[k]); } by[k].fams.push(m.fam); });",
            "    return list; };",
            "  var kind = function (f) { return /huggingface/.test(f.source) ? 'model card' : /github/.test(f.source) ? 'code' : 'paper'; };",
            "  var popup = function (pin) { return under(pin).map(function (u) {",
            "    return '<div class=\"bfb-map-place\"><b>' + esc(u.place.name) + '</b><br><span class=\"bfb-map-meta\">' + esc(u.place.city)",
            "      + (u.fams.length < 2 ? ' &middot; ' : u.fams.every(function (f) { return kind(f) === 'paper'; }) ? ' &middot; papers: ' : ' &middot; sources: ') + u.fams.filter(function (f) { return f.source; }).map(function (f) {",
            "        return '<a href=\"' + f.source + '\" target=\"_blank\" rel=\"noopener\">' + (u.fams.length > 1 ? esc(f.models[0].name) : kind(f)) + '</a>'; }).join(', ')",
            "      + '</span><div class=\"bfb-map-models\">'",
            "      + u.fams.map(function (f) { return f.models.map(function (m) {",
            "        return '<a class=\"bfb-map-model\" href=\"' + m.url + '\">' + esc(m.name) + ' &rarr;</a>'; }).join('') + (f.note ? '<small>' + esc(f.note) + '</small>' : ''); }).join('')",
            "      + '</div></div>'; }).join(''); };",
            "  var tip = function (pin) { var n = under(pin).map(function (u) { return esc(u.place.name); });",
            "    return n.slice(0, 3).join('<br>') + (n.length > 3 ? '<br>and ' + (n.length - 3) + ' more' : ''); };",
            "  var phone = map.getSize().y < 400, box = {maxHeight: phone ? 144 : 310, maxWidth: phone ? 230 : 370,",
            "    autoPanPaddingTopLeft: [phone ? 5 : 52, 5]};  // keeps the box off the zoom buttons",
            "  if (phone) { map.zoomControl.setPosition('bottomleft'); }",
            "  FAMS.forEach(function (f, i) {",
            "    var g = L.featureGroup();",
            "    f.places.forEach(function (p) {",
            "      var mk = L.circleMarker([p.lat, p.lon], {radius: 7, color: '#ffffff', weight: 1.5,",
            "        fillColor: f.color, fillOpacity: 0.85}).bindPopup(popup, box).bindTooltip(tip);",
            "      mk.on('click', mk.closeTooltip);",
            "      mk.place = p; mk.fam = f; g.addLayer(mk); all.push(mk);",
            "    });",
            "    g.addTo(map); layers.push(g);",
            "  });",
            "  var fitAll = function () { map.invalidateSize(); map.fitBounds(L.featureGroup(all).getBounds(), {padding: [20, 20]}); };",
            "  fitAll(); window.addEventListener('load', fitAll);",
            "  if (window.ResizeObserver) { var w0 = 0; new ResizeObserver(function (e) { var w = e[0].contentRect.width;",
            "    if (Math.abs(w - w0) > 4) { w0 = w; fitAll(); } }).observe(document.getElementById('bfb-map')); }",
            "  var legend = document.getElementById('bfb-map-legend'), active = null;",
            "  FAMS.forEach(function (f, i) {",
            "    var b = document.createElement('button');",
            "    b.className = 'bfb-map-key'; b.innerHTML = '<i style=\"background:' + f.color + '\"></i>' + esc(f.label);",
            "    b.onclick = function () {",
            "      active = (active === i) ? null : i;",
            "      layers.forEach(function (g, j) { if (active === null || active === j) { g.addTo(map); } else { map.removeLayer(g); } });",
            "      Array.prototype.forEach.call(legend.children, function (c, j) { c.classList.toggle('off', active !== null && active !== j); });",
            "      var shown = active === null ? L.featureGroup(all) : layers[i];",
            "      map.fitBounds(shown.getBounds(), {padding: [30, 30], maxZoom: 6});",
            "    };",
            "    legend.appendChild(b);",
            "  });",
            "})();",
            "</script>", ""]


def page_models_index(models, native):
    lines = ["# Models", "",
             "Every model on the leaderboard, run as a frozen encoder on the same subjects. "
             "Cards list each model's own preprocessing and its best linear probe rank on the skull stripped leaderboard, on a task with real signal.", ""]
    lines += map_section(models)
    lines += ["## All models", "", '<div class="grid cards" markdown>', ""]
    for name in sorted(models, key=lambda n: (n.startswith("FS "), n.lower())):
        e = models[name]
        nat = native_prep(name, list(e["folders"]))
        meta = e["metas"][nat]
        best = None
        for ds in L.DATASETS:
            for t, tname, _ in L.OV_TASKS:
                order, d, sig = ranked(native, "linear", ds, t)
                if sig and name in d:
                    r = order.index(name) + 1
                    if best is None or r < best[0]:
                        best = (r, ds, tname)
        slug = e["slug"]
        desc = (meta.get("description") or "").split(";")[0]
        lines += [f"-   **[{name}]({slug}.md)** {chip(nat)}", "", "    ---", "",
                  f"    {desc}", ""]
        if best:
            lines += [f"    :material-trophy-outline: best rank **{best[0]}** on {best[1]} {best[2].lower()}", ""]
    lines += ["</div>", ""]
    return "\n".join(lines)


def baseline_table(ds, m, rows):
    """FreeSurfer scores of a dataset that has no model scores yet."""
    cell = {(r["model"], r["task"], r["probe"]): r for r in rows if r["dataset"] == ds}
    atlases = [(fs, name) for fs, name in (("FS aparc", "68 regions"), ("FS Schaefer", "400 regions")) if any(k[0] == fs for k in cell)]
    if not atlases:
        return []
    heads = [f"{name}, {probe}" for _, name in atlases for probe in ("linear", "random forest")]
    out = ["", "## FreeSurfer baseline", "", m.get("baseline", ""), "",
           "| Task | Metric | Chance | " + " | ".join(heads) + " |", "|---|---|---|" + "---|" * len(heads)]
    for t, tname, metrics in L.TASK_TABLES:
        for key, *_ in metrics:
            found = [cell.get((fs, t, p)) for fs, _ in atlases for p in ("linear", "rf")]
            if any(found):
                vals = [L.fmt(r[key + "_mean"], r[key + "_std"], L.METRIC[t, key]["places"]) if r else "–" for r in found]
                chance = f"{L._ov_chance(ds, t, key):.{L.METRIC[t, key]['places']}f}"
                out.append(f"| {tname} | {L._mlabel(t, key)} | {chance} | " + " | ".join(vals) + " |")
    return out + ["", "Held out test, mean ± std over 5 seeds. Chance is 0.5 for balanced accuracy and AUC, 0 for R², and for MAE the error of always predicting the mean. Cortical thickness and surface area of the 68 Desikan Killiany regions (FS aparc)"
                  + (" or the 400 Schaefer regions (FS Schaefer)." if len(atlases) == 2 else ".")]


def page_dataset(ds, info, native, img_rel, rows=()):
    m = DATASETS[ds]
    ages = info["ages"]
    desc = f"{ds}, the {m['full']}, on BrainFMBench: subjects, ages, labels and " + \
        ("a FreeSurfer baseline." if ds in L.NEXT_DATASETS else "the top brain MRI foundation models per task.")
    lines = ["---", f"description: {json.dumps(desc)}", "---", "", f"# {ds}: {m['full']}", "",
             f"[Dataset page on {m.get('host', 'Reproducible Brain Charts')} :material-open-in-new:]({m['url']}){{ .md-button }}", ""]
    if ds in L.NEXT_DATASETS:
        lines += ['!!! note "Not on the leaderboard yet"', f"    The labels are ready. The foundation models are scored here after {L.NEXT_WHEN}.", ""]
    if m["note"]:
        lines += [m["note"], ""]
    lines += [
             '<div class="bfb-stats">',
             f'<div class="bfb-stat"><b>{info["n"]:,}</b><span>subjects</span></div>',
             f'<div class="bfb-stat"><b>{ages.min():.0f}–{ages.max():.0f}</b><span>age range, years</span></div>',
             f'<div class="bfb-stat"><b>{ages.mean():.1f}</b><span>mean age</span></div>',
             f'<div class="bfb-stat"><b>{100 * info["female"] / info["n"]:.0f}%</b><span>female</span></div>',
             "</div>", "",
             f"![Age distribution of {ds}]({img_rel}){{ .bfb-fig }}", "",
             "## Labels", "", "| Task | Subjects with a label |", "|---|---|"]
    for t, tname, _ in L.OV_TASKS:
        if t in info["cov"]:
            extra = f", {info['left']} left handed" if t == "handedness" else ""
            lines.append(f"| {tname} | {info['cov'][t]:,}{extra} |")
    cite = ["", "## Cite", "", f"- {m['cite']} [doi]({m['doi']})"] + [f"- {RBC_CITE}"] * ("host" not in m) + ["",
            f"{m.get('terms', RBC_TERMS)}, see [`labels/README.md`]({GH}/blob/main/labels/README.md).", ""]
    if ds in L.NEXT_DATASETS:
        return "\n".join(lines + baseline_table(ds, m, rows) + cite)
    lines += ["", "Inputs: rigid and affine turboprep, CAT12 and raw T1w, plus FreeSurfer features"
              + (". " + m.get("baseline", "") if "host" in m else " from the Reproducible Brain Charts outputs."), "",
              "## Top models", "", "Linear probe, held out test, skull stripped input, each model on its own preprocessing. Only tasks where some model is clearly above chance.", "",
              "| Task | 1st | 2nd | 3rd |", "|---|---|---|---|"]
    any_sig = False
    for t, tname, _ in L.OV_TASKS:
        order, d, sig = ranked(native, "linear", ds, t)
        if not sig:
            continue
        any_sig = True
        cells = [f"{mm}<br><span class='bfb-muted'>{fmt(t, d[mm])}</span>" for mm in order[:3]]
        lines.append(f"| {tname} <span class='bfb-muted'>{metric_name(t)}</span> | " + " | ".join(cells) + " |")
    if not any_sig:
        lines = lines[:-2] + ["Every model is near chance on every task here for now."]
    return "\n".join(lines + cite)


def page_datasets_index(infos):
    lines = ["# Datasets", "",
             "Five cohorts from [Reproducible Brain Charts](https://reprobrainchart.github.io/), shared openly without a data use agreement. "
             "Every subject passes RBC T1w quality control, and every model sees the same subjects.", "",
             '<div class="grid cards" markdown>', ""]
    card = lambda ds: [f"-   **[{ds}]({ds.lower()}.md)** · {DATASETS[ds]['full']}", "", "    ---", "",
                       f"    {infos[ds]['n']:,} subjects · ages {infos[ds]['ages'].min():.0f}–{infos[ds]['ages'].max():.0f} · "
                       f"[{DATASETS[ds].get('host', 'RBC')} page]({DATASETS[ds]['url']})", ""]
    for ds in DATASETS:
        if ds not in L.NEXT_DATASETS:
            lines += card(ds)
    lines += ["</div>", "", "## Next", "", f"Open datasets whose labels are ready. The foundation models are scored on them after {L.NEXT_WHEN}.", "",
              '<div class="grid cards" markdown>', ""]
    for ds in L.NEXT_DATASETS:
        lines += card(ds)
    lines += ["</div>", "", "See also [Tasks](../tasks.md), [Preprocessing](../preprocessing.md) and [VoxelQC](../voxelqc.md), a browser tool for inspecting the scans.", ""]
    return "\n".join(lines)


def page_voxelqc():
    """tools/voxelqc/README.md with its screenshots first"""
    src = os.path.join(REPO, "tools", "voxelqc")
    shutil.copytree(os.path.join(src, "screenshots"), os.path.join(OUT, "assets", "voxelqc"))
    intro, *sections = re.split(r"(?m)^(?=## )", open(os.path.join(src, "README.md")).read())
    sections.sort(key=lambda s: not s.startswith("## Example review"))
    credit = f"Contributed by [Samson Ajadalu](https://github.com/SamsonAjadalu). The files are in [`tools/voxelqc`]({GH}/tree/main/tools/voxelqc).\n\n"
    txt = intro + credit + "".join(s.rstrip() + "\n\n" for s in sections)
    txt = re.sub(r"\]\(screenshots/([^)]+)\)", r"](assets/voxelqc/\1){ .bfb-fig }", txt)
    txt = re.sub(r"\]\((workspace[^)/]*)\)", rf"]({GH}/blob/main/tools/voxelqc/\1)", txt)
    return txt.replace("](../../docs/", "](")


def page_results(native):
    lines = ["# Tables and figures for your paper", "",
             f"[Open the interactive leaderboard :material-open-in-new:]({SITE}){{ .md-button .md-button--primary }} "
             "[Full tables :material-table:](https://github.com/epics-lab/BrainFMBench/blob/main/LEADERBOARD.md){ .md-button }", "",
             "## Overview", "",
             "Linear probe, held out test, skull stripped input, every model on its own preprocessing. Color is the improvement over chance relative to the best model in the row; "
             "pale rows are near chance. Columns are ordered automatically, see [Ranking](../protocol.md#ranking).", "",
             "![Overview heatmap](../assets/fig/leaderboard_overview.png){ .bfb-fig }", "",
             "## Top three per task", "", "Linear probe, skull stripped input, tasks where some model is clearly above chance.", "",
             "| Dataset | Task | 1st | 2nd | 3rd |", "|---|---|---|---|---|"]
    for ds in L.DATASETS:
        for t, tname, _ in L.OV_TASKS:
            order, d, sig = ranked(native, "linear", ds, t)
            if sig:
                lines.append(f"| {ds} | {tname} | " + " | ".join(order[:3] + [""] * (3 - len(order[:3]))) + " |")
    lines += ["", "## Distributions", "",
              "Boxes are 5 fold cross validation over 5 seeds, points are the held out results.", "",
              "![Boxplots](../assets/fig/leaderboard_boxplots.png){ .bfb-fig }", ""]
    lines += paper_section(None, "all", native)
    return "\n".join(lines).replace("](../", "](")   # this page sits at the docs root


def page_index(models, infos, native):
    n_models = len(models)
    n_fm = sum(1 for m in models if not m.startswith("FS "))
    n_sub = sum(infos[ds]["n"] for ds in L.DATASETS)
    has = lambda t, sets: any(t in infos[ds]["cov"] for ds in sets)
    n_next = sum(has(t, L.NEXT_DATASETS) and not has(t, L.DATASETS) for t, _, _ in L.OV_TASKS)
    today = datetime.date.today().strftime("%B %-d, %Y")
    lines = [
        "---", "hide:", "  - navigation", "  - toc", "---", "",
        '<div class="bfb-hero" markdown>',
        ":material-brain:{ .bfb-logo }", "",
        "# BrainFMBench",
        "A living benchmark for structural brain MRI foundation models. Every model runs frozen on the same subjects, "
        "and the same simple probes read sex, age, BMI and mental health from its features.",
        "",
        '<div class="bfb-actions" markdown>',
        f"[Leaderboard :material-arrow-right:]({SITE}){{ .md-button .md-button--primary }}",
        "[Submit a model](submit/index.md){ .md-button }",
        "[Paper](https://papers.miccai.org/miccai-2026-sat/paper/MedAGI_025.pdf){ .md-button }",
        "[:fontawesome-brands-discord: Discord](https://discord.gg/zgMEYc7bKa){ .md-button }",
        "</div>", "</div>", "",
        '<div class="bfb-stats">',
        f'<div class="bfb-stat"><b>{n_fm}</b><span>foundation models</span></div>',
        f'<div class="bfb-stat"><b>{n_models - n_fm}</b><span>FreeSurfer baselines</span></div>',
        f'<div class="bfb-stat"><b>{len(L.DATASETS)}</b><span>datasets, {len(L.NEXT_DATASETS)} more next</span></div>',
        f'<div class="bfb-stat"><b>{n_sub:,}</b><span>subjects</span></div>',
        f'<div class="bfb-stat"><b>{len(L.box_rows())}</b><span>tasks{f", {n_next} more next" if n_next else ""}</span></div>',
        '<div class="bfb-stat"><b>2</b><span>probes</span></div>',
        "</div>", "",
        '<div class="grid cards" markdown>', "",
        f"-   :material-chart-box-outline:{{ .lg }} **[Leaderboard]({SITE})**", "", "    ---", "",
        "    Every model on every dataset and task. Sort by any column and switch probe or metric.", "",
        "-   :material-cube-outline:{ .lg } **[Models](models/index.md)**", "", "    ---", "",
        "    One page per model: links, input, embedding size, and every score with its rank.", "",
        "-   :material-account-group-outline:{ .lg } **[Datasets](datasets/index.md)**", "", "    ---", "",
        "    Five Reproducible Brain Charts cohorts across three countries, with ages, labels and citations, and the datasets that come next.", "",
        "-   :material-source-pull:{ .lg } **[Submit a model](submit/index.md)**", "", "    ---", "",
        "    Three files and a pull request. Extraction runs on our cluster, scoring runs in public.", "",
        "-   :material-scale-balance:{ .lg } **[Protocol](protocol.md)**", "", "    ---", "",
        "    Splits, seeds, probes, metrics, and how the ranking ignores rows at chance.", "",
        "-   :material-tag-outline:{ .lg } **[Releases](releases.md)**", "", "    ---", "",
        "    Quarterly releases with every change listed. Next release planned for March 2027.", "",
        "</div>", "",
    ] + map_section(models, root="", models_dir="models/") + [
        "## The leaderboard today", "",
        f"[![The leaderboard, one row per model](assets/fig/leaderboard.png){{ .bfb-fig }}]({SITE})", "",
    ]
    lines += [f"<p class='bfb-muted'>Numbers on this site are rebuilt from the repository on every update. Last build {today}.</p>", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main
def main():
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(SRC, OUT)
    os.makedirs(os.path.join(OUT, "assets", "fig"), exist_ok=True)
    for f in ("leaderboard.png", "leaderboard_overview.png", "leaderboard_boxplots.png"):
        if os.path.isfile(os.path.join(REPO, "figures", f)):
            shutil.copy(os.path.join(REPO, "figures", f), os.path.join(OUT, "assets", "fig", f))

    rows = L.load_rows()
    native, whole, allprep = build_tables(rows)
    models = load_models()
    for name, e in models.items():
        e["slug"] = e["folders"][native_prep(name, list(e["folders"]))]
    infos = {ds: labels_info(ds) for ds in DATASETS}

    write("index.md", page_index(models, infos, native))
    write("results.md", page_results(native))
    write("voxelqc.md", page_voxelqc())
    write("models/index.md", page_models_index(models, native))
    for name, e in models.items():
        write(f"models/{e['slug']}.md", page_model(name, e, native, whole, allprep))
    write("datasets/index.md", page_datasets_index(infos))
    for ds, info in infos.items():
        age_plot(ds, info["ages"], os.path.join(OUT, "assets", "fig", f"age_{ds}.png"))
        write(f"datasets/{ds.lower()}.md", page_dataset(ds, info, native, f"../assets/fig/age_{ds}.png", rows))

    ref = open(os.path.join(REPO, ".github", "CONTRIBUTING.md")).read()
    ref = ref.replace("# Contributing a model to BrainFMBench", "# Reference", 1)
    ref = ref.replace("[CHANGELOG.md](../CHANGELOG.md)", "[Releases](../releases.md)")
    ref = ref.replace("See `example-submission/`", f"See [`example-submission/`]({GH}/tree/main/example-submission)")
    write("submit/reference.md", ref)
    cl = open(os.path.join(REPO, "CHANGELOG.md")).read().replace("# Changelog", "# Releases", 1)
    cl = cl.replace("(.github/CONTRIBUTING.md#versioning)", "(protocol.md#versioning)")
    write("releases.md", cl)

    cfg = open(os.path.join(REPO, "mkdocs.yml")).read()
    cfg = cfg.replace("\nextra:\n", "\nextra:\n  jsonld: " + json.dumps(L.jsonld(datetime.date.today().isoformat())) + "\n", 1)
    mnav = "".join(f"      - {n}: models/{models[n]['slug']}.md\n"
                   for n in sorted(models, key=lambda n: (n.startswith("FS "), n.lower())))
    dnav = "".join(f"      - {ds}: datasets/{ds.lower()}.md\n" for ds in DATASETS)
    cfg = cfg.replace("      - models/index.md\n", "      - models/index.md\n" + mnav, 1)
    cfg = cfg.replace("      - datasets/index.md\n", "      - datasets/index.md\n" + dnav, 1)
    open(os.path.join(REPO, "mkdocs.gen.yml"), "w").write(cfg)
    print(f"docs source built: {len(models)} models, {len(infos)} datasets -> {OUT}")


if __name__ == "__main__":
    main()
