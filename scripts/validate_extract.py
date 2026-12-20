#!/usr/bin/env python3
"""
PR validation gate for BrainFMBench submissions.

Runs on pull requests (cheap, on the GitHub runner, before any cluster job).
For each models/<slug>/ that looks like a CODE submission (has extract.py), it:

  1. model.yaml parses + has required fields
  2. weights.txt exists, lists >=1 URL, URLs are direct-download (not blob/drive)
  3. extract.py defines extract(input_dir, output_csv, weights_dir)
  4. extract.py RUNS on a tiny synthetic volume and produces a valid CSV
     (subject_id + numeric feature columns, embedding_dim matches model.yaml)

Fails the PR with a clear message if anything is wrong
"""
import sys
import os
import csv
import glob
import inspect
import tempfile
import importlib.util
from collections import Counter

import numpy as np

REQUIRED_YAML = {"name", "authors", "preprocessing", "embedding_dim", "datasets", "tasks"}
BAD_URL_MARKERS = ("drive.google.com", "dropbox.com", "/blob/", "docs.google.com")


def fail(msg):
    print(f"  FAIL: {msg}")
    return False


def check_yaml(model_dir):
    import yaml
    p = os.path.join(model_dir, "model.yaml")
    if not os.path.isfile(p):
        return fail("no model.yaml")
    meta = yaml.safe_load(open(p))
    missing = REQUIRED_YAML - set(meta or {})
    if missing:
        return fail(f"model.yaml missing fields: {sorted(missing)}")
    return meta


def check_weights(model_dir, meta=None):
    p = os.path.join(model_dir, "weights.txt")
    if not os.path.isfile(p):
        return fail("no weights.txt")
    urls = [l.strip() for l in open(p) if l.strip() and not l.startswith("#")]
    if not urls:
        # allowed only for the example (no real weights); real submissions need >=1
        if os.path.basename(model_dir) == "example-submission" or (meta or {}).get("weightless") or (meta or {}).get("weights_prestaged"):
            return True
        return fail("weights.txt lists no URLs")
    for u in urls:
        if any(m in u for m in BAD_URL_MARKERS):
            return fail(f"weights URL not a direct download: {u}")
        if not u.startswith("http"):
            return fail(f"weights URL malformed: {u}")
    return True


def check_extract_runs(model_dir, meta):
    p = os.path.join(model_dir, "extract.py")
    spec = importlib.util.spec_from_file_location("sub_extract", p)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        return fail(f"extract.py failed to import: {e}")
    if not hasattr(mod, "extract"):
        return fail("extract.py must define extract(input_dir, output_csv, weights_dir)")
    sig = inspect.signature(mod.extract)
    if len(sig.parameters) != 3:
        return fail(f"extract() must take 3 args (input_dir, output_csv, weights_dir); "
                    f"has {len(sig.parameters)}")

    import nibabel as nib
    tmp = tempfile.mkdtemp()
    idir = os.path.join(tmp, "in"); os.makedirs(idir)
    expected_subject_ids = ("SUB01", "SUB02")
    for sid in expected_subject_ids:
        sd = os.path.join(idir, sid); os.makedirs(sd)
        vol = (np.random.rand(16, 16, 16) * 100).astype(np.float32)
        if meta.get("preprocessing") == "turboprep-affine":
            # affine outputs are z scored with background near -60
            vol = np.random.randn(16, 16, 16).astype(np.float32)
            vol[:3] = vol[-3:] = -60.0
        fname = {"raw": "T1w.nii.gz", "cat12": "mwp1.nii"}.get(meta.get("preprocessing"), "normalized.nii.gz")
        nib.save(nib.Nifti1Image(vol, np.eye(4)), os.path.join(sd, fname))
        if meta.get("preprocessing") == "turboprep-affine":
            nib.save(nib.Nifti1Image((vol > -60).astype(np.uint8), np.eye(4)),
                     os.path.join(sd, "mask.nii.gz"))
    out = os.path.join(tmp, "out.csv")
    wdir = os.path.join(tmp, "weights"); os.makedirs(wdir)
    prep_py = os.path.join(model_dir, "preprocess.py")
    if os.path.isfile(prep_py):
        pspec = importlib.util.spec_from_file_location("sub_preprocess", prep_py)
        pmod = importlib.util.module_from_spec(pspec)
        try:
            pspec.loader.exec_module(pmod)
        except Exception as e:
            return fail(f"preprocess.py failed to import: {e}")
        if not hasattr(pmod, "preprocess") or len(inspect.signature(pmod.preprocess).parameters) != 2:
            return fail("preprocess.py must define preprocess(raw_dir, out_dir)")
        pdir = os.path.join(tmp, "preprocessed"); os.makedirs(pdir)
        try:
            pmod.preprocess(idir, pdir)
        except Exception as e:
            return fail(f"preprocess() raised on synthetic input: {e}")
        idir = pdir
    try:
        mod.extract(idir, out, wdir)
    except Exception as e:
        return fail(f"extract() raised on synthetic input: {e}")
    if not os.path.isfile(out):
        return fail("extract() produced no output CSV")

    with open(out, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return fail("output CSV has no data rows")
    header = rows[0]
    if not header or header[0] != "subject_id":
        return fail("output CSV first column must be 'subject_id'")
    n_feat = len(header) - 1
    folds = int(meta.get("folds", 1))   # models released as several fold encoders: one block per fold
    exp = int(meta["embedding_dim"]) * folds
    if n_feat != exp:
        return fail(f"output has {n_feat} feature cols but model.yaml embedding_dim={meta['embedding_dim']}"
                    + (f" x folds={folds}" if folds > 1 else ""))
    if folds > 1:
        for k in range(folds):
            n_k = sum(c.startswith(f"fold{k}_") for c in header[1:])
            if n_k != int(meta["embedding_dim"]):
                return fail(f"expected {meta['embedding_dim']} columns named fold{k}_*, found {n_k}")
    data_rows = [row for row in rows[1:] if row]
    counts = Counter(row[0] for row in data_rows)
    expected = set(expected_subject_ids)
    problems = []

    missing = expected - counts.keys()
    if missing:
        problems.append(f"missing subject IDs: {sorted(missing)}")

    duplicates = sorted(sid for sid, count in counts.items() if count > 1)
    if duplicates:
        problems.append(f"duplicate subject IDs: {duplicates}")

    unexpected = counts.keys() - expected
    if unexpected:
        problems.append(f"unexpected subject IDs: {sorted(unexpected)}")

    if problems:
        return fail("; ".join(problems))

    for row in data_rows:
        sid = row[0]
        features = row[1:]
        if len(features) != n_feat:
            return fail(f"{sid} has {len(features)} feature cols, expected {n_feat}")
        try:
            values = [float(x) for x in features]
        except ValueError:
            return fail(f"{sid} feature values are not numeric")
        if not np.isfinite(values).all():
            return fail(f"{sid} feature values are not finite")
    print(f"  ok: extract() ran, {len(data_rows)} rows x {n_feat} features (matches embedding_dim)")
    return True


def validate(model_dir):
    print(f"validating {model_dir}")
    if not os.path.isfile(os.path.join(model_dir, "extract.py")):
        print("  (no extract.py -> embeddings-only submission, skipping code checks)")
        return True
    meta = check_yaml(model_dir)
    if not meta:
        return False
    ok = check_weights(model_dir, meta)
    if meta.get("cluster_only"):
        print("  (cluster_only: model code is not public, skipping synthetic run)")
        return ok
    ok = check_extract_runs(model_dir, meta) and ok
    return ok


def main():
    targets = sys.argv[1:]
    if not targets:
        targets = [d for d in glob.glob("models/*") if os.path.isdir(d)]
        # also validate the example
        if os.path.isdir("example-submission"):
            targets.append("example-submission")
    all_ok = True
    for t in sorted(targets):
        all_ok = validate(t) and all_ok
    print("\n" + ("ALL SUBMISSIONS VALID" if all_ok else "VALIDATION FAILED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
