#!/usr/bin/env python3

"""Validate every models/*/model.yaml against the submission schema."""

import re
import sys
from pathlib import Path
import yaml

REQUIRED = {"name": str, "authors": list, "preprocessing": str, "embedding_dim": int}
ALLOWED_PREPROCESSING = {"turboprep", "turboprep-affine", "cat12", "freesurfer", "raw"}
ALLOWED_DATASETS = {"NKI", "HBN", "PNC", "BHRC", "CCNP", "ADHD200", "PAN", "UCLA", "MIND", "ABIDE"}
ALLOWED_TASKS = {"sex", "age", "bmi", "handedness", "p_factor", "p_factor_nonzero",
                 "internalizing", "externalizing", "adhd", "autism", "cognition", "symptoms", "diagnosis", "mci"}
SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

def validate_one(path):
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        return [f"{path}: not valid YAML ({e})"]
    if not isinstance(data, dict):
        return [f"{path}: top level must be a mapping of fields"]
    errors = []
    slug = path.parent.name
    if not SLUG.match(slug):
        errors.append(f"{path}: folder name '{slug}' must use only lowercase letters, "
                      f"digits, '_' and '-', and start with a letter or digit")
    for key, allowed in (("datasets", ALLOWED_DATASETS), ("tasks", ALLOWED_TASKS),
                         ("pretraining_overlap", ALLOWED_DATASETS)):
        vals = data.get(key, [])
        if not isinstance(vals, list):
            errors.append(f"{path}: '{key}' must be a list")
            continue
        bad = [v for v in vals if v not in allowed]
        if bad:
            errors.append(f"{path}: unknown {key} {bad}; allowed: {sorted(allowed)}")
    for field, expected in REQUIRED.items():
        if field not in data:
            errors.append(f"{path}: missing required field '{field}'")
        elif not isinstance(data[field], expected):
            errors.append(f"{path}: '{field}' must be {expected.__name__}, "
                          f"got {type(data[field]).__name__}")
    pp = data.get("preprocessing")
    if isinstance(pp, str) and pp not in ALLOWED_PREPROCESSING:
        errors.append(f"{path}: preprocessing '{pp}' not in {sorted(ALLOWED_PREPROCESSING)}")
    skull = data.get("skull_stripped")
    if pp == "raw" and not isinstance(skull, bool):
        errors.append(f"{path}: 'preprocessing: raw' needs 'skull_stripped: true', or false for the whole head leaderboard")
    elif pp != "raw" and skull not in (None, True):
        errors.append(f"{path}: 'skull_stripped' can only be false with 'preprocessing: raw'")
    dim = data.get("embedding_dim")
    if isinstance(dim, int) and dim <= 0:
        errors.append(f"{path}: embedding_dim must be positive")
    return errors

def main():
    files = sorted(Path("models").glob("*/model.yaml"))
    if not files:
        print("No models/*/model.yaml found — nothing to validate.")
        return 0
    all_errors = []
    for f in files:
        errs = validate_one(f)
        all_errors += errs
        print(f"{'FAIL' if errs else 'OK'}: {f}")
    if all_errors:
        print("\nValidation failed:")
        for e in all_errors:
            print(f"  - {e}")
        return 1
    print(f"\nAll {len(files)} model.yaml file(s) valid.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
