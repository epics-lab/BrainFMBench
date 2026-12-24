#!/usr/bin/env python3
"""
BrainFMBench cluster runner (the async reap/sow orchestrator).
"""
import os
import sys
import urllib.request

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssh_manager import ClusterSSH

REPO = os.getcwd()
CLUSTER_STAGING = "/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/openmribench_ci_runs"   # per-submission workdirs, project space (scratch is purged)
CLUSTER_DATA = "/home/arelbaha/links/projects/rrg-glatard/arelbaha/brainfmbench/OpenMRIdatasets"           # uniform data root
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extract_template.sh")
CLUSTER_USER = "arelbaha"

SUPPORTED_PREP = {"turboprep", "turboprep-affine", "cat12", "raw"}
MAX_CSV_BYTES = 50_000_000


def job_name(slug, dataset):
    return f"ombench_{slug}_{dataset}"


def load_submission(model_dir):
    meta = yaml.safe_load(open(os.path.join(model_dir, "model.yaml")))
    slug = os.path.basename(model_dir)
    return {
        "slug": slug,
        "name": meta.get("name", slug),
        "datasets": meta.get("datasets", []),
        "preprocessing": meta.get("preprocessing", "turboprep"),
        "cpus": int(meta.get("cpus", 4)),
        "walltime": str(meta.get("walltime", "3:00:00")),
        "gpus": int(meta.get("gpus", 0)),
        "gpu_type": str(meta.get("gpu_type", "")),
        "venv_prestaged": bool(meta.get("venv_prestaged", False)),
        "weights_prestaged": bool(meta.get("weights_prestaged", False)),
        "has_extract": os.path.isfile(os.path.join(model_dir, "extract.py")),
        "has_weights": os.path.isfile(os.path.join(model_dir, "weights.txt")),
        "dir": model_dir,
    }


def features_present_in_repo(model_dir, dataset):
    return any(os.path.isfile(os.path.join(model_dir, "features", dataset + ext))
               for ext in (".csv", ".parquet"))


def download_weights(weights_txt, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    urls = [l.strip() for l in open(weights_txt) if l.strip() and not l.startswith("#")]
    saved = []
    for url in urls:
        fname = url.split("?")[0].split("/")[-1] or "weight.bin"
        out = os.path.join(dest_dir, fname)
        print(f"    downloading {url} -> {fname}")
        urllib.request.urlretrieve(url, out)
        saved.append(out)
    if not saved:
        print(f"    note: {weights_txt} lists no URLs (weightless submission) -- ok")
    return saved


def gpu_line(gpus, gpu_type=""):
    """Whole GPUs by default; gpu_type requests a specific GPU or MIG slice, e.g. nvidia_h100_80gb_hbm3_1g.10gb."""
    if not gpus:
        return ""
    return f"#SBATCH --gpus={gpu_type}:{gpus}" if gpu_type else f"#SBATCH --gpus-per-node={gpus}"


def render_template(slug, dataset, workdir, modeldir, input_dir, cpus=4, walltime="3:00:00", gpus=0, gpu_type=""):
    t = open(TEMPLATE).read()
    return (t.replace("__JOBNAME__", job_name(slug, dataset))
             .replace("__MODEL_SLUG__", slug)
             .replace("__DATASET__", dataset)
             .replace("__WORKDIR__", workdir)
             .replace("__MODELDIR__", modeldir)
             .replace("__INPUT_DIR__", input_dir)
             .replace("__CPUS__", str(cpus))
             .replace("__WALLTIME__", walltime)
             .replace("__ACCOUNT__", "def-glatard_gpu" if gpus else "rrg-glatard")
             .replace("__GPU_LINE__", gpu_line(gpus, gpu_type)))


def ensure_venv(ssh, sub, modeldir):
    """Stage requirements.txt; the sbatch job builds the venv from it.

    The robot account's whitelist permits no shell chaining, so the build
    cannot run here."""
    if sub.get("venv_prestaged"):
        print("    ENV: venv_prestaged -> using the venv already on the cluster")
        return
    reqs_local = os.path.join(sub["dir"], "requirements.txt")

    if not os.path.isfile(reqs_local):
        ssh.run(f"rm -rf {modeldir}/venv {modeldir}/requirements.txt", check=False)
        print("    ENV: no requirements.txt -> shared environment")
        return

    ssh.scp_up(reqs_local, f"{modeldir}/requirements.txt")
    print("    ENV: staged requirements.txt (venv built in the job)")


def stage_weights(ssh, sub, modeldir):
    """Weights live at model level, so both datasets share one download."""
    # No shell redirects here: the whitelist passes them as literal arguments.
    rc, out, _ = ssh.run(f"ls -A {modeldir}/weights", check=False)
    if rc == 0 and out.strip():
        print("    WEIGHTS: already staged, skipping download")
        return

    if sub.get("weights_prestaged"):
        raise SystemExit(f"weights_prestaged but {modeldir}/weights is empty: stage them by hand first")
    local_wdir = os.path.join("/tmp", f"ombench_{sub['slug']}_weights")
    os.makedirs(local_wdir, exist_ok=True)
    download_weights(os.path.join(sub["dir"], "weights.txt"), local_wdir)
    for wf in os.listdir(local_wdir):
        ssh.scp_up(os.path.join(local_wdir, wf), f"{modeldir}/weights/{wf}")


def sow(ssh, sub, dataset):
    """Stage weights + extract.py to the cluster and sbatch the extraction."""
    slug = sub["slug"]
    prep = sub["preprocessing"]
    if prep not in SUPPORTED_PREP:
        print(f"    SKIP sow: unsupported preprocessing '{prep}'")
        return

    modeldir = f"{CLUSTER_STAGING}/{slug}"
    workdir = f"{modeldir}/{dataset}"
    input_dir = f"{CLUSTER_DATA}/{dataset}/{prep}"

    local_stage = os.path.join("/tmp", f"ombench_{slug}_{dataset}")
    os.makedirs(local_stage, exist_ok=True)
    job_sh = os.path.join(local_stage, "job.sh")
    with open(job_sh, "w") as f:
        f.write(render_template(slug, dataset, workdir, modeldir, input_dir,
                                sub["cpus"], sub["walltime"], sub["gpus"], sub["gpu_type"]))

    ssh.run(f"mkdir -p {workdir} {modeldir}/weights")
    ensure_venv(ssh, sub, modeldir)
    stage_weights(ssh, sub, modeldir)
    ssh.scp_up(os.path.join(sub["dir"], "extract.py"), f"{modeldir}/extract.py")
    prep_local = os.path.join(sub["dir"], "preprocess.py")
    if os.path.isfile(prep_local):
        ssh.scp_up(prep_local, f"{modeldir}/preprocess.py")
    else:
        ssh.run(f"rm -f {modeldir}/preprocess.py", check=False)
    skip = {"extract.py", "preprocess.py", "weights.txt", "requirements.txt", "model.yaml", "results.json"}
    for root, dirs, files in os.walk(sub["dir"]):
        dirs[:] = [d for d in dirs if d not in ("features", "__pycache__")]
        rel = os.path.relpath(root, sub["dir"])
        for fn in files:
            if rel == "." and fn in skip:
                continue
            src = os.path.join(root, fn)
            if os.path.islink(src) or not os.path.realpath(src).startswith(os.path.realpath(sub["dir"]) + os.sep):
                print(f"    SKIP upload (symlink or outside model dir): {src}")
                continue
            dest = f"{modeldir}/{fn}" if rel == "." else f"{modeldir}/{rel}/{fn}"
            ssh.run(f"mkdir -p {os.path.dirname(dest)}")
            ssh.scp_up(src, dest)
    ssh.scp_up(job_sh, f"{workdir}/job.sh")

    rc, out, err = ssh.run(f"sbatch --chdir={workdir} {workdir}/job.sh", check=False)
    if rc == 0:
        print(f"    SOW: submitted -> {out.strip()}")
    else:
        print(f"    SOW FAILED: {err.strip()}")


def reap(ssh, sub, dataset):
    """Pull ONLY the features CSV back into the repo."""
    slug = sub["slug"]
    workdir = f"{CLUSTER_STAGING}/{slug}/{dataset}"
    remote_csv = f"{workdir}/{dataset}.csv"
    dest_dir = os.path.join(sub["dir"], "features")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, dataset + ".csv")
    ssh.scp_down(remote_csv, dest)
    print(f"    REAP: pulled {dataset}.csv -> {dest}")
    if os.path.getsize(dest) > MAX_CSV_BYTES:
        import pandas as pd
        df = pd.read_csv(dest)
        df[df.columns[1:]] = df[df.columns[1:]].astype("float32")
        pq = dest[:-4] + ".parquet"
        df.to_parquet(pq, index=False)
        os.remove(dest)
        print(f"    REAP: {dataset}.csv over {MAX_CSV_BYTES} bytes -> {pq}")


def main():
    dry = '--dry-run' in sys.argv
    if dry:
        print('*** DRY RUN: no sbatch / scp will happen ***')
    ssh = ClusterSSH()
    queued = None  # asked only when features are missing, so a closed cluster matters only then

    model_dirs = sorted(d for d in
                        (os.path.join(REPO, "models", x) for x in os.listdir(os.path.join(REPO, "models")))
                        if os.path.isdir(d))

    reaped_slugs = set()
    for md in model_dirs:
        sub = load_submission(md)
        # only code-submissions (have extract.py + weights.txt) need the cluster;
        # embeddings-only submissions already ship their features.
        if not (sub["has_extract"] and sub["has_weights"]):
            continue
        print(f"\n== {sub['name']} ({sub['slug']}) ==")
        for dataset in sub["datasets"]:
            if features_present_in_repo(md, dataset):
                print(f"  {dataset}: features already in repo -> nothing to do")
                continue
            if queued is None:
                queued = ssh.squeue_job_names(CLUSTER_USER)
                print(f"jobs in queue: {sorted(queued) or 'none'}")
            jn = job_name(sub["slug"], dataset)
            done_flag = f"{CLUSTER_STAGING}/{sub['slug']}/{dataset}/{dataset}.done"
            if ssh.exists(done_flag):
                if dry:
                    print(f'  {dataset}: [dry] would REAP')
                else:
                    reap(ssh, sub, dataset)
                    reaped_slugs.add(sub["slug"])
            elif jn in queued:
                print(f"  {dataset}: job {jn} still in queue -> skip (reap later)")
            else:
                print(f"  {dataset}: no artifact, not queued -> sow")
                if dry:
                    print(f'  {dataset}: [dry] would SOW (download weights, scp, sbatch)')
                else:
                    sow(ssh, sub, dataset)

    slugs = " ".join(sorted(reaped_slugs))
    print(f"\ndone. reaped={slugs or 'none'}")

    # Which models gained features, so the workflow scores only those.
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a") as f:
            f.write(f"reaped={slugs}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
