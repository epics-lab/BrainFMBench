"""Attentive probing on frozen encoder tokens, with the exact BrainFMBench splits (pilot).

Probe: AttentiveClassifier from Brain2Vec (CBICA/Brain2Vec, attentive_probing branch), the
V-JEPA style attentive pooler. Three training presets:
  bfb        (default): the brain2vec preset with lr 1e-4, tokens standardized per channel (fit on
                        training subjects only) and a class-balanced loss
  brain2vec:  AdamW lr 0.01, weight decay 0.05 on all parameters, betas (0.9, 0.95),
              cosine schedule, batch 8, depth 1, 8 heads
  neurojepa:  Neuro-JEPA configs/finetune/finetune_neurojepa.yaml: depth 3, 16 heads, AdamW
              lr 3e-5 with 2 warmup epochs from 3e-9 then cosine to 3e-9, weight decay 1e-5
              (not on biases and norms), betas (0.9, 0.999), 15 epochs, batch 16
Any flag given explicitly overrides the preset. BCE with logits for binary tasks, L1 loss for
regression. Trained for a fixed number of epochs; the held-out test set is never used for
model selection.

Splits copy eval/scorer.py: subjects aligned and sorted like load_aligned, then for each
seed in SEEDS a 10% held-out test (stratified for classification), 5-fold CV on the rest
(25 values) and a refit on all non-test subjects for the test score (5 values).

Usage:
  python attentive_probe.py <tokens_dir> <DATASET> <task> <out_json> [--epochs 30]
Run from the BrainFMBench repo root so labels/ and eval/ are found.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

sys.path.insert(0, "eval")
from scorer import SEEDS, TASK_TYPE  # noqa: E402
from Brain2Vec.models.attentive_pooler import AttentiveClassifier, EPClassifier # noqa: E402


def load(tokens_dir, dataset, task):
    print(f"[attentive] loading {dataset} tokens ...", flush=True)
    ids = open(os.path.join(tokens_dir, f"{dataset}_ids.txt")).read().split()
    # one sequential read; random access on a memmap is very slow on Lustre
    tokens = np.load(os.path.join(tokens_dir, f"{dataset}_tokens.npy"))
    labels = pd.read_csv(f"labels/{dataset}.csv").set_index("subject_id")
    pos = {s: i for i, s in enumerate(ids)}
    # sort the labels' own subject_id values, as load_aligned does, so numeric IDs (PNC)
    # get the same numeric order and therefore the same splits as the leaderboard
    common = sorted(v for v in labels.index if str(v) in pos)
    y = labels.loc[common, task].to_numpy()
    keep = ~pd.isna(y)
    rows = [pos[str(s)] for s, k in zip(common, keep) if k]
    return tokens, np.asarray(rows), y[keep]


PRESETS = {
    "brain2vec": dict(epochs=30, lr=0.01, batch=8, heads=8, depth=1, wd=0.05, betas=[0.9, 0.95],
                      warmup=0, min_lr=0.0, wd_exclude_bias_norm=False, normalize=False, balanced=False),
    "neurojepa": dict(epochs=15, lr=3e-5, batch=16, heads=16, depth=3, wd=1e-5, betas=[0.9, 0.999],
                      warmup=2, min_lr=3e-9, wd_exclude_bias_norm=True, normalize=False, balanced=False),
}
PRESETS["bfb"] = dict(PRESETS["brain2vec"], lr=1e-4, normalize=True, balanced=True)


def fit_predict(X, y_train, train_idx, pred_idx, kind, args, seed, device):
    torch.manual_seed(seed)
    if args.probing_type == "EP":
        model = EPClassifier(
            num_classes=1,
            dim=X.shape[-1],
            num_heads=1,  # EP uses a single head; its forward assumes it
            num_queries=args.num_queries,
            attn_drop=args.attn_drop,
            proj_drop=args.proj_drop,
        ).to(device)
    else:
        model = AttentiveClassifier(
            num_classes=1,
            dim=X.shape[-1],
            num_heads=args.heads,
            depth=args.depth,
            attn_drop=args.attn_drop,
            proj_drop=args.proj_drop,
        ).to(device)
    if args.wd_exclude_bias_norm:
        decay = [p for n, p in model.named_parameters() if "bias" not in n and p.dim() > 1]
        no_decay = [p for n, p in model.named_parameters() if "bias" in n or p.dim() <= 1]
        groups = [{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}]
    else:
        groups = [{"params": list(model.parameters()), "weight_decay": args.wd}]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=tuple(args.betas))
    steps_per_epoch = (len(train_idx) + args.batch - 1) // args.batch
    total, warm = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch

    def lr_at(step):  # linear warmup from min_lr, then cosine down to min_lr
        if step < warm:
            return args.min_lr + (args.lr - args.min_lr) * step / max(warm, 1)
        t = (step - warm) / max(total - warm, 1)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + np.cos(np.pi * t))
    step = 0
    if kind == "classification" and args.balanced:
        pos = float(y_train.sum()); neg = float(len(y_train) - pos)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / max(pos, 1.0), device=device))
    else:
        loss_fn = torch.nn.BCEWithLogitsLoss() if kind == "classification" else torch.nn.L1Loss()
    if args.normalize:  # per-channel z-score from the training subjects only, like the linear probe's scaler
        s1 = torch.zeros(X.shape[-1], device=device, dtype=torch.float64); s2 = torch.zeros_like(s1); n = 0
        for b in range(0, len(train_idx), 32):
            xb = X[train_idx[b:b + 32]].double()
            s1 += xb.sum(dim=(0, 1)); s2 += (xb * xb).sum(dim=(0, 1)); n += xb.shape[0] * xb.shape[1]
        mu = (s1 / n).float(); sd = (s2 / n - (s1 / n) ** 2).clamp_min(1e-12).sqrt().float()
        prep = lambda xb: (xb.float() - mu) / sd
    else:
        prep = lambda xb: xb.float()
    yt = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    g = torch.Generator().manual_seed(seed)
    for _ in range(args.epochs):
        model.train()
        order = torch.randperm(len(train_idx), generator=g)
        for b in range(0, len(order), args.batch):
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step)
            step += 1
            sel = order[b:b + args.batch]
            xb = prep(X[train_idx[sel]])
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                out = model(xb).squeeze(-1)
            loss = loss_fn(out.float(), yt[sel])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for b in range(0, len(pred_idx), 64):
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                preds.append(model(prep(X[pred_idx[b:b + 64]])).squeeze(-1).float().cpu())
    out = torch.cat(preds).numpy()
    return torch.sigmoid(torch.from_numpy(out)).numpy() if kind == "classification" else out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tokens_dir"); p.add_argument("dataset"); p.add_argument("task"); p.add_argument("out_json")
    p.add_argument("--preset", choices=list(PRESETS), default="bfb")
    for k in ("epochs", "batch", "heads", "depth", "warmup"):
        p.add_argument(f"--{k}", type=int)
    for k in ("lr", "wd", "min_lr"):
        p.add_argument(f"--{k.replace('_', '-')}", dest=k, type=float)
    p.add_argument("--probing-type", "--probing_type", dest="probing_type", type=str, required=False, default="classic",
                   help="Selects probing type, either classic or EP to follow https://arxiv.org/pdf/2506.10178")
    p.add_argument("--num-queries", "--num_queries", dest="num_queries", type=int, required=False, default=16, 
                   help="Only for probing_type=EP. Selects the number of learnable queries")
    p.add_argument("--attn-drop", "--attn_drop", dest="attn_drop", type=float, default=0.0,
                   help="attention dropout in the cross attention block")
    p.add_argument("--proj-drop", "--proj_drop", dest="proj_drop", type=float, default=0.0,
                   help="projection dropout in the cross attention block")
    p.add_argument("--betas", type=float, nargs=2)
    p.add_argument("--normalize", action=argparse.BooleanOptionalAction,
                   help="per-channel z-score of tokens, fit on training subjects")
    p.add_argument("--balanced", action=argparse.BooleanOptionalAction,
                   help="class-balanced BCE (pos_weight = n_neg / n_pos)")
    args = p.parse_args()
    for k, v in PRESETS[args.preset].items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    print(f"[attentive] preset {args.preset}: " + ", ".join(f"{k}={getattr(args, k)}" for k in PRESETS[args.preset]),
          flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kind = TASK_TYPE[args.task]
    if kind == "classification" and args.task not in ("sex", "p_factor_nonzero", "handedness"):
        raise SystemExit(f"unsupported task {args.task}")
    tokens, rows, y = load(args.tokens_dir, args.dataset, args.task)
    y = y.astype(int) if kind == "classification" else y.astype(float)
    X = torch.as_tensor(np.asarray(tokens[rows]), device=device)  # float16, whole dataset on device
    print(f"[attentive] {args.dataset}/{args.task}: {len(y)} subjects, tokens {tuple(X.shape[1:])}, {device}", flush=True)

    cv_m1, cv_m2, te_m1, te_m2 = [], [], [], []
    n = np.arange(len(y))
    for seed in SEEDS:
        cv_idx, test_idx = train_test_split(n, test_size=int(0.1 * len(y)),
                                            stratify=y if kind == "classification" else None, random_state=seed)
        split = (StratifiedKFold(5, shuffle=True, random_state=seed).split(cv_idx, y[cv_idx])
                 if kind == "classification" else KFold(5, shuffle=True, random_state=seed).split(cv_idx))
        for tr_rel, va_rel in list(split) + [(None, None)]:
            tr, va = (cv_idx[tr_rel], cv_idx[va_rel]) if tr_rel is not None else (cv_idx, test_idx)
            print(f"[attentive]   seed {seed} fit on {len(tr)} subjects", flush=True)
            pred = fit_predict(X, y[tr], torch.as_tensor(tr), torch.as_tensor(va), kind, args, seed, device)
            if kind == "classification":
                m1, m2 = balanced_accuracy_score(y[va], (pred > 0.5).astype(int)), roc_auc_score(y[va], pred)
            else:
                m1, m2 = mean_absolute_error(y[va], pred), r2_score(y[va], pred)
            (cv_m1 if tr_rel is not None else te_m1).append(float(m1))
            (cv_m2 if tr_rel is not None else te_m2).append(float(m2))
        print(f"[attentive] seed {seed}: test {te_m1[-1]:.3f} / {te_m2[-1]:.3f}", flush=True)

    a, b = ("acc", "auc") if kind == "classification" else ("mae", "r2")
    res = {"dataset": args.dataset, "task": args.task, "probe": "attentive", "preset": args.preset,
           "epochs": args.epochs, "lr": args.lr, "wd": args.wd,
           "normalize": args.normalize, "balanced": args.balanced, "depth": args.depth, "heads": 1 if args.probing_type == "EP" else args.heads, "batch": args.batch,
           f"test_{a}_mean": float(np.mean(te_m1)), f"test_{a}_std": float(np.std(te_m1)),
           f"test_{b}_mean": float(np.mean(te_m2)), f"test_{b}_std": float(np.std(te_m2)),
           f"test_{a}_seeds": te_m1, f"test_{b}_seeds": te_m2,
           f"cv_{a}_values": cv_m1, f"cv_{b}_values": cv_m2}
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    json.dump(res, open(args.out_json, "w"), indent=1)
    print(f"[attentive] {args.dataset}/{args.task}: test {a} {np.mean(te_m1):.3f}+/-{np.std(te_m1):.3f}, "
          f"{b} {np.mean(te_m2):.3f}+/-{np.std(te_m2):.3f}, cv {a} {np.mean(cv_m1):.3f}", flush=True)


if __name__ == "__main__":
    main()
