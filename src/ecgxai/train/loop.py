"""Training loop (SPEC §6): BCEWithLogits (+ per-sample weights), AdamW + OneCycle, best epoch by val_a macro AUROC on
full 10 s records, early stopping counted from ``start_epoch``, deterministic execution.

Outputs in ``<output_root>/<run_id>/`` (SPEC §5): config.yaml, model.safetensors, normalizer.json, history.csv,
metrics_val.json (val_a only), preds_val_a.npz, preds_val_b.npz (logits, ids, labels: val_b labels are for conformal
calibration only, no metric is computed on them here), run.json.
"""

import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from safetensors.torch import save_file
from torch import nn
from torch.utils.data import DataLoader

from ecgxai.config import TrainConfig, to_dict
from ecgxai.data import RAW_PTBXL, REPO_ROOT
from ecgxai.data.artifact import assign_artifact
from ecgxai.data.cache import PROCESSED, load_meta, load_segments, rows_of
from ecgxai.data.dataset import ECGDataset
from ecgxai.data.electrode_noise import ElectrodeNoise
from ecgxai.data.labels import SUPERCLASSES, load_metadata, load_scp, subdiag_targets, superdiag_targets
from ecgxai.data.normalization import Normalizer, ids_sha256
from ecgxai.data.segments import WAVES
from ecgxai.data.splits import make_splits
from ecgxai.eval.bootstrap import bootstrap_ci
from ecgxai.eval.metrics import fmax, macro_auprc, macro_auroc, per_class_auroc
from ecgxai.models import build_model
from ecgxai.models.wrappers import LeadSubsetModel, NormalizedModel
from ecgxai.train.transforms import ArtifactSpike, Bandpass, Compose, SegmentRemoval
from ecgxai.utils import seed_everything

WINDOW = 250  # benchmark protocol (P1.3): 2.5 s windows with 50 % overlap, element-wise max over windows
WINDOW_STRIDE = 125
EVAL_BATCH = 128
EVAL_WORKERS = 2
BOOTSTRAP_N = 1000


CODE_SHA_FILE = "CODE_SHA"  # written by scripts/kaggle/package.py (build_code) into the `git archive` tree


def git_state() -> tuple[str, bool]:
    """(short sha, dirty) of the repository.

    Without a ``.git`` (Kaggle code dataset), ``ECGXAI_GIT_SHA`` must be set and equal the sha stored in
    ``REPO_ROOT/CODE_SHA`` by the packaging script; a `git archive` is clean by construction (D-020).
    """
    env = os.environ.get("ECGXAI_GIT_SHA")
    if env is not None:
        if (REPO_ROOT / ".git").exists():
            raise RuntimeError("ECGXAI_GIT_SHA is only for code without .git (Kaggle tarball); unset it here")
        f = REPO_ROOT / CODE_SHA_FILE
        if not f.is_file() or f.read_text().strip() != env:
            raise RuntimeError(f"ECGXAI_GIT_SHA={env} does not match {f} (code tarball)")
        return env, False
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT)
    # tracked files only: untracked files (queue worktree symlinks, drafts) are not imported by training
    st = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=REPO_ROOT
    )
    return sha.stdout.strip(), bool(st.stdout.strip())


def targets(cfg: TrainConfig, meta: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """(N_all, C) float32 targets in meta row order and class names."""
    if cfg.data.min_likelihood == 0.0:
        cols = [c for c in meta.columns if c.startswith("y_" if cfg.task == "superdiag" else "sub_")]
        return meta[cols].to_numpy(np.float32), [c.split("_", 1)[1] for c in cols]
    raw, scp = load_metadata(RAW_PTBXL), load_scp(RAW_PTBXL)
    raw = raw.loc[meta.index]
    if cfg.task == "superdiag":
        return superdiag_targets(raw, scp, cfg.data.min_likelihood).astype(np.float32), list(SUPERCLASSES)
    y, names = subdiag_targets(raw, scp, cfg.data.min_likelihood)
    return y.astype(np.float32), names


def sex_age_inverse_weights(meta: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    """(N,) weights proportional to 1 / size of the (sex, age bin) cell among ``ids`` (train), mean 1."""
    cell = meta.loc[ids, "sex_label"].astype(str) + "|" + meta.loc[ids, "age_bin"].fillna("NA").astype(str)
    w = 1.0 / cell.map(cell.value_counts()).to_numpy(float)
    return (w * len(w) / w.sum()).astype(np.float32)


def _record_transforms(cfg, meta, ids_by_split, y_all, normalizer, seed) -> dict:
    """Record transforms per split; the artefact is injected in train and val_a only (never in test)."""
    common = []
    if cfg.preprocess.bandpass != "none":
        common.append(Bandpass(*cfg.preprocess.bandpass))
    seg = None
    if cfg.data.remove_segment != "none" or cfg.artifact.enabled:
        seg = load_segments()
    if cfg.data.remove_segment != "none":
        common.append(SegmentRemoval(seg["seg"][:, WAVES.index(cfg.data.remove_segment)], normalizer.mu))
    out = {}
    for k, (split, ids) in enumerate(ids_by_split.items()):
        ts = list(common)
        if cfg.artifact.enabled and split in ("train", "val_a"):
            rows = rows_of(meta, ids)
            y = y_all[rows, SUPERCLASSES.index(cfg.artifact.target)]
            a = assign_artifact(
                y, cfg.artifact.rho, cfg.artifact.q, seed + k, folds=meta.loc[ids, "strat_fold"].to_numpy()
            )
            ts.append(
                ArtifactSpike(
                    rows[a], seg["rpeaks"], cfg.artifact.amp_mv, cfg.artifact.electrode, cfg.artifact.offset_ms
                )
            )
        out[split] = Compose(ts) if ts else None
    return out


@torch.no_grad()
def predict(model: nn.Module, ds: ECGDataset, windowed: bool = False, device: str = "cpu") -> np.ndarray:
    """(N, C) logits on full records (or the max over 2.5 s windows with 50 % overlap when ``windowed``).

    ``device`` is where the model lives; batches are moved there and logits come back as a CPU numpy array."""
    model.eval()
    out = []
    for x, _, _ in DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=EVAL_WORKERS):
        x = x.to(device)
        if windowed:
            starts = range(0, x.shape[-1] - WINDOW + 1, WINDOW_STRIDE)
            out.append(torch.stack([model(x[..., s : s + WINDOW]) for s in starts]).amax(dim=0).cpu())
        else:
            out.append(model(x).cpu())
    return torch.cat(out).numpy()


def device_info(device: str) -> dict:
    """Device fields of run.json; GPU runs are not bit-reproducible (D-020)."""
    info = {"device": device, "bit_reproducible": device == "cpu"}
    if device == "cuda":
        info |= {
            "cuda_device_name": torch.cuda.get_device_name(0),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "deterministic_warn_only": True,
        }
    return info


def should_stop(epoch: int, last_improvement_epoch: int, start_epoch: int, patience: int) -> bool:
    """Early stopping (SPEC §6): stop when ``patience`` epochs have passed without an improvement of >= min_delta,
    counting only epochs >= ``start_epoch`` (epochs are 1-based; ``last_improvement_epoch`` 0 = none yet)."""
    return epoch >= start_epoch and epoch - max(last_improvement_epoch, start_epoch - 1) >= patience


def train(
    cfg: TrainConfig,
    seed: int,
    dry_run: bool = False,
    allow_dirty: bool = False,
    limit_train: int | None = None,
    limit_eval: int | None = None,
    device: str = "cpu",
) -> dict:
    """Train one run. Returns a summary dict (run_id, out_dir, ...).

    Parameters
    ----------
    cfg : TrainConfig
    seed : int
        Seed (the CLI seed; overrides ``cfg.train.seed`` and enters the run_id).
    dry_run : bool
        One forward/backward batch; nothing is written.
    allow_dirty : bool
        Allow an uncommitted working tree (tests only; real runs need a clean tree, the run_id embeds the sha).
    limit_train, limit_eval : int | None
        Subsample train / val ids (smoke tests only).
    device : str
        "cpu" or "cuda". On CUDA, deterministic algorithms run with ``warn_only=True`` because adaptive avg / max
        pooling and max pooling have no deterministic CUDA backward (D-020).
    """
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' but CUDA is not available")
    seed_everything(seed)
    torch.use_deterministic_algorithms(cfg.train.deterministic, warn_only=device == "cuda")
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - cfg.train.num_workers))
    sha, dirty = git_state()
    if dirty and not (allow_dirty or dry_run):
        raise RuntimeError("working tree is dirty: commit first (the run_id embeds the git sha)")
    run_id = f"{cfg.name}_s{seed}_{sha}"
    root = Path(cfg.output_root)
    out = (root if root.is_absolute() else REPO_ROOT / root) / run_id
    if out.exists():
        raise FileExistsError(f"{out} exists; never overwrite a run_id")

    meta = load_meta()
    splits = make_splits(meta)
    rng = np.random.default_rng(seed)
    ids = {k: splits[k] for k in ("train", "val_a", "val_b")}
    if limit_train:
        ids["train"] = np.sort(rng.choice(ids["train"], limit_train, replace=False))
    if limit_eval:
        for k in ("val_a", "val_b"):
            ids[k] = np.sort(rng.choice(ids[k], min(limit_eval, len(ids[k])), replace=False))
    y_all, classes = targets(cfg, meta)
    y = {k: y_all[rows_of(meta, v)] for k, v in ids.items()}
    if cfg.data.shuffle_labels:  # R4: label randomisation, train labels only
        y["train"] = y["train"][rng.permutation(len(y["train"]))]
    weights = sex_age_inverse_weights(meta, ids["train"]) if cfg.data.sample_weights == "sex_age_inverse" else None

    normalizer = Normalizer.load(PROCESSED / "normalizer.json")
    if normalizer.fitted_on != ids_sha256(splits["train"]):
        raise RuntimeError("normalizer.json was not fitted on the train ids of make_splits")
    tfs = _record_transforms(cfg, meta, ids, y_all, normalizer, seed)
    augment = ElectrodeNoise() if cfg.data.augment == "electrode_noise" else None
    ds_train = ECGDataset(
        ids["train"],
        y["train"],
        cfg.data.crop_len,
        augment=augment,  # TRAIN-ONLY augmentation
        sample_weights=weights,
        record_transform=tfs["train"],
    )
    ds_val = {k: ECGDataset(ids[k], y[k], None, augment=None, record_transform=tfs[k]) for k in ("val_a", "val_b")}

    leads = cfg.leads
    kw = {} if cfg.model.arch == "resnet1d_wang" else {"kernel_size": cfg.model.kernel_size, "widen": cfg.model.widen}
    inner = build_model(cfg.model.arch, n_classes=len(classes), in_leads=len(leads) if leads else 12, **kw)
    model = LeadSubsetModel(inner, leads, normalizer) if leads else NormalizedModel(inner, normalizer)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        ds_train,
        batch_size=cfg.optim.batch_size,
        shuffle=True,
        generator=g,
        num_workers=0 if dry_run else cfg.train.num_workers,
        drop_last=len(ds_train) > cfg.optim.batch_size,
        persistent_workers=not dry_run and cfg.train.num_workers > 0,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.optim.lr, epochs=cfg.optim.epochs, steps_per_epoch=len(loader), pct_start=cfg.optim.pct_start
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    def step(x, yb, wb) -> float:
        x, yb, wb = x.to(device), yb.to(device), wb.to(device)
        model.train()
        opt.zero_grad()
        loss = (loss_fn(model(x), yb).mean(dim=1) * wb).mean()
        loss.backward()
        opt.step()
        sched.step()
        return loss.item()

    if dry_run:
        x, yb, wb = next(iter(loader))
        loss = step(x, yb, wb)
        print(
            f"[train] dry run OK: run_id {run_id} -> {out} (batch {tuple(x.shape)}, loss {loss:.4f}, params {n_params})"
        )
        return {"dry_run": True, "run_id": run_id, "out_dir": str(out), "loss": loss, "n_params": n_params}

    out.mkdir(parents=True)
    started = time.time()
    history, best_auc, best_state, best_epoch = [], -np.inf, None, 0
    es_best, es_epoch, stopped = -np.inf, 0, cfg.optim.epochs
    es = cfg.train.early_stopping
    for epoch in range(1, cfg.optim.epochs + 1):
        t0 = time.time()
        losses = [step(x, yb, wb) for x, yb, wb in loader]
        auc = macro_auroc(y["val_a"], predict(model, ds_val["val_a"], device=device))
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "val_a_macro_auroc": auc,
                "lr": sched.get_last_lr()[0],
                "seconds": time.time() - t0,
            }
        )
        print(
            f"[train] {run_id} epoch {epoch}: loss {history[-1]['loss']:.4f} val_a AUROC {auc:.4f} "
            f"({history[-1]['seconds']:.0f} s)",
            flush=True,
        )
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if auc >= es_best + es.min_delta:
            es_best, es_epoch = auc, epoch
        if es.enabled and should_stop(epoch, es_epoch, es.start_epoch, es.patience):
            stopped = epoch
            print(f"[train] early stop at epoch {epoch} (no improvement >= {es.min_delta} for {es.patience} epochs)")
            break
    if cfg.train.checkpoint == "best":
        model.load_state_dict(best_state)
    final_epoch = best_epoch if cfg.train.checkpoint == "best" else len(history)

    logits = {k: predict(model, ds_val[k], device=device) for k in ("val_a", "val_b")}
    win = predict(model, ds_val["val_a"], windowed=True, device=device)
    p_a = 1 / (1 + np.exp(-logits["val_a"]))
    patients = meta.loc[ids["val_a"], "patient_id"].to_numpy()
    point, lo, hi = bootstrap_ci(macro_auroc, y["val_a"], p_a, patients, n=BOOTSTRAP_N, seed=0)
    metrics = {
        "split": "val_a",
        "n": int(len(ids["val_a"])),
        "classes": classes,
        "checkpoint": cfg.train.checkpoint,
        "checkpoint_epoch": final_epoch,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "stopped_epoch": stopped if stopped < cfg.optim.epochs else None,
        "macro_auroc": point,
        "macro_auroc_ci95": [lo, hi],
        "ci_method": f"patient bootstrap, {BOOTSTRAP_N} resamples, seed 0",
        "per_class_auroc": dict(zip(classes, per_class_auroc(y["val_a"], p_a).tolist(), strict=True)),
        "macro_auprc": macro_auprc(y["val_a"], p_a),
        "fmax": fmax(y["val_a"], p_a),
        "windowed_macro_auroc": macro_auroc(y["val_a"], win),
    }
    metrics["single_pass_minus_windowed"] = metrics["macro_auroc"] - metrics["windowed_macro_auroc"]
    if cfg.data.shuffle_labels:  # P1.4: the label-randomisation model must fit its (shuffled) train labels
        ds_tr_eval = ECGDataset(ids["train"], y["train"], None, augment=None, record_transform=tfs["train"])
        p_tr = predict(model, ds_tr_eval, device=device)
        metrics["train_macro_auroc_shuffled_labels"] = macro_auroc(y["train"], p_tr)

    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(to_dict(cfg), f, sort_keys=False)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    shutil.copy(PROCESSED / "normalizer.json", out / "normalizer.json")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    (out / "metrics_val.json").write_text(json.dumps(metrics, indent=1) + "\n")
    for k in ("val_a", "val_b"):
        np.savez(out / f"preds_{k}.npz", logits=logits[k], ids=ids[k], y=y[k], classes=np.array(classes))
    run = {
        "run_id": run_id,
        "git_sha": sha,
        "dirty": dirty,
        "seed": seed,
        "config_name": cfg.name,
        "task": cfg.task,
        "arch": cfg.model.arch,
        "leads": list(leads) if leads else "all",
        "n_params": n_params,
        "n_train": int(len(ids["train"])),
        "limit_train": limit_train,
        "limit_eval": limit_eval,
        "host": platform.node(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "num_workers": cfg.train.num_workers,
        "torch": torch.__version__,
        "seconds_per_epoch_mean": float(np.mean([h["seconds"] for h in history])),
        "seconds_total": time.time() - started,
        "normalizer_fitted_on": normalizer.fitted_on,
        **device_info(device),
    }
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(f"[train] done {run_id}: val_a macro AUROC {point:.4f} [{lo:.4f}, {hi:.4f}] (epoch {final_epoch})")
    return {"dry_run": False, "run_id": run_id, "out_dir": str(out), **metrics}
