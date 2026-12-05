"""
cifar_utils.py - shared engine for the PUSL3123 Assessment 1 notebooks.

Exercise-specific content (model classes, experiment design, analysis and plots)
lives in the notebooks. This module holds only the parts that must be IDENTICAL
across exercises so that comparisons are fair:

    * configuration and determinism      (Config, make_config, seed_everything)
    * dataset preparation                (load_cifar10, Data)
    * training-time augmentation         (GPUAugment)
    * training / evaluation engine       (train_run, evaluate, run_group)
    * model utilities                    (init_weights, count_params, count_macs, param_breakdown)
    * statistics and plotting helpers    (mean_std_ci, paired_diff, summary_table, curve_band, ...)

Design decisions (explained for the marker):
    * The normalised CIFAR-10 tensors are cached on the GPU and batches are formed
      by indexing, so an epoch costs a fraction of the CPU DataLoader pipeline.
    * Augmentation is applied to each batch on the GPU with one affine warp
      (flip + translation + rotation), so it is cheap and reproducible.
    * Each run is cached to outputs/runs/*.json, so an interrupted Colab session
      resumes without repeating finished runs.
    * Selection of the checkpoint uses VALIDATION loss only; the test set is
      evaluated once per run, after selection, and is never used for tuning.

Sources: PyTorch documentation (torch.nn, torch.optim, torch.nn.functional.affine_grid /
grid_sample, torch.use_deterministic_algorithms); He et al. (2015) for Kaiming
initialisation; Kingma and Ba (2015) for Adam; Student's t critical values from
standard statistical tables. Written with AI assistance and reviewed by the group.
"""
import os
# Must be set before CUDA is initialised for deterministic cuBLAS (PyTorch reproducibility notes).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import math
import random
import re
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MEAN = (0.4914, 0.4822, 0.4465)   # widely used CIFAR-10 training-set channel means
STD = (0.2470, 0.2435, 0.2616)    # ... and standard deviations


# ----------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------
@dataclass
class Config:
    split_seed: int = 42            # fixes the train/validation split for EVERY experiment
    val_size: int = 5000            # 45,000 train / 5,000 validation
    batch_size: int = 128
    epochs: int = 25
    lr: float = 1e-3                # Adam learning rate
    seeds: tuple = (42, 43, 44, 45, 46)   # training seeds (initialisation + batch order + augmentation)
    extra_seeds: tuple = (42, 43, 44)     # cheaper seed set for ablations / sensitivity runs
    root: str = "./data"
    out_dir: str = "outputs"
    smoke: bool = False             # tiny, fast configuration used only to test that code runs


def make_config():
    """Return the experiment configuration. Set environment variable CIFAR_SMOKE=1 for a quick
    code-path test (2 epochs, small subsets, 2 seeds) that writes to outputs_smoke/."""
    cfg = Config()
    if os.environ.get("CIFAR_SMOKE") == "1":
        cfg.smoke, cfg.epochs = True, 2
        cfg.seeds, cfg.extra_seeds = (42, 43), (42,)
        cfg.out_dir = "outputs_smoke"
    os.makedirs(os.path.join(cfg.out_dir, "runs"), exist_ok=True)
    return cfg


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    """Seed every random number generator and request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)  # warn (not crash) if an op has no deterministic version


# ----------------------------------------------------------------------------------------
# Dataset preparation
# ----------------------------------------------------------------------------------------
@dataclass
class Data:
    xtr: torch.Tensor
    ytr: torch.Tensor
    xva: torch.Tensor
    yva: torch.Tensor
    xte: torch.Tensor
    yte: torch.Tensor
    device: torch.device


def _load_arrays(cfg):
    """Return raw uint8 images (N,32,32,3) and labels for the standard CIFAR-10 train/test partitions."""
    if os.environ.get("CIFAR_FAKE") == "1":           # offline unit-test path only (random data)
        rng = np.random.RandomState(0)
        mk = lambda n: (rng.randint(0, 256, (n, 32, 32, 3), dtype=np.uint8), rng.randint(0, 10, n))
        (xa, ya), (xb, yb) = mk(50000), mk(10000)
        return xa, ya, xb, yb
    from torchvision import datasets
    last_error = None
    for attempt in range(3):                           # downloads on shared hosts occasionally fail
        try:
            tr = datasets.CIFAR10(cfg.root, train=True, download=True)
            te = datasets.CIFAR10(cfg.root, train=False, download=True)
            return tr.data, np.array(tr.targets), te.data, np.array(te.targets)
        except Exception as exc:                        # noqa: BLE001 - re-raised below with context
            last_error = exc
            time.sleep(3)
    raise RuntimeError("CIFAR-10 could not be downloaded/loaded. Check the internet connection or place the "
                       f"extracted 'cifar-10-batches-py' folder inside {cfg.root!r}.") from last_error


def _to_tensor(images_u8, device):
    """uint8 (N,32,32,3) -> normalised float32 (N,3,32,32) on `device`."""
    x = torch.from_numpy(np.ascontiguousarray(images_u8)).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous()


def load_cifar10(cfg, device=None):
    """Load the standard 50,000/10,000 partitions, carve a fixed validation split out of the
    TRAINING partition and cache everything (normalised) on the device.
    The original test partition is never used for training, tuning or model selection."""
    device = device or get_device()
    x_all, y_all, x_te, y_te = _load_arrays(cfg)
    assert len(x_all) == 50000 and len(x_te) == 10000, "unexpected CIFAR-10 partition sizes"

    perm = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(cfg.split_seed)).numpy()
    va_idx, tr_idx = perm[:cfg.val_size], perm[cfg.val_size:]
    assert len(set(tr_idx) & set(va_idx)) == 0 and len(tr_idx) == 50000 - cfg.val_size

    if cfg.smoke:                                       # tiny subsets: code-path test only
        tr_idx, va_idx, te_sel = tr_idx[:4000], va_idx[:1000], np.arange(1000)
    else:
        te_sel = np.arange(len(x_te))

    lab = lambda a: torch.from_numpy(np.asarray(a)).long().to(device)
    data = Data(_to_tensor(x_all[tr_idx], device), lab(y_all[tr_idx]),
                _to_tensor(x_all[va_idx], device), lab(y_all[va_idx]),
                _to_tensor(x_te[te_sel], device), lab(y_te[te_sel]), device)
    return data


def class_counts(y):
    return torch.bincount(y.cpu(), minlength=10).tolist()


def denormalise(x):
    """Undo the channel normalisation for display (x: (...,3,H,W))."""
    mean = torch.tensor(MEAN, device=x.device).view(3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)


# ----------------------------------------------------------------------------------------
# Training-time augmentation (applied to training batches only)
# ----------------------------------------------------------------------------------------
class GPUAugment:
    """Random horizontal flip + integer-pixel translation + small rotation, as ONE affine warp per image.

    flip      : bool, flip with probability 0.5
    max_shift : maximum translation in pixels (uniform integer in [-s, s] for x and y)
    max_rot   : maximum rotation in degrees (uniform in [-r, r])
    Regions uncovered by the warp are filled with 0, i.e. the dataset mean colour after normalisation.
    Each component can be switched off for the ablation study (flip=False, max_shift=0, max_rot=0).
    """
    def __init__(self, flip=True, max_shift=4, max_rot=10.0, seed=0, device="cpu"):
        self.flip, self.max_shift, self.max_rot = flip, int(max_shift), float(max_rot)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(seed))

    def __call__(self, x):
        b, _, h, w = x.shape
        dev = x.device
        u = lambda: torch.rand(b, device=dev, generator=self.gen)
        ang = (u() * 2 - 1) * math.radians(self.max_rot)
        sx = 1.0 - 2.0 * (u() < 0.5).float() if self.flip else torch.ones(b, device=dev)
        if self.max_shift > 0:
            tx = torch.randint(-self.max_shift, self.max_shift + 1, (b,), device=dev, generator=self.gen).float() * 2.0 / w
            ty = torch.randint(-self.max_shift, self.max_shift + 1, (b,), device=dev, generator=self.gen).float() * 2.0 / h
        else:
            tx = ty = torch.zeros(b, device=dev)
        cos, sin = torch.cos(ang), torch.sin(ang)
        theta = torch.zeros(b, 2, 3, device=dev)           # maps output coords -> input coords
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos * sx, -sin, tx
        theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin * sx, cos, ty
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


# ----------------------------------------------------------------------------------------
# Model utilities
# ----------------------------------------------------------------------------------------
def init_weights(model):
    """Kaiming-normal weights (suited to ReLU; He et al., 2015) and zero biases for every Conv2d/Linear."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(model, input_shape=(1, 3, 32, 32)):
    """Multiply-accumulate operations for one forward pass of one image (Conv2d and Linear layers)."""
    total, hooks = [0], []
    def conv_hook(m, _i, o):
        total[0] += o[0].numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    def lin_hook(m, _i, _o):
        total[0] += m.in_features * m.out_features
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape, device=dev))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return total[0]


def param_breakdown(model):
    """List of (layer name, parameter count) for layers that own weights."""
    rows = []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            rows.append((name, sum(p.numel() for p in m.parameters())))
    return rows


# ----------------------------------------------------------------------------------------
# Training and evaluation engine
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, x, y, batch=2000):
    """Mean loss, accuracy and predictions in evaluation mode (dropout off)."""
    model.eval()
    loss_sum = torch.zeros((), device=x.device)
    correct = torch.zeros((), device=x.device, dtype=torch.long)
    preds = []
    for i in range(0, len(x), batch):
        out = model(x[i:i + batch])
        loss_sum += F.cross_entropy(out, y[i:i + batch], reduction="sum")
        p = out.argmax(1)
        correct += (p == y[i:i + batch]).sum()
        preds.append(p)
    n = len(x)
    return loss_sum.item() / n, correct.item() / n, torch.cat(preds)


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def run_path(cfg, name, seed, ext="json"):
    return os.path.join(cfg.out_dir, "runs", f"{_safe(name)}__seed{seed}.{ext}")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def train_run(name, model_fn, data, cfg, seed, aug_kwargs=None, evaluate_test=True, save_weights=False):
    """Train ONE model with ONE seed and return a result dictionary (also cached as JSON).

    The checkpoint with the lowest validation loss is restored, then evaluated once on the clean
    training set, the validation set and (if evaluate_test) the test set.
    history[...] holds per-epoch values:
        train_loss/train_acc : running averages over the epoch in training mode (with dropout and
                               augmentation if enabled) - i.e. what the optimiser sees
        clean_train_loss/acc : full pass over the un-augmented training set in evaluation mode
        val_loss/val_acc     : validation set, evaluation mode
    """
    path, wpath = run_path(cfg, name, seed), run_path(cfg, name, seed, "pt")
    if os.path.isfile(path) and (not save_weights or os.path.isfile(wpath)):
        with open(path) as f:
            return json.load(f)                         # resume: finished runs are never repeated

    dev = data.device
    seed_everything(seed)
    model = model_fn().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    augment = GPUAugment(**aug_kwargs, seed=seed, device=dev) if aug_kwargs else None
    n = len(data.xtr)
    keys = ("train_loss", "train_acc", "clean_train_loss", "clean_train_acc", "val_loss", "val_acc", "epoch_time")
    hist = {k: [] for k in keys}
    best = {"val_loss": float("inf"), "epoch": 0, "state": None}
    t_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        _sync(dev)
        t0 = time.time()
        model.train()
        order = torch.randperm(n, device=dev, generator=gen)
        loss_sum = torch.zeros((), device=dev)
        correct = torch.zeros((), device=dev, dtype=torch.long)
        for i in range(0, n, cfg.batch_size):
            idx = order[i:i + cfg.batch_size]
            xb, yb = data.xtr[idx], data.ytr[idx]
            if augment is not None:
                xb = augment(xb)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(idx)       # accumulate on-device: no per-batch GPU sync
            correct += (out.argmax(1) == yb).sum()
        ctl, cta, _ = evaluate(model, data.xtr, data.ytr)
        vl, va, _ = evaluate(model, data.xva, data.yva)
        _sync(dev)
        row = (loss_sum.item() / n, correct.item() / n, ctl, cta, vl, va, time.time() - t0)
        for k, v in zip(keys, row):
            hist[k].append(v)
        if vl < best["val_loss"]:                      # model selection on VALIDATION loss only
            best.update(val_loss=vl, epoch=epoch, state={k: v.detach().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best["state"])
    tr_l, tr_a, _ = evaluate(model, data.xtr, data.ytr)
    va_l, va_a, _ = evaluate(model, data.xva, data.yva)
    result = {"name": name, "seed": seed, "epochs": cfg.epochs, "best_epoch": best["epoch"],
              "params": count_params(model), "macs": count_macs(model),
              "aug": aug_kwargs, "train": {"loss": tr_l, "acc": tr_a}, "val": {"loss": va_l, "acc": va_a},
              "test": None, "gap": None, "confusion": None, "history": hist,
              "epoch_time_mean": float(np.mean(hist["epoch_time"])), "time_s": time.time() - t_start}
    if evaluate_test:                                   # touched exactly once, after checkpoint selection
        te_l, te_a, pred = evaluate(model, data.xte, data.yte)
        conf = torch.bincount(data.yte * 10 + pred, minlength=100).view(10, 10).tolist()
        result.update(test={"loss": te_l, "acc": te_a}, gap=tr_a - te_a, confusion=conf)
    with open(path, "w") as f:
        json.dump(result, f)
    if save_weights:
        torch.save(best["state"], wpath)
    return result


def run_group(label, model_fn, data, cfg, seeds=None, **kwargs):
    """Train one configuration over several seeds and print a one-line summary per run."""
    seeds = cfg.seeds if seeds is None else seeds
    runs = []
    for k, s in enumerate(seeds):
        kw = dict(kwargs)
        kw["save_weights"] = bool(kw.get("save_weights", False)) and k == 0    # keep weights for the first seed only
        r = train_run(label, model_fn, data, cfg, s, **kw)
        runs.append(r)
        te = f"test {r['test']['acc']:.4f}" if r["test"] else "test n/a"
        print(f"{label:<34} seed {s} | best epoch {r['best_epoch']:>2} | val {r['val']['acc']:.4f} | {te} | {r['time_s']:.0f}s")
    return runs


def load_weights(cfg, name, seed, model_fn, device):
    model = model_fn().to(device)
    model.load_state_dict(torch.load(run_path(cfg, name, seed, "pt"), map_location=device))
    return model.eval()


# ----------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def get(run, path):
    """Fetch a nested value with a dotted path, e.g. get(run, 'test.acc')."""
    v = run
    for part in path.split("."):
        v = v[part]
    return v


def mean_std_ci(values):
    """Mean, sample standard deviation and 95% confidence half-width (Student's t)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        return float(v.mean()), 0.0, float("nan")
    s = float(v.std(ddof=1))
    return float(v.mean()), s, _T975.get(n - 1, 1.96) * s / math.sqrt(n)


def paired_diff(runs_a, runs_b, path):
    """Paired (same-seed) difference a - b: mean, std and 95% CI half-width."""
    by_seed = {r["seed"]: r for r in runs_b}
    d = [get(a, path) - get(by_seed[a["seed"]], path) for a in runs_a if a["seed"] in by_seed]
    return mean_std_ci(d)


def fmt(values, scale=1.0, digits=2):
    m, s, _ = mean_std_ci(np.asarray(values) * scale)
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def summary_table(groups, columns):
    """groups: {label: [runs]}; columns: [(header, dotted_path, scale, digits)] -> pandas DataFrame of mean ± std."""
    import pandas as pd
    rows = {}
    for label, runs in groups.items():
        rows[label] = {h: fmt([get(r, p) for r in runs], sc, dg) for h, p, sc, dg in columns}
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------------------
def set_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "axes.titlesize": 10, "legend.frameon": False})


def curve_band(ax, runs, key, label, color=None, ls="-"):
    """Plot the across-seed mean of a history curve with a ±1 std band."""
    arr = np.array([r["history"][key] for r in runs])
    x = np.arange(1, arr.shape[1] + 1)
    m, s = arr.mean(0), arr.std(0, ddof=1) if len(arr) > 1 else np.zeros(arr.shape[1])
    line, = ax.plot(x, m, ls=ls, color=color, label=label)
    ax.fill_between(x, m - s, m + s, color=line.get_color(), alpha=0.15, linewidth=0)
    return line


def per_class_accuracy(confusion):
    c = np.asarray(confusion, dtype=float)
    return np.diag(c) / c.sum(1)


def mean_confusion(runs):
    return np.mean([np.asarray(r["confusion"], dtype=float) for r in runs], axis=0)


def aggregate(runs, paths):
    """Across-seed mean / std / 95% CI (and raw values) for each dotted path; paths a run lacks are skipped."""
    out = {}
    for p in paths:
        try:
            vals = [get(r, p) for r in runs]
        except (TypeError, KeyError):
            continue
        m, s, ci = mean_std_ci(vals)
        out[p] = {"mean": m, "std": s, "ci95": None if math.isnan(ci) else ci, "values": vals}
    return out


AGG_PATHS = ["train.acc", "val.acc", "test.acc", "train.loss", "val.loss", "test.loss", "gap",
             "best_epoch", "params", "macs", "epoch_time_mean"]


def save_json(obj, cfg, filename):
    path = os.path.join(cfg.out_dir, filename)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    return path
