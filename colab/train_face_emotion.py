"""
Rebuild the InceptionResNetV1 (VGGFace2) emotion model chain v5 -> v6 -> v7
on Google Colab (or any single-GPU machine).

The original v5/v6/v7 weights were never committed (face_emotion.pth is
git-ignored), so this script re-runs the exact training recipes from
  v5_2026-04-18_22-30/INCEPTION_RESNET_V1.py
  v6_2026-04-19_00-12/INCEPTION_RESNET_V1.py
  v7_2026-04-30_20-28/INCEPTION_RESNET_V1.py
with the same hyperparameters, and adds what was missing for a cloud run:

  * every stage resumes from the previous stage's saved file and stops with an
    error if that file is missing (the originals silently trained from scratch)
  * a full checkpoint (model, EMA, optimiser, scheduler, early-stopping state,
    RNG) is written after every epoch, so a Colab disconnect only loses the
    current epoch: re-run the same command and it picks up where it stopped
  * each stage writes its own file (face_emotion_v5.pth, ..._v6.pth, ..._v7.pth)
    so nothing overwrites an earlier result
  * file paths are sorted and seeds are fixed, and the train/val/test split is
    saved to split.json on first run and reused by every later stage/session

Usage:
  python train_face_emotion.py --stage v5 --data-dir /content/dataset --out-dir /content/drive/MyDrive/face_emotion
  python train_face_emotion.py --stage v6 ...   (needs v5 output)
  python train_face_emotion.py --stage v7 ...   (needs v6 output)
  python train_face_emotion.py --stage all ...  (runs whatever is not done yet)
"""

import argparse, copy, datetime, itertools, json, os, random, shutil, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from facenet_pytorch import InceptionResnetV1
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from PIL import Image
from tqdm.auto import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Fixed settings (identical to the original scripts) ───────────────────────
CLASSES      = ["Happy", "Neutral", "Sad"]
IMG_SIZE     = 160
BATCH        = 64
MIXUP_ALPHA  = 0.2
CUTMIX_ALPHA = 1.0
EMA_DECAY    = 0.9995
MEAN = [0.5, 0.5, 0.5]
STD  = [0.5, 0.5, 0.5]
EXTS = (".jpg", ".jpeg", ".png")   # original used case-sensitive glob on these

# Per-stage recipes, copied from the v5 / v6 / v7 scripts.
#   unfreeze: "head" = backbone frozen, head trainable
#             int n  = only the last n parameterised modules trainable
#             "all"  = everything trainable
STAGES = {
    "v5": dict(
        resume_from=None, dropout=0.5, label_smoothing=0.1,
        cutmix=False, tta=False,
        phases=[
            dict(label="Head only",    lr=1e-3, epochs=15, patience=5,  unfreeze="head"),
            dict(label="Fine-tune 30", lr=1e-4, epochs=25, patience=8,  unfreeze=30),
            dict(label="Fine-tune 60", lr=1e-5, epochs=50, patience=12, unfreeze=60),
        ],
    ),
    "v6": dict(
        resume_from="v5", dropout=0.3, label_smoothing=0.05,
        cutmix=True, tta=True,
        phases=[dict(label="Continued fine-tuning (from v5)",
                     lr=5e-6, epochs=40, patience=15, unfreeze="all")],
    ),
    "v7": dict(
        resume_from="v6", dropout=0.3, label_smoothing=0.05,
        cutmix=True, tta=True,
        phases=[dict(label="Continued fine-tuning (from v6)",
                     lr=5e-6, epochs=40, patience=15, unfreeze="all")],
    ),
}
ORDER = ["v5", "v6", "v7"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP    = DEVICE.type == "cuda"


# ── Helpers ───────────────────────────────────────────────────────────────────
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state():
    return {
        "python": random.getstate(),
        "numpy":  np.random.get_state(),
        "torch":  torch.get_rng_state(),
        "cuda":   torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def atomic_save(obj, path):
    """Write to a temp file then rename, so a disconnect mid-write can't
    leave a corrupt checkpoint behind."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# Accepted folder names per class (compared lower-case)
CLASS_ALIASES = {
    "Happy":   {"happy", "happiness"},
    "Neutral": {"neutral", "neutrality"},
    "Sad":     {"sad", "sadness"},
}


def _norm(name):
    """'happy (RAFDB+BALANCED AFFECTNET+FER-2013)' -> 'happy'"""
    return name.split("(")[0].strip().lower()


def class_dirs(root, dirs):
    """Map each class to its sub-folder of root, or return None if any is missing."""
    found = {}
    for cls in CLASSES:
        match = [d for d in dirs if _norm(d) in CLASS_ALIASES[cls]]
        if not match:
            return None
        found[cls] = match[0]
    return found


def extract_nested_archives(data_dir):
    """Unzip any .zip found inside data_dir (datasets are sometimes zipped twice)."""
    import zipfile
    for _ in range(3):
        zips = [os.path.join(r, f) for r, _, fs in os.walk(data_dir)
                for f in fs if f.lower().endswith(".zip")]
        if not zips:
            return
        for z in zips:
            print(f"Extracting nested archive: {z}")
            with zipfile.ZipFile(z) as zf:
                zf.extractall(os.path.splitext(z)[0])
            os.remove(z)


def print_tree(data_dir, max_depth=4):
    import collections
    print(f"\nFolder layout of {data_dir}:")
    for root, dirs, files in os.walk(data_dir):
        depth = root[len(data_dir):].count(os.sep)
        if depth > max_depth:
            dirs[:] = []
            continue
        exts = collections.Counter(os.path.splitext(f)[1].lower() for f in files)
        print("  " * depth + (os.path.basename(root) or root) + "/",
              f"[{len(dirs)} folders, {len(files)} files {dict(exts.most_common(4))}]")
        if len(dirs) > 12:
            print("  " * (depth + 1) + f"... folders: {sorted(dirs)[:12]}")
            dirs[:] = sorted(dirs)[:3]


# ── Optional: Hugging Face sync + time limit (used on Kaggle) ────────────────
class HFSync:
    """Mirror out_dir to a private Hugging Face model repo, so a new Kaggle run
    can continue where the previous one stopped."""
    def __init__(self, repo_id, out_dir, minutes):
        from huggingface_hub import HfApi
        self.token = os.environ.get("HF_TOKEN")
        if not self.token:
            sys.exit("ERROR: --hf-repo needs an HF_TOKEN environment variable (a write token).")
        self.api, self.repo, self.out_dir = HfApi(token=self.token), repo_id, out_dir
        self.interval, self.last = minutes * 60, time.time()
        self.api.create_repo(repo_id, private=True, exist_ok=True)

    def pull(self):
        from huggingface_hub import snapshot_download
        print(f"Downloading saved progress from https://huggingface.co/{self.repo} ...", flush=True)
        snapshot_download(self.repo, local_dir=self.out_dir, token=self.token)

    def push(self, stage, force=False):
        if not force and time.time() - self.last < self.interval:
            return
        try:
            self.api.upload_folder(
                folder_path=self.out_dir, repo_id=self.repo,
                allow_patterns=["split.json", f"{stage}/*"], ignore_patterns=["*.tmp"],
                delete_patterns=[f"{stage}/*"],
                commit_message=f"{stage} progress {datetime.datetime.now():%Y-%m-%d %H:%M}")
            # keep only the latest version so old checkpoints don't pile up
            self.api.super_squash_history(self.repo)
            self.last = time.time()
            print(f"    progress uploaded to Hugging Face ({self.repo})", flush=True)
        except Exception as e:   # never let a sync problem stop training
            print(f"    WARNING: Hugging Face upload failed ({e}); will retry later", flush=True)


SYNC = None          # HFSync instance when --hf-repo is given
DEADLINE = None      # time.time() after which no new epoch is started
EPOCH_SECONDS = 0.0  # duration of the last epoch, to predict the next one


def out_of_time():
    return DEADLINE is not None and time.time() + EPOCH_SECONDS * 1.15 > DEADLINE


def write_progress(stage_dir, stage, cfg, phase_idx, epoch, done_hists, hist=None):
    """Small JSON next to the checkpoint so a notebook can show progress
    without loading the large checkpoint file."""
    phases = []
    for i, ph in enumerate(cfg["phases"]):
        if i < len(done_hists):
            h, status = done_hists[i], "done"
        elif i == phase_idx and hist is not None:
            h, status = hist, f"in progress (epoch {epoch} of {ph['epochs']} max)"
        else:
            h, status = None, "not started"
        phases.append({"phase": f"{i + 1}/{len(cfg['phases'])} {ph['label']}", "status": status,
                       "epochs_done": len(h["val_acc"]) if h else 0,
                       "best_val_acc": round(max(h["val_acc"]), 2) if h and h["val_acc"] else None})
    info = {"stage": stage, "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "phases": phases}
    with open(os.path.join(stage_dir, "progress.json"), "w") as f:
        json.dump(info, f, indent=2)


def find_class_root(data_dir):
    """Return the folder that directly contains the Happy/Neutral/Sad
    sub-folders (case-insensitive, common aliases), searching inside data_dir."""
    if not os.path.isdir(data_dir) or not os.listdir(data_dir):
        sys.exit(f"ERROR: {data_dir} is missing or empty. Re-run the download/unzip step.")
    extract_nested_archives(data_dir)
    roots = [root for root, dirs, _ in os.walk(data_dir) if class_dirs(root, dirs)]
    if not roots:
        print_tree(data_dir)
        sys.exit(f"\nERROR: no folder containing Happy/Neutral/Sad sub-folders found under "
                 f"{data_dir}. The folder layout is printed above.")
    if len(roots) > 1:
        print_tree(data_dir)
        sys.exit("ERROR: several folders contain Happy/Neutral/Sad sub-folders:\n  "
                 + "\n  ".join(roots) + "\nPass the one to use as --data-dir.")
    return roots[0]


def collect(class_root):
    mapping = class_dirs(class_root, os.listdir(class_root))
    paths, labels = [], []
    for idx, cls in enumerate(CLASSES):
        d = os.path.join(class_root, mapping[cls])
        files = sorted(f for f in os.listdir(d) if f.endswith(EXTS))
        paths.extend(os.path.relpath(os.path.join(d, f), class_root) for f in files)
        labels.extend([idx] * len(files))
        print(f"  {cls}: {len(files)}")
    return paths, labels


def load_or_make_split(class_root, out_dir, seed):
    """Same 81/9/10 stratified split as the originals, but on a sorted file
    list and saved to disk so v5/v6/v7 always use the same test set."""
    split_file = os.path.join(out_dir, "split.json")
    if os.path.exists(split_file):
        with open(split_file) as f:
            s = json.load(f)
        print(f"Using saved split: {split_file}")
    else:
        paths, labels = collect(class_root)
        tv_p, te_p, tv_y, te_y = train_test_split(
            paths, labels, test_size=0.1, random_state=seed, stratify=labels)
        tr_p, va_p, tr_y, va_y = train_test_split(
            tv_p, tv_y, test_size=0.1, random_state=seed, stratify=tv_y)
        s = {"classes": CLASSES, "seed": seed,
             "train": [tr_p, tr_y], "val": [va_p, va_y], "test": [te_p, te_y]}
        with open(split_file, "w") as f:
            json.dump(s, f)
        print(f"Saved split: {split_file}")
    missing = [p for p in s["test"][0][:50] if not os.path.exists(os.path.join(class_root, p))]
    if missing:
        sys.exit(f"ERROR: split.json lists files not found under {class_root}, "
                 f"e.g. {missing[0]}. Point --data-dir at the same dataset.")
    print(f"Split → train: {len(s['train'][0])}  val: {len(s['val'][0])}  "
          f"test: {len(s['test'][0])}")
    return s


class EmotionDataset(Dataset):
    def __init__(self, root, paths, labels, transform):
        self.root, self.paths, self.labels, self.transform = root, paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.root, self.paths[i])).convert("RGB")
        return self.transform(img), self.labels[i]


train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
    transforms.RandomGrayscale(p=0.1),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.alpha, self.gamma, self.label_smoothing = alpha, gamma, label_smoothing

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.alpha,
                             label_smoothing=self.label_smoothing, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class EMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.model = copy.deepcopy(model).eval()
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.lerp_(p.data, 1 - self.decay)
        for ema_b, b in zip(self.model.buffers(), model.buffers()):
            ema_b.copy_(b)


class FaceEmotionNet(nn.Module):
    """InceptionResNetV1 face backbone + lightweight emotion head."""
    def __init__(self, num_classes=3, dropout=0.5, pretrained="vggface2"):
        super().__init__()
        self.backbone = InceptionResnetV1(pretrained=pretrained, classify=False)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, num_classes))

    def forward(self, x):
        return self.head(self.backbone(x))


def set_trainable(model, unfreeze):
    if unfreeze == "all":
        for p in model.parameters():
            p.requires_grad = True
    elif unfreeze == "head":
        for p in model.backbone.parameters():
            p.requires_grad = False
        for p in model.head.parameters():
            p.requires_grad = True
    else:   # unfreeze_last_n from the original script
        for p in model.parameters():
            p.requires_grad = False
        mods = [m for m in model.modules() if list(m.parameters(recurse=False))]
        for m in mods[-unfreeze:]:
            for p in m.parameters(recurse=False):
                p.requires_grad = True


def make_scheduler(optimizer, lr, epochs, warmup_epochs=2):
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=lr / 100)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])


def apply_cutmix(imgs, labels):
    lam = np.random.beta(CUTMIX_ALPHA, CUTMIX_ALPHA)
    B, C, H, W = imgs.shape
    idx = torch.randperm(B, device=imgs.device)
    cut_h = int(H * np.sqrt(1.0 - lam))
    cut_w = int(W * np.sqrt(1.0 - lam))
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1, x2 = max(0, cx - cut_w // 2), min(W, cx + cut_w // 2)
    y1, y2 = max(0, cy - cut_h // 2), min(H, cy + cut_h // 2)
    imgs = imgs.clone()
    imgs[:, :, y1:y2, x1:x2] = imgs[idx, :, y1:y2, x1:x2]
    lam = 1.0 - (x2 - x1) * (y2 - y1) / (H * W)
    return imgs, labels, labels[idx], lam


def train_epoch(model, ema, loader, optimizer, scaler, criterion, use_cutmix, max_batches):
    model.train()
    total_loss = total_correct = total = 0
    n = min(len(loader), max_batches) if max_batches else len(loader)
    bar = tqdm(loader, total=n, desc="    train", leave=False, mininterval=5,
               file=sys.stdout, dynamic_ncols=True)
    for b, (imgs, labels) in enumerate(bar):
        if max_batches and b >= max_batches:
            break
        imgs, labels = imgs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        if use_cutmix and np.random.rand() < 0.5:
            imgs, labels_a, labels_b, lam = apply_cutmix(imgs, labels)
        else:
            lam = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)
            idx = torch.randperm(imgs.size(0), device=DEVICE)
            imgs = lam * imgs + (1 - lam) * imgs[idx]
            labels_a, labels_b = labels, labels[idx]

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=AMP):
            logits = model(imgs)
            loss = lam * criterion(logits, labels_a) + (1 - lam) * criterion(logits, labels_b)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)

        total_loss    += loss.item() * len(labels)
        total_correct += (logits.argmax(1) == labels_a).sum().item()
        total         += len(labels)
        if b % 20 == 0:
            bar.set_postfix(loss=f"{total_loss / total:.4f}")
    bar.close()
    return total_loss / total, total_correct / total * 100


@torch.no_grad()
def predict(model, loader, tta, max_batches=0):
    model.eval()
    all_logits, all_true = [], []
    n = min(len(loader), max_batches) if max_batches else len(loader)
    for b, (imgs, labels) in enumerate(tqdm(loader, total=n, desc="    eval ", leave=False,
                                            mininterval=5, file=sys.stdout,
                                            dynamic_ncols=True)):
        if max_batches and b >= max_batches:
            break
        imgs = imgs.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=AMP):
            logits = model(imgs)
            if tta:
                logits = (logits + model(torch.flip(imgs, dims=[3]))) * 0.5
        all_logits.append(logits.float().cpu())
        all_true.append(labels)
    return torch.cat(all_logits), torch.cat(all_true)


def eval_epoch(model, loader, criterion, tta, max_batches):
    logits, y = predict(model, loader, tta, max_batches)
    w = criterion.alpha.cpu() if criterion.alpha is not None else None
    ce = F.cross_entropy(logits, y, weight=w, label_smoothing=criterion.label_smoothing,
                         reduction="none")
    loss = ((1 - torch.exp(-ce)) ** criterion.gamma * ce).mean().item()
    acc = (logits.argmax(1) == y).float().mean().item() * 100
    return loss, acc


# ── Plots (same layout as the originals) ─────────────────────────────────────
def save_plots(stage_dir, history, cm, acc, timestamp):
    def _cm_ax(ax, cm, normalize, title):
        data = cm.astype("float") / cm.sum(axis=1, keepdims=True) if normalize else cm.copy()
        ax.imshow(data, interpolation="nearest", cmap=plt.cm.Blues)
        ax.set_title(title, fontsize=11)
        ticks = range(len(CLASSES))
        ax.set_xticks(ticks); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
        ax.set_yticks(ticks); ax.set_yticklabels(CLASSES)
        fmt, thresh = (".2f" if normalize else "d"), data.max() / 2.0
        for i, j in itertools.product(range(data.shape[0]), range(data.shape[1])):
            ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                    color="white" if data[i, j] > thresh else "black", fontsize=10)
        ax.set_ylabel("True label"); ax.set_xlabel("Predicted label")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"InceptionResNetV1 (VGGFace2) Confusion Matrix  |  Test acc: {acc:.2f}%",
                 fontsize=12)
    _cm_ax(a1, cm, False, "Raw counts")
    _cm_ax(a2, cm, True, "Normalised (recall per class)")
    plt.tight_layout()
    plt.savefig(os.path.join(stage_dir, "confusion_matrix_face_emotion.png"), dpi=150)
    plt.close(fig)

    n = len(history["train_loss"])
    epochs = list(range(1, n + 1))
    starts, labels = history["phase_starts"], history["phase_labels"]
    bounds = starts + [n]
    colors = ["#d0e8ff", "#d0ffd8", "#fff0d0"]
    fig, (al, aa) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"InceptionResNetV1 (VGGFace2) Training Curves  |  Test acc: {acc:.2f}%  "
                 f"|  {timestamp}", fontsize=11)
    for i, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        for ax in (al, aa):
            ax.axvspan(s + 0.5, e + 0.5, color=colors[i % 3], alpha=0.5)
            if i > 0:
                ax.axvline(s + 0.5, color="grey", linewidth=0.8, linestyle="--")
    al.plot(epochs, history["train_loss"], label="Train loss", color="steelblue")
    al.plot(epochs, history["val_loss"], label="Val loss", color="tomato")
    aa.plot(epochs, history["train_acc"], label="Train acc", color="steelblue")
    aa.plot(epochs, history["val_acc"], label="Val acc", color="tomato")
    for ax, t, yl in ((al, "Loss", "Loss"), (aa, "Accuracy", "Accuracy (%)")):
        ax.set_title(t); ax.set_xlabel("Epoch"); ax.set_ylabel(yl)
        ax.legend(); ax.grid(True, alpha=0.3)
    for i, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        for ax in (al, aa):
            ax.text((s + e) / 2 + 0.5, ax.get_ylim()[1], labels[i],
                    ha="center", va="top", fontsize=7.5, color="#444444")
    plt.tight_layout()
    plt.savefig(os.path.join(stage_dir, "training_curves_face_emotion.png"), dpi=150)
    plt.close(fig)


# ── One stage (v5, v6 or v7) ─────────────────────────────────────────────────
def final_weights(out_dir, stage):
    return os.path.join(out_dir, stage, f"face_emotion_{stage}.pth")


def run_stage(stage, args, split, class_root):
    cfg       = STAGES[stage]
    stage_dir = os.path.join(args.out_dir, stage)
    os.makedirs(stage_dir, exist_ok=True)
    final     = final_weights(args.out_dir, stage)
    ckpt_path = os.path.join(stage_dir, "resume_checkpoint.pt")

    if os.path.exists(final) and not args.force:
        print(f"\n[{stage}] already done: {final} (use --force to retrain)")
        return "done"

    print(f"\n{'=' * 70}\n[{stage}] starting on {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    seed_everything(args.seed + ORDER.index(stage))

    # Data
    tr_p, tr_y = split["train"]
    va_p, va_y = split["val"]
    te_p, te_y = split["test"]
    class_weights = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=np.array(tr_y))
    print(f"Class weights: { {c: round(float(w), 3) for c, w in zip(CLASSES, class_weights)} }")
    sampler_gen = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(
        torch.tensor([class_weights[l] for l in tr_y], dtype=torch.float32),
        num_samples=len(tr_y), replacement=True, generator=sampler_gen)
    dl = dict(batch_size=BATCH, num_workers=args.workers, pin_memory=AMP,
              persistent_workers=args.workers > 0)
    train_loader = DataLoader(EmotionDataset(class_root, tr_p, tr_y, train_tf), sampler=sampler, **dl)
    val_loader   = DataLoader(EmotionDataset(class_root, va_p, va_y, eval_tf), shuffle=False, **dl)
    test_loader  = DataLoader(EmotionDataset(class_root, te_p, te_y, eval_tf), shuffle=False, **dl)

    # Model (first run downloads the ~100 MB VGGFace2 weights)
    print("Building model (downloads VGGFace2 weights on first run)...", flush=True)
    model = FaceEmotionNet(len(CLASSES), dropout=cfg["dropout"],
                           pretrained=None if args.no_pretrained else "vggface2").to(DEVICE)
    if cfg["resume_from"]:
        src = final_weights(args.out_dir, cfg["resume_from"])
        if not os.path.exists(src):
            sys.exit(f"ERROR: {stage} continues from {cfg['resume_from']}, but {src} does not "
                     f"exist. Run --stage {cfg['resume_from']} first.")
        model.load_state_dict(torch.load(src, map_location=DEVICE))
        print(f"Loaded {cfg['resume_from']} weights from {src}")
    ema = EMA(model)

    criterion = FocalLoss(alpha=torch.tensor(class_weights, dtype=torch.float32).to(DEVICE),
                          gamma=2.0, label_smoothing=cfg["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)

    # Resume mid-stage if a checkpoint exists
    state = None
    if os.path.exists(ckpt_path) and not args.force:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        ema.model.load_state_dict(state["ema"])
        scaler.load_state_dict(state["scaler"])
        print(f"Resuming {stage}: phase {state['phase'] + 1}/{len(cfg['phases'])}, "
              f"after epoch {state['epoch']}")
    done_hists = state["done_hists"] if state else []

    global EPOCH_SECONDS
    for pi, ph in enumerate(cfg["phases"]):
        if state and pi < state["phase"]:
            continue
        if out_of_time():
            return "paused"
        set_trainable(model, ph["unfreeze"])
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                      lr=ph["lr"], weight_decay=1e-4)
        scheduler = make_scheduler(optimizer, ph["lr"], ph["epochs"])
        epochs = min(ph["epochs"], args.epochs_cap) if args.epochs_cap else ph["epochs"]
        best_val_loss, pat_count, best_state, best_ema = float("inf"), 0, None, None
        hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        start = 1
        if state and pi == state["phase"] and state["epoch"] > 0:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            best_val_loss, pat_count = state["best_val_loss"], state["pat_count"]
            best_state, best_ema, hist = state["best_state"], state["best_ema"], state["hist"]
            sampler_gen.set_state(state["sampler_rng"])
            set_rng_state(state["rng"])
            start = state["epoch"] + 1
        state = None

        print(f"\n[{stage}] Phase {pi + 1}/{len(cfg['phases'])}: {ph['label']}  "
              f"(lr={ph['lr']:g}, epochs={epochs}, patience={ph['patience']})")
        print(f"  {len(train_loader)} batches per epoch; the line for each epoch is "
              f"printed when it finishes.", flush=True)
        stopped = False
        for epoch in range(start, epochs + 1):
            if out_of_time():
                print("\n  Time limit reached: progress is saved. Run again to continue.")
                return "paused"
            t0 = time.time()
            tr_loss, tr_acc = train_epoch(model, ema, train_loader, optimizer, scaler,
                                          criterion, cfg["cutmix"], args.max_batches)
            va_loss, va_acc = eval_epoch(ema.model, val_loader, criterion, cfg["tta"],
                                         args.max_batches)
            scheduler.step()
            EPOCH_SECONDS = time.time() - t0
            for k, v in zip(hist, (tr_loss, tr_acc, va_loss, va_acc)):
                hist[k].append(v)
            print(f"  Epoch {epoch:>2}/{epochs}  train loss={tr_loss:.4f} acc={tr_acc:.1f}%  "
                  f"val loss={va_loss:.4f} acc={va_acc:.1f}%  "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
            if va_loss < best_val_loss:
                best_val_loss, pat_count = va_loss, 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_ema   = {k: v.cpu().clone() for k, v in ema.model.state_dict().items()}
            else:
                pat_count += 1
                if pat_count >= ph["patience"]:
                    print(f"  Early stopping at epoch {epoch}")
                    stopped = True
            if not stopped and epoch < epochs:
                atomic_save({
                    "stage": stage, "phase": pi, "epoch": epoch,
                    "model": model.state_dict(), "ema": ema.model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "best_val_loss": best_val_loss,
                    "pat_count": pat_count, "best_state": best_state, "best_ema": best_ema,
                    "hist": hist, "done_hists": done_hists,
                    "sampler_rng": sampler_gen.get_state(), "rng": rng_state(),
                }, ckpt_path)
                write_progress(stage_dir, stage, cfg, pi, epoch, done_hists, hist)
                print("    checkpoint saved", flush=True)
                if SYNC:
                    SYNC.push(stage)
            if stopped:
                break

        if best_state:
            model.load_state_dict(best_state)
        if best_ema:
            ema.model.load_state_dict(best_ema)
        done_hists.append({"label": ph["label"], **hist})
        # Phase finished: checkpoint at the start of the next phase
        atomic_save({"stage": stage, "phase": pi + 1, "epoch": 0,
                     "model": model.state_dict(), "ema": ema.model.state_dict(),
                     "scaler": scaler.state_dict(), "done_hists": done_hists}, ckpt_path)
        write_progress(stage_dir, stage, cfg, pi + 1, 0, done_hists)
        print(f"  Phase {pi + 1} finished; checkpoint saved", flush=True)
        if SYNC:
            SYNC.push(stage, force=True)

    # Test (EMA weights). v5 was evaluated without TTA, v6/v7 with TTA.
    logits, y = predict(ema.model, test_loader, cfg["tta"])
    preds, y = logits.argmax(1).numpy(), y.numpy()
    acc = (preds == y).mean() * 100
    other, _ = predict(ema.model, test_loader, not cfg["tta"])
    acc_other = (other.argmax(1).numpy() == y).mean() * 100
    print(f"\n[{stage}] Test accuracy (EMA, {'TTA' if cfg['tta'] else 'no TTA'}): {acc:.2f}%"
          f"   [{'no TTA' if cfg['tta'] else 'with TTA'}: {acc_other:.2f}%]")
    print(classification_report(y, preds, target_names=CLASSES, digits=4))

    torch.save(ema.model.state_dict(), final)
    print(f"Saved: {final}")

    merged = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    phase_starts, phase_labels = [], []
    for h in done_hists:
        phase_starts.append(len(merged["train_loss"]))
        phase_labels.append(h["label"])
        for k in merged:
            merged[k].extend(h[k])
    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    history = {"timestamp": timestamp, "stage": stage,
               "backbone": "InceptionResNetV1-VGGFace2", "img_size": IMG_SIZE,
               "classes": CLASSES, "phase_starts": phase_starts, "phase_labels": phase_labels,
               **merged, "test_acc": float(acc), "test_tta": cfg["tta"],
               "test_acc_other_mode": float(acc_other), "seed": args.seed}
    with open(os.path.join(stage_dir, "face_training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    save_plots(stage_dir, history, confusion_matrix(y, preds), acc, timestamp)
    os.remove(ckpt_path)
    if os.path.exists(os.path.join(stage_dir, "progress.json")):
        os.remove(os.path.join(stage_dir, "progress.json"))
    print(f"[{stage}] done. Outputs in {stage_dir}")
    if SYNC:
        SYNC.push(stage, force=True)
    return "done"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=ORDER + ["all"], default="all")
    ap.add_argument("--data-dir", required=True,
                    help="folder that contains (somewhere inside) Happy/ Neutral/ Sad/")
    ap.add_argument("--out-dir", required=True,
                    help="where weights/checkpoints go; use a Google Drive folder on Colab")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true",
                    help="retrain a stage even if its weights already exist")
    ap.add_argument("--time-limit-hours", type=float, default=0,
                    help="stop cleanly (progress saved) before this many hours; 0 = no limit")
    ap.add_argument("--hf-repo", default="",
                    help="private HF model repo to save/restore progress (needs HF_TOKEN)")
    ap.add_argument("--hf-sync-minutes", type=float, default=30,
                    help="upload progress to --hf-repo at most this often")
    # Testing aids only (keep at defaults for a real run)
    ap.add_argument("--epochs-cap", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--max-batches", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--no-pretrained", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    global SYNC, DEADLINE
    t_start = time.time()
    if args.time_limit_hours:
        # leave ~15 min for the final test evaluation, plots and upload
        DEADLINE = t_start + args.time_limit_hours * 3600 - 15 * 60
    os.makedirs(args.out_dir, exist_ok=True)
    if args.hf_repo:
        SYNC = HFSync(args.hf_repo, args.out_dir, args.hf_sync_minutes)
        SYNC.pull()
    class_root = find_class_root(args.data_dir)
    print(f"Dataset folder: {class_root}")
    split = load_or_make_split(class_root, args.out_dir, args.seed)

    stages = ORDER if args.stage == "all" else [args.stage]
    if SYNC and not SYNC.api.file_exists(SYNC.repo, "split.json"):
        SYNC.api.upload_file(path_or_fileobj=os.path.join(args.out_dir, "split.json"),
                             path_in_repo="split.json", repo_id=SYNC.repo)
    paused = False
    for st in stages:
        if run_stage(st, args, split, class_root) == "paused":
            paused = True
            if SYNC:
                SYNC.push(st, force=True)
            break

    print("\nSummary:")
    for st in ORDER:
        h = os.path.join(args.out_dir, st, "face_training_history.json")
        if os.path.exists(h):
            with open(h) as f:
                print(f"  {st}: {json.load(f)['test_acc']:.2f}%")
        else:
            print(f"  {st}: not finished")
    if paused:
        print("\nSTOPPED EARLY because of the time limit. All progress is saved: "
              "run again to continue.")


if __name__ == "__main__":
    main()
