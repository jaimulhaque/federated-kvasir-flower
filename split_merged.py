import random
import shutil
from pathlib import Path

import numpy as np

# ====== CONFIG ======
RAW_DIR = Path("/mnt/c/RESEARCH PAPER/FL_DATA/MERGED DATASET")
OUT_DIR = Path("/mnt/c/RESEARCH PAPER/FL_DATA/clients_merged_10")
NUM_CLIENTS = 10
DIRICHLET_ALPHA = 0.5        # choto = beshi non-IID, None = IID (soman bhag)
MIN_PER_CLIENT_CLASS = 20    # prottek client prottek class-e komporkhe eto ta chobi
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15   # baki 0.15 = test
SKIP_PREFIX = ("kc_",)       # Capsule-er chobi bad
SEED = 42
# ====================

random.seed(SEED)
rng = np.random.default_rng(SEED)

if OUT_DIR.exists():
    raise SystemExit(f"{OUT_DIR} age theke ache. Muche abar chalan: rm -rf \"{OUT_DIR}\"")


def partition_counts(n):
    """ek class-er n ta chobi client-der moddhe kotota kore jabe."""
    if DIRICHLET_ALPHA is None:
        counts = [n // NUM_CLIENTS] * NUM_CLIENTS
        for i in range(n % NUM_CLIENTS):
            counts[i] += 1
        return counts
    p = rng.dirichlet([DIRICHLET_ALPHA] * NUM_CLIENTS)
    counts = np.floor(p * n).astype(int)
    counts[int(np.argmax(p))] += n - counts.sum()
    for i in range(NUM_CLIENTS):
        while counts[i] < MIN_PER_CLIENT_CLASS:
            j = int(np.argmax(counts))
            counts[j] -= 1
            counts[i] += 1
    return counts.tolist()


classes = sorted(d.name for d in RAW_DIR.iterdir() if d.is_dir())
print("Classes:", classes)

table = {cls: [0] * NUM_CLIENTS for cls in classes}
totals = {c: {s: 0 for s in ("train", "val", "test")} for c in range(1, NUM_CLIENTS + 1)}

for cls in classes:
    files = sorted(p for p in (RAW_DIR / cls).iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                   and not p.name.startswith(SKIP_PREFIX))
    random.shuffle(files)
    counts = partition_counts(len(files))

    start = 0
    for i in range(NUM_CLIENTS):
        cid = i + 1
        chunk = files[start:start + counts[i]]
        start += counts[i]
        n_train = int(len(chunk) * TRAIN_FRAC)
        n_val = int(len(chunk) * VAL_FRAC)
        splits = {
            "train": chunk[:n_train],
            "val": chunk[n_train:n_train + n_val],
            "test": chunk[n_train + n_val:],
        }
        for split, items in splits.items():
            dest = OUT_DIR / f"client_{cid}" / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for f in items:
                shutil.copyfile(f, dest / f.name)
            totals[cid][split] += len(items)
        table[cls][i] = len(chunk)

print("\nClass x Client (chobir songkha):")
print(f"{'class':26s}" + "".join(f"{'c' + str(i + 1):>8s}" for i in range(NUM_CLIENTS)))
for cls in classes:
    print(f"{cls:26s}" + "".join(f"{v:8d}" for v in table[cls]))

print("\nPer-client totals:")
for cid, c in totals.items():
    print(f"client_{cid}: train={c['train']} val={c['val']} test={c['test']} "
          f"total={sum(c.values())}")
