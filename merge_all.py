import os
import random
import shutil
import hashlib
from collections import defaultdict, Counter

RAW = "/mnt/c/RESEARCH PAPER/FL_DATA/RAW DATASET"
OUT = "/mnt/c/RESEARCH PAPER/FL_DATA/MERGED DATASET"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
CAPSULE_CAP = 1500  #  class- Capsule    
random.seed(42)

V2, V1, GV, KC = "kvasir-dataset-v2", "kvasir-dataset", "Gastrovision", "kvasir-capsule-labeled-images"
CAP = "labelled_images"

MAPPING = {
    "dyed-lifted-polyps": {V2: ["dyed-lifted-polyps"], V1: ["dyed-lifted-polyps"], GV: ["Dyed-lifted-polyps"]},
    "dyed-resection-margins": {V2: ["dyed-resection-margins"], V1: ["dyed-resection-margins"], GV: ["Dyed-resection-margins"]},
    "esophagitis": {V2: ["esophagitis"], V1: ["esophagitis"], GV: ["Esophagitis"]},
    "normal-cecum": {V2: ["normal-cecum"], V1: ["normal-cecum"], GV: ["Cecum"]},
    "normal-pylorus": {V2: ["normal-pylorus"], V1: ["normal-pylorus"], GV: ["Pylorus"],
                       KC: [f"{CAP}/pylorus/Pylorus"]},
    "normal-z-line": {V2: ["normal-z-line"], V1: ["normal-z-line"], GV: ["Gastroesophageal_junction_normal z-line"]},
    "polyps": {V2: ["polyps"], V1: ["polyps"], GV: ["Colon polyps"], KC: [f"{CAP}/polyp/Polyp"]},
    "ulcerative-colitis": {V2: ["ulcerative-colitis"], V1: ["ulcerative-colitis"]},
    "ileocecal-valve": {GV: ["Ileocecal valve"], KC: [f"{CAP}/ileocecal_valve/Ileocecal valve"]},
    "angiectasia": {GV: ["Angiectasia"], KC: [f"{CAP}/angiectasia/Angiectasia"]},
    "erythema": {GV: ["Erythema"], KC: [f"{CAP}/erythema/Erythema"]},
    "ulcer": {GV: ["Ulcer"], KC: [f"{CAP}/ulcer/Ulcer"]},
}

PREFIX = {V2: "v2", V1: "v1", GV: "gv", KC: "kc"}
ORDER = [V2, V1, GV, KC]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if os.path.exists(OUT):
        print("OUT folder   ,   : rm -rf \"MERGED DATASET\"")
        return

    seen = {}
    copied = defaultdict(Counter)
    dup = Counter()

    for cls, srcs in MAPPING.items():
        os.makedirs(os.path.join(OUT, cls), exist_ok=True)
        for ds in ORDER:
            files = []
            for sc in srcs.get(ds, []):
                folder = os.path.join(RAW, ds, sc)
                if not os.path.isdir(folder):
                    print(" :", folder)
                    continue
                for fn in sorted(os.listdir(folder)):
                    if os.path.splitext(fn)[1].lower() in IMG_EXT:
                        files.append(os.path.join(folder, fn))
            if ds == KC and len(files) > CAPSULE_CAP:
                files = sorted(random.sample(files, CAPSULE_CAP))
            for src in files:
                h = md5(src)
                if h in seen:
                    dup[ds] += 1
                    continue
                seen[h] = cls
                dst = os.path.join(OUT, cls, f"{PREFIX[ds]}_{os.path.basename(src)}")
                shutil.copyfile(src, dst)
                copied[cls][ds] += 1

    print("=" * 66)
    print(f"{'class':24s} {'v2':>6s} {'v1':>5s} {'gv':>6s} {'kc':>6s} {'total':>7s}")
    grand = 0
    for cls in MAPPING:
        c = copied[cls]
        t = sum(c.values())
        grand += t
        print(f"{cls:24s} {c[V2]:6d} {c[V1]:5d} {c[GV]:6d} {c[KC]:6d} {t:7d}")
    print("-" * 66)
    print("Grand total:", grand)
    print("Duplicate  :", dict(dup))
    print("Output:", OUT)


if __name__ == "__main__":
    main()
