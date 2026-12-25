import os
import shutil
import hashlib
from collections import defaultdict, Counter

RAW = "/mnt/c/RESEARCH PAPER/FL_DATA/RAW DATASET"
OUT = "/mnt/c/RESEARCH PAPER/FL_DATA/MERGED DATASET"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# merged class -> { dataset folder : [source class folders] }
# : v2 ,  v1,  GastroVision (duplicate    )
MAPPING = {
    "dyed-lifted-polyps": {
        "kvasir-dataset-v2": ["dyed-lifted-polyps"],
        "kvasir-dataset": ["dyed-lifted-polyps"],
        "Gastrovision": ["Dyed-lifted-polyps"],
    },
    "dyed-resection-margins": {
        "kvasir-dataset-v2": ["dyed-resection-margins"],
        "kvasir-dataset": ["dyed-resection-margins"],
        "Gastrovision": ["Dyed-resection-margins"],
    },
    "esophagitis": {
        "kvasir-dataset-v2": ["esophagitis"],
        "kvasir-dataset": ["esophagitis"],
        "Gastrovision": ["Esophagitis"],
    },
    "normal-cecum": {
        "kvasir-dataset-v2": ["normal-cecum"],
        "kvasir-dataset": ["normal-cecum"],
        "Gastrovision": ["Cecum"],
    },
    "normal-pylorus": {
        "kvasir-dataset-v2": ["normal-pylorus"],
        "kvasir-dataset": ["normal-pylorus"],
        "Gastrovision": ["Pylorus"],
    },
    "normal-z-line": {
        "kvasir-dataset-v2": ["normal-z-line"],
        "kvasir-dataset": ["normal-z-line"],
        "Gastrovision": ["Gastroesophageal_junction_normal z-line"],
    },
    "polyps": {
        "kvasir-dataset-v2": ["polyps"],
        "kvasir-dataset": ["polyps"],
        "Gastrovision": ["Colon polyps"],  # Gastric polyps    
    },
    "ulcerative-colitis": {
        "kvasir-dataset-v2": ["ulcerative-colitis"],
        "kvasir-dataset": ["ulcerative-colitis"],
        # GastroVision: "Mucosal inflammation large bowel"   
    },
}

PREFIX = {"kvasir-dataset-v2": "v2", "kvasir-dataset": "v1", "Gastrovision": "gv"}
ORDER = ["kvasir-dataset-v2", "kvasir-dataset", "Gastrovision"]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if os.path.exists(OUT):
        print("OUT folder   , delete/rename   :", OUT)
        return

    seen = {}  # hash -> (merged class, source) ;  class  duplicate 
    copied = defaultdict(Counter)  # class -> source -> count
    dup = Counter()  # source -> duplicate count
    cross_class = 0

    for cls, srcs in MAPPING.items():
        os.makedirs(os.path.join(OUT, cls), exist_ok=True)
        for ds in ORDER:
            for sc in srcs.get(ds, []):
                folder = os.path.join(RAW, ds, sc)
                if not os.path.isdir(folder):
                    print(" :", folder)
                    continue
                for fn in sorted(os.listdir(folder)):
                    if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                        continue
                    src = os.path.join(folder, fn)
                    h = md5(src)
                    if h in seen:
                        dup[ds] += 1
                        if seen[h][0] != cls:
                            cross_class += 1
                        continue
                    seen[h] = (cls, ds)
                    dst = os.path.join(OUT, cls, f"{PREFIX[ds]}_{fn}")
                    shutil.copyfile(src, dst)
                    copied[cls][ds] += 1

    print("=" * 60)
    print(f"{'class':25s} {'v2':>6s} {'v1':>6s} {'gv':>6s} {'total':>7s}")
    grand = 0
    for cls in MAPPING:
        c = copied[cls]
        t = sum(c.values())
        grand += t
        print(f"{cls:25s} {c['kvasir-dataset-v2']:6d} {c['kvasir-dataset']:6d} {c['Gastrovision']:6d} {t:7d}")
    print("-" * 60)
    print("Grand total:", grand)
    print("Duplicate   (source ):", dict(dup))
    print("   class-  duplicate:", cross_class)
    print("Output:", OUT)


if __name__ == "__main__":
    main()
