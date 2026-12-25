import os
import sys
import random
from collections import defaultdict, Counter
from PIL import Image

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/mnt/c/RESEARCH PAPER/FL_DATA/RAW DATASET"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SAMPLE_PER_CLASS = 30  #  class     mode/size 

random.seed(42)


def inspect_dataset(ds_path):
    #  folder-   ,  class  
    classes = defaultdict(list)
    for dirpath, _, files in os.walk(ds_path):
        imgs = [f for f in files if os.path.splitext(f)[1].lower() in IMG_EXT]
        if imgs:
            rel = os.path.relpath(dirpath, ds_path)
            classes[rel] = [os.path.join(dirpath, f) for f in imgs]

    total = sum(len(v) for v in classes.values())
    print("=" * 70)
    print(f"DATASET: {os.path.basename(ds_path)}")
    print(f"Total images: {total} | Class folders: {len(classes)}")
    print("-" * 70)

    modes, exts, sizes, bad = Counter(), Counter(), Counter(), 0
    for cls in sorted(classes):
        paths = classes[cls]
        sample = random.sample(paths, min(SAMPLE_PER_CLASS, len(paths)))
        cls_modes = Counter()
        for p in sample:
            try:
                with Image.open(p) as im:
                    cls_modes[im.mode] += 1
                    modes[im.mode] += 1
                    sizes[im.size] += 1
            except Exception:
                bad += 1
        for p in paths:
            exts[os.path.splitext(p)[1].lower()] += 1
        print(f"{cls:50s} {len(paths):6d}  modes={dict(cls_modes)}")

    print("-" * 70)
    print("Modes (sampled):", dict(modes))
    print("Extensions:", dict(exts))
    print("Top sizes (sampled):", sizes.most_common(5), "| distinct:", len(sizes))
    print("Unreadable (sampled):", bad)


if __name__ == "__main__":
    if not os.path.isdir(ROOT):
        print("Path  :", ROOT)
        sys.exit(1)
    for name in sorted(os.listdir(ROOT)):
        p = os.path.join(ROOT, name)
        if os.path.isdir(p):
            inspect_dataset(p)
