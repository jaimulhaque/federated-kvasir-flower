import csv
import glob
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROUNDS = sys.argv[1] if len(sys.argv) > 1 else "10"
EPOCHS = sys.argv[2] if len(sys.argv) > 2 else "2"
FED = f"fedavg_{ROUNDS}r_{EPOCHS}e"
SCO = f"scoring_{ROUNDS}r_{EPOCHS}e"
TARGET = 0.90


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def col(rows, k):
    return [float(r[k]) for r in rows]


def train_time(tag):
    total = 0
    for p in glob.glob(f"logs/{tag}_client*.log"):
        for line in open(p):
            m = re.search(r"fit:.*\((\d+)s\)", line)
            if m:
                total += int(m.group(1))
    return total


def first_round(rows, target):
    for r in rows:
        if float(r["test_acc"]) >= target:
            return int(r["round"])
    return None


fed = read_csv(f"results_{FED}.csv")
sco = read_csv(f"results_{SCO}.csv")
sel = read_csv(f"selection_{SCO}.csv")

print(f"{'metric':32s}{'FedAvg':>12s}{'Scoring':>12s}")
for name, f_, s_ in [
    ("final test accuracy", fed[-1]["test_acc"], sco[-1]["test_acc"]),
    ("final test loss", fed[-1]["test_loss"], sco[-1]["test_loss"]),
    ("final test ECE", fed[-1]["test_ece"], sco[-1]["test_ece"]),
    ("best test accuracy", max(col(fed, "test_acc")), max(col(sco, "test_acc"))),
]:
    print(f"{name:32s}{float(f_):12.4f}{float(s_):12.4f}")
print(f"{'rounds to ' + str(int(TARGET * 100)) + '% test acc':32s}"
      f"{str(first_round(fed, TARGET)):>12s}{str(first_round(sco, TARGET)):>12s}")
print(f"{'total client train time (s)':32s}{train_time(FED):12d}{train_time(SCO):12d}")

counts = {}
for r in sel:
    for c in r["trained"].split("|"):
        counts[c] = counts.get(c, 0) + 1
print("\nScoring: client wise rounds trained:", dict(sorted(counts.items())))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
rf, rs = col(fed, "round"), col(sco, "round")
ax[0].plot(rf, col(fed, "test_acc"), marker="o", label="FedAvg")
ax[0].plot(rs, col(sco, "test_acc"), marker="s", label="Dynamic Scoring")
ax[0].set_title("Test accuracy"); ax[0].set_xlabel("round"); ax[0].legend()
ax[1].plot(rf, col(fed, "test_ece"), marker="o", label="FedAvg")
ax[1].plot(rs, col(sco, "test_ece"), marker="s", label="Dynamic Scoring")
ax[1].set_title("Test ECE"); ax[1].set_xlabel("round"); ax[1].legend()
ks = sorted(counts)
ax[2].bar([f"client {k}" for k in ks], [counts[k] for k in ks])
ax[2].set_title("Scoring: rounds trained per client")
plt.tight_layout()
plt.savefig("comparison.png", dpi=150)
print("\nSaved comparison.png")
