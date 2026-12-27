"""Single-process FL: 10 clients train one after another, same strategies as server.py."""
import argparse
import csv
import os
import random
import time
from types import SimpleNamespace as NS

ap = argparse.ArgumentParser()
ap.add_argument("--strategy", choices=["fedavg", "scoring"], required=True)
ap.add_argument("--rounds", type=int, default=10)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--clients", type=int, default=10)
ap.add_argument("--topk", type=int, default=5)
ap.add_argument("--explore_every", type=int, default=3)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

# common.py reads this at import time, so set it first
os.environ.setdefault(
    "FL_DATA_ROOT", os.path.expanduser(f"~/FL_DATA/clients_merged_{args.clients}"))

import numpy as np
import torch
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

import server as S
from common import (build_model, evaluate_model, get_loaders, get_parameters,
                    set_parameters, train_one_client)

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

tag = f"sim_{args.strategy}_{args.clients}c_{args.rounds}r_{args.epochs}e_s{args.seed}"
S.LIVE_CSV = f"results_live_{tag}.csv"
S.CKPT = f"checkpoint_{tag}.pt"
S.SELECT_CSV = f"selection_{tag}.csv"

kw = dict(fit_metrics_aggregation_fn=S.weighted_avg,
          evaluate_metrics_aggregation_fn=S.weighted_avg,
          on_fit_config_fn=lambda r: {"server_round": r})
if args.strategy == "scoring":
    strategy = S.ScoringFedAvg(topk=args.topk, explore_every=args.explore_every, **kw)
else:
    strategy = S.SaveFedAvg(**kw)

proxies = {str(i): NS(cid=str(i)) for i in range(1, args.clients + 1)}
manager = NS(wait_for=lambda n: True, all=lambda: proxies)
loaders = {cid: get_loaders(int(cid)) for cid in proxies}
model = build_model()
parameters = ndarrays_to_parameters(get_parameters(model))
rows = []
start = time.time()

# resume: state is saved after every finished round
STATE = f"state_{tag}.pt"
STRAT_KEYS = ["latest", "scores", "names", "w", "hist"] if args.strategy == "scoring" else []
first = 1
if os.path.exists(STATE):
    st = torch.load(STATE, map_location="cpu", weights_only=False)
    first = st["round"] + 1
    rows = st["rows"]
    parameters = ndarrays_to_parameters(st["weights"])
    for k in STRAT_KEYS:
        setattr(strategy, k, st["strategy"][k])
    random.setstate(st["py_rng"])
    np.random.set_state(st["np_rng"])
    torch.set_rng_state(st["torch_rng"])
    if st["cuda_rng"] is not None:
        torch.cuda.set_rng_state(st["cuda_rng"])
    # drop log lines of the unfinished round
    for path in (S.SELECT_CSV, S.LIVE_CSV):
        if os.path.exists(path):
            with open(path, newline="", errors="ignore") as f:
                lines = f.readlines()
            with open(path, "w", newline="") as f:
                f.writelines(lines[:first])
    print(f"Resuming from round {first}", flush=True)

for rnd in range(first, args.rounds + 1):
    print(f"\n[ROUND {rnd}]", flush=True)
    if args.strategy == "scoring":
        chosen = [p for p, _ in strategy.configure_fit(rnd, parameters, manager)]
    else:
        chosen = list(proxies.values())

    fit_results = []
    for p in chosen:
        train_loader, val_loader, _ = loaders[p.cid]
        set_parameters(model, parameters_to_ndarrays(parameters))
        t0 = time.time()
        loss, acc = train_one_client(model, train_loader, args.epochs)
        fit_time = time.time() - t0
        v_loss, v_acc, _ = evaluate_model(model, val_loader)
        res = NS(parameters=ndarrays_to_parameters(get_parameters(model)),
                 num_examples=len(train_loader.dataset),
                 metrics={"train_loss": loss, "train_acc": acc,
                          "local_val_acc": v_acc, "local_val_loss": v_loss,
                          "fit_time": fit_time, "client_id": int(p.cid)})
        fit_results.append((p, res))
        torch.cuda.empty_cache()
        print(f"  client {p.cid}: acc={acc:.4f} local_val_acc={v_acc:.4f} "
              f"({fit_time:.0f}s)", flush=True)

    parameters, fit_metrics = strategy.aggregate_fit(rnd, fit_results, [])

    eval_results = []
    set_parameters(model, parameters_to_ndarrays(parameters))
    for cid, p in proxies.items():
        _, val_loader, test_loader = loaders[cid]
        val_loss, val_acc, _ = evaluate_model(model, val_loader)
        test_loss, test_acc, test_ece = evaluate_model(model, test_loader)
        eval_results.append((p, NS(
            loss=val_loss, num_examples=len(val_loader.dataset),
            metrics={"val_acc": val_acc, "test_loss": test_loss,
                     "test_acc": test_acc, "test_ece": test_ece})))
    _, eval_metrics = strategy.aggregate_evaluate(rnd, eval_results, [])

    row = {"round": rnd, **fit_metrics, **eval_metrics}
    rows.append(row)
    print(f"  global: val_acc={row['val_acc']:.4f} test_acc={row['test_acc']:.4f} "
          f"test_ece={row['test_ece']:.4f} | {(time.time() - start) / 60:.1f} min", flush=True)

    with open(f"results_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=S.FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    set_parameters(model, parameters_to_ndarrays(parameters))
    torch.save(model.state_dict(), f"global_model_{tag}.pt")
    torch.save({"round": rnd, "rows": rows,
                "weights": parameters_to_ndarrays(parameters),
                "strategy": {k: getattr(strategy, k) for k in STRAT_KEYS},
                "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None},
               STATE + ".tmp")
    os.replace(STATE + ".tmp", STATE)

print(f"\nDone: {tag}")