import argparse
import csv

import flwr as fl
import numpy as np
import torch
from flwr.common import FitIns, parameters_to_ndarrays, ndarrays_to_parameters

from common import build_model, set_parameters

LIVE_CSV = "results_live.csv"
CKPT = "checkpoint_latest.pt"
SELECT_CSV = "selection_live.csv"
SAVE_EVERY = 5
EPS = 1e-5
FIELDS = ["round", "train_loss", "train_acc", "val_acc", "test_acc", "test_loss", "test_ece"]


def weighted_avg(metrics):
    total = sum(n for n, _ in metrics)
    names = metrics[0][1].keys()
    return {k: sum(n * m[k] for n, m in metrics) / total for k in names}


class SaveFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latest_parameters = None
        self.last_fit_metrics = {}
        self.model = build_model()

    def aggregate_fit(self, server_round, results, failures):
        params, metrics = super().aggregate_fit(server_round, results, failures)
        if params is not None:
            self.latest_parameters = params
            self.last_fit_metrics = metrics or {}
            if server_round % SAVE_EVERY == 0:
                set_parameters(self.model, parameters_to_ndarrays(params))
                torch.save(self.model.state_dict(), CKPT)
        return params, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        row = {"round": server_round, **self.last_fit_metrics, **(metrics or {})}
        with open(LIVE_CSV, "w" if server_round == 1 else "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", restval="")
            if server_round == 1:
                w.writeheader()
            w.writerow(row)
        return loss, metrics


class ScoringFedAvg(SaveFedAvg):
    def __init__(self, *args, topk=2, explore_every=3, alpha=0.5, beta=0.3,
                 gamma=0.2, delta=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.topk = topk
        self.explore_every = explore_every
        self.w = {"alpha": alpha, "beta": beta, "gamma": gamma}
        self.delta = delta
        self.latest = {}
        self.scores = {}
        self.names = {}
        self.hist = {"acc": [], "loss": [], "time": []}

    def configure_fit(self, server_round, parameters, client_manager):
        client_manager.wait_for(self.min_available_clients)
        config = self.on_fit_config_fn(server_round) if self.on_fit_config_fn else {}
        fit_ins = FitIns(parameters, config)
        clients = list(client_manager.all().values())

        full_round = (not self.scores) or (server_round % self.explore_every == 0)
        if full_round:
            chosen = clients
        else:
            ranked = sorted(clients, key=lambda c: self.scores.get(c.cid, -1e9), reverse=True)
            chosen = ranked[:self.topk]
        print(f"[server] round {server_round}: "
              f"{'ALL clients (refresh)' if full_round else f'top-{self.topk}'}", flush=True)
        return [(c, fit_ins) for c in chosen]

    def aggregate_fit(self, server_round, results, failures):
        params, metrics = super().aggregate_fit(server_round, results, failures)
        if results:
            self._update_scores(server_round, results)
        return params, metrics

    def _update_scores(self, server_round, results):
        sel = []
        accs, losses, times = [], [], []
        for proxy, res in results:
            m = res.metrics
            self.names[proxy.cid] = int(m["client_id"])
            self.latest[proxy.cid] = (m["local_val_acc"], m["local_val_loss"], m["fit_time"])
            sel.append(int(m["client_id"]))
            accs.append(m["local_val_acc"]); losses.append(m["local_val_loss"]); times.append(m["fit_time"])

        ids = list(self.latest.keys())
        acc = np.array([self.latest[i][0] for i in ids])
        loss = np.array([self.latest[i][1] for i in ids])
        tm = np.array([self.latest[i][2] for i in ids])

        def mm(x):
            return (x - x.min()) / (x.max() - x.min() + EPS)

        a, b, g = self.w["alpha"], self.w["beta"], self.w["gamma"]
        sc = a * acc - b * mm(tm) - g * mm(loss)
        for i, s in zip(ids, sc):
            self.scores[i] = float(s)

        self._log_selection(server_round, sel, a, b, g)
        self._adjust_weights(np.mean(accs), np.mean(losses), np.mean(times))

    def _adjust_weights(self, acc_m, loss_m, time_m):
        self.hist["acc"].append(float(acc_m))
        self.hist["loss"].append(float(loss_m))
        self.hist["time"].append(float(time_m))
        n = len(self.hist["acc"])
        if n < 4:
            return

        def trend_up(v):
            return np.mean(v[n - 3:n]) > np.mean(v[n - 4:n - 1])

        d = self.delta
        self.w["alpha"] += d if trend_up(self.hist["acc"]) else -d
        if trend_up(self.hist["time"]):
            self.w["beta"] += d
        if trend_up(self.hist["loss"]):
            self.w["gamma"] += d
        for k in self.w:
            self.w[k] = max(self.w[k], 0.05)
        s = sum(self.w.values())
        for k in self.w:
            self.w[k] /= s

    def _log_selection(self, server_round, sel, a, b, g):
        order = sorted(self.names.items(), key=lambda kv: kv[1])
        fields = ["round", "trained"] + [f"score_c{n}" for _, n in order] + ["alpha", "beta", "gamma"]
        row = [server_round, "|".join(str(x) for x in sorted(sel))] \
              + [f"{self.scores[c]:.4f}" for c, _ in order] + [f"{a:.3f}", f"{b:.3f}", f"{g:.3f}"]
        with open(SELECT_CSV, "w" if server_round == 1 else "a", newline="") as f:
            w = csv.writer(f)
            if server_round == 1:
                w.writerow(fields)
            w.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--address", type=str, default="0.0.0.0:8080")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--strategy", choices=["fedavg", "scoring"], default="fedavg")
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--explore_every", type=int, default=3)
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()

    tag = args.tag or args.strategy
    LIVE_CSV = f"results_live_{tag}.csv"
    CKPT = f"checkpoint_{tag}.pt"
    SELECT_CSV = f"selection_{tag}.csv"

    common_kw = dict(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.clients,
        min_evaluate_clients=args.clients,
        min_available_clients=args.clients,
        on_fit_config_fn=lambda r: {"server_round": r},
        fit_metrics_aggregation_fn=weighted_avg,
        evaluate_metrics_aggregation_fn=weighted_avg,
    )
    if args.strategy == "scoring":
        strategy = ScoringFedAvg(topk=args.topk, explore_every=args.explore_every, **common_kw)
    else:
        strategy = SaveFedAvg(**common_kw)

    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        set_parameters(strategy.model, list(state.values()))
        strategy.initial_parameters = ndarrays_to_parameters(
            [v.cpu().numpy() for v in state.values()]
        )
        print(f"Resumed weights from {args.resume}")

    history = fl.server.start_server(
        server_address=args.address,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )

    fit_m = history.metrics_distributed_fit
    eval_m = history.metrics_distributed
    rounds = [r for r, _ in eval_m["val_acc"]]
    cols = ["train_loss", "train_acc"], ["val_acc", "test_acc", "test_loss", "test_ece"]
    out_csv = f"results_{tag}.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", *cols[0], *cols[1]])
        for i, r in enumerate(rounds):
            row = [r]
            row += [fit_m[k][i][1] if k in fit_m and i < len(fit_m[k]) else "" for k in cols[0]]
            row += [eval_m[k][i][1] for k in cols[1]]
            w.writerow(row)
    print(f"\nSaved {out_csv}")

    if strategy.latest_parameters is not None:
        set_parameters(strategy.model, parameters_to_ndarrays(strategy.latest_parameters))
        torch.save(strategy.model.state_dict(), f"global_model_{tag}.pt")
        print(f"Saved global_model_{tag}.pt")

    print("\nFinal round:", {k: round(v[-1][1], 4) for k, v in eval_m.items()})
