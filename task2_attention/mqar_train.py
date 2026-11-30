"""Train one MQAR model (manual §2 B1-B3) with the fixed protocol: AdamW lr 8e-4 wd 0.01, batch 32, 4,500 updates,
200 warmup then linear decay to 15% of peak, clip 1.0, evaluation at updates 500/1000/1500/2000/3000/4500.

python -m task2_attention.mqar_train --run dense_K16_mixed --seed 6304
python -m task2_attention.mqar_train --run b3_dev_selection          (B3 development selection, writes once)
python -m task2_attention.mqar_train --run b3_K16 --seed 6304

Loss: cross-entropy at the marked query positions only (labels = value ID at the query position), not next-token LM.
Every checkpoint evaluates development and final-test accuracy on all 9 (K, regime) cells and the distance bins;
the reported model is always the update-4,500 checkpoint (nothing is selected on test). Resumes from a recovery
checkpoint written at every evaluation point.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from common.utils import (capture_rng_state, display_path, environment_info, load_config, load_json, load_recovery_checkpoint, log,
                          rel, restore_rng_state, save_fixed_file, save_json, save_recovery_checkpoint, set_seed)
from task2_attention.mqar_data import BINS, frozen, train_stream
from task2_attention.mqar_model import MQARModel, n_params

_EVAL_CACHE: dict = {}


def eval_sets(split: str):
    if split not in _EVAL_CACHE:
        _EVAL_CACHE[split] = frozen(split)
    return _EVAL_CACHE[split]


def batch_tensors(a: dict, idx, device="cuda"):
    tok = torch.from_numpy(a["tokens"][idx].astype(np.int64)).to(device)
    qpos = torch.from_numpy(a["qpos"][idx].astype(np.int64)).to(device)
    ans = torch.from_numpy(a["answer"][idx].astype(np.int64)).to(device)
    labels = torch.full(tok.shape, -100, dtype=torch.long, device=device)
    valid = qpos >= 0
    rows = torch.arange(len(idx), device=device)[:, None].expand_as(qpos)
    labels[rows[valid], qpos[valid]] = ans[valid]
    return tok, labels


def lr_factor(step: int, o: dict) -> float:
    if step < o["warmup"]:
        return (step + 1) / o["warmup"]
    frac = (step - o["warmup"]) / max(1, o["updates"] - o["warmup"])
    return 1 - (1 - o["final_lr_fraction"]) * frac


@torch.no_grad()
def evaluate(model, split: str, kind_override: str | None = None, batch: int = 512, keep_predictions: bool = False):
    """Accuracy per (K, regime) cell over supervised query positions, per distance bin, and mean loss."""
    model.eval()
    res, preds = {}, {}
    for (k, regime), a in eval_sets(split).items():
        correct, dists, losses = [], [], []
        for s in range(0, len(a["tokens"]), batch):
            idx = np.arange(s, min(s + batch, len(a["tokens"])))
            tok, labels = batch_tensors(a, idx)
            logits = model(tok, kind_override)
            m = labels != -100
            losses.append(F.cross_entropy(logits[m], labels[m], reduction="sum").item())
            pred = logits.argmax(-1)
            qpos = a["qpos"][idx]
            for r in range(len(idx)):
                qp = qpos[r][qpos[r] >= 0]
                correct.extend((pred[r, qp].cpu().numpy() == a["answer"][idx[r], :len(qp)]).tolist())
                dists.extend(a["dist"][idx[r], :len(qp)].tolist())
        correct, dists = np.array(correct), np.array(dists)
        cell = {"accuracy": float(correct.mean()), "n_queries": len(correct), "loss": sum(losses) / len(correct),
                "chance_label_space": 1 / 64, "chance_1_over_K": 1 / k,
                "by_distance_bin": {f"[{lo},{hi})": (float(correct[(dists >= lo) & (dists < hi)].mean())
                                                    if ((dists >= lo) & (dists < hi)).any() else None)
                                    for lo, hi in BINS},
                "n_by_distance_bin": {f"[{lo},{hi})": int(((dists >= lo) & (dists < hi)).sum()) for lo, hi in BINS}}
        res[f"K{k}/{regime}"] = cell
        if keep_predictions:
            preds[f"K{k}/{regime}"] = {"correct": correct.astype(np.uint8), "distance": dists.astype(np.int16)}
    model.train()
    return (res, preds) if keep_predictions else res


def run_spec(cfg, run: str) -> dict:
    b = cfg["part_b"]
    if run == "b3_K16":
        sel = load_json(rel(cfg["paths"]["results"]) / "partB" / "b3_selection.json")
        return {"attention": b["b3"]["attention"], "K": 16, "regime": "mixed", "gate_bias_init": sel["selected"]}
    return dict(b["runs"][run])


def build_model(cfg, spec: dict):
    model = MQARModel(cfg["part_b"], spec["attention"])
    if spec["attention"] == "gated_linear":
        for blk in model.blocks:
            torch.nn.init.constant_(blk.attn.gate.bias, spec["gate_bias_init"])
    return model.cuda()


def train(cfg, run: str, seed: int, spec: dict, out_dir, ckpt_dir, max_updates: int | None = None,
          eval_dev_only: bool = False) -> dict:
    b = cfg["part_b"]
    o = b["optim"]
    updates = max_updates or o["updates"]
    set_seed(seed)
    model = build_model(cfg, spec)
    opt = torch.optim.AdamW(model.parameters(), lr=o["peak_lr"], weight_decay=o["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, o))
    stream = train_stream(spec["K"], spec["regime"], o["updates"] * o["batch"])
    order = np.random.default_rng(seed).permutation(len(stream["tokens"]))
    state = {"step": 0, "curve": [], "evals": {}, "train_seconds": 0.0}
    rec = load_recovery_checkpoint(ckpt_dir / "recovery.pt")
    if rec is not None:
        model.load_state_dict(rec["model"])
        opt.load_state_dict(rec["opt"])
        sched.load_state_dict(rec["sched"])
        restore_rng_state(rec["rng"])
        state = rec["state"]
        log(f"resumed {run} seed {seed} at update {state['step']}")
    model.train()
    eval_at = [e for e in b["eval_at"] if e <= updates] + ([updates] if updates not in b["eval_at"] else [])
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    while state["step"] < updates:
        step = state["step"]
        idx = order[step * o["batch"]:(step + 1) * o["batch"]]
        tok, labels = batch_tensors(stream, idx)
        logits = model(tok)
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"])
        opt.step()
        sched.step()
        state["step"] += 1
        if state["step"] % 25 == 0 or state["step"] == 1:
            state["curve"].append({"update": state["step"], "loss": loss.item(), "grad_norm": gn.item(),
                                   "lr": opt.param_groups[0]["lr"]})
        if state["step"] in eval_at:
            torch.cuda.synchronize()
            state["train_seconds"] += time.perf_counter() - t0
            ev = {"development": evaluate(model, "development")}
            if not eval_dev_only:
                ev["test"] = evaluate(model, "test")
            state["evals"][str(state["step"])] = ev
            key = f"K{spec['K']}/{spec['regime']}"
            log(f"{run} s{seed} update {state['step']}: loss {loss.item():.3f} dev[{key}] "
                f"{ev['development'][key]['accuracy']:.3f}")
            save_recovery_checkpoint({"model": model.state_dict(), "opt": opt.state_dict(),
                                      "sched": sched.state_dict(), "rng": capture_rng_state(), "state": state},
                                     ckpt_dir / "recovery.pt")
            t0 = time.perf_counter()
    return {"model": model, "state": state, "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task2.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=6304)
    args = ap.parse_args()
    cfg = load_config(args.config)
    b = cfg["part_b"]
    res_root = rel(cfg["paths"]["results"]) / "partB"
    ck_root = rel(cfg["paths"]["checkpoints"]) / "partB"
    if args.run == "b3_dev_selection":
        b3 = b["b3"]
        sel_file = res_root / "b3_selection.json"
        if sel_file.exists():
            log("b3_selection.json exists (fixed); not regenerating")
            return
        assert "PENDING" not in str(b3["prediction"]), "write the B3 prediction in configs/task2.yaml first"
        cands = {}
        for bias in b3["dev_candidates_gate_bias"]:
            spec = {"attention": b3["attention"], "K": 16, "regime": "mixed", "gate_bias_init": bias}
            r = train(cfg, "b3_dev", b3["dev_seed"], spec, res_root, ck_root / f"b3_dev_bias{bias}",
                      max_updates=b3["dev_updates"], eval_dev_only=True)
            dev = r["state"]["evals"][str(b3["dev_updates"])]["development"]["K16/mixed"]["accuracy"]
            cands[str(bias)] = {"dev_accuracy_K16_mixed": dev, "curve": r["state"]["curve"]}
        best = max(cands, key=lambda c: cands[c]["dev_accuracy_K16_mixed"])
        save_fixed_file({"rule": b3["development_selection_rule"], "prediction_stated_before_evaluation":
                         b3["prediction"], "candidates": cands, "selected": float(best)}, sel_file)
        return
    spec = run_spec(cfg, args.run)
    out_dir = res_root / "runs" / args.run / f"seed{args.seed}"
    ckpt_dir = ck_root / args.run / f"seed{args.seed}"
    if (out_dir / "summary.json").exists():
        log("already done")
        return
    r = train(cfg, args.run, args.seed, spec, out_dir, ckpt_dir)
    model, state = r["model"], r["state"]
    final_test, preds = evaluate(model, "test", keep_predictions=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / "final.pt")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "final_test_predictions.npz",
                        **{k.replace("/", "_") + "_" + f: v[f] for k, v in preds.items() for f in v})
    summary = {"run": args.run, "seed": args.seed, "spec": spec, "trainable_params": n_params(model),
               "protocol": b["optim"], "eval_at": b["eval_at"], "final_update": state["step"],
               "final_test": final_test, "evals": state["evals"], "train_curve": state["curve"],
               "train_seconds_excl_eval": state["train_seconds"], "peak_allocated_gb": r["peak_allocated_gb"],
               "checkpoint": display_path(ckpt_dir / "final.pt"), "environment": environment_info()}
    if args.run == "b3_K16":
        summary["b3"] = {k: b["b3"][k] for k in ("intervention", "comparator", "prediction",
                                                 "development_selection_rule")}
    save_json(summary, out_dir / "summary.json")
    key = f"K{spec['K']}/{spec['regime']}"
    log(f"{args.run} seed {args.seed}: final test {key} acc {final_test[key]['accuracy']:.4f}")


if __name__ == "__main__":
    main()
