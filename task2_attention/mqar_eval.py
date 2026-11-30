"""Task 2B controls (manual §2 B1, Part B resources).

python -m task2_attention.mqar_eval --control test_time_window   dense models with the W=64 mask imposed at test only
python -m task2_attention.mqar_eval --control forward_sweep      forward-only operator sweep, T in {256,...,8192}

The sweep uses fixed random inputs/weights (no training) with matched B, H, d to isolate kernel cost from
learnability. Materialised dense masks and the masked-quadratic / prefix-sum linear forms are reported as such.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from common.utils import environment_info, load_config, load_json, log, rel, save_json
from task2_attention.mqar_model import EPS, MQARModel, allowed_mask


def test_time_window(cfg):
    b = cfg["part_b"]
    from task2_attention.mqar_train import evaluate
    out = {"note": "dense-trained weights, W=64 sliding-window mask imposed only at test time", "runs": {}}
    for run, spec in b["runs"].items():
        if spec["attention"] != "dense":
            continue
        for seed in b["seeds"]:
            ck = rel(cfg["paths"]["checkpoints"]) / "partB" / run / f"seed{seed}" / "final.pt"
            if not ck.exists():
                out["runs"][f"{run}/seed{seed}"] = None
                continue
            model = MQARModel(b, "dense").cuda()
            model.load_state_dict(torch.load(ck, map_location="cuda"))
            out["runs"][f"{run}/seed{seed}"] = {"dense_mask": evaluate(model, "test"),
                                               "window_mask_at_test": evaluate(model, "test", kind_override="window")}
            log(f"mask control {run} s{seed} done")
    return out


def theoretical(cfg) -> dict:
    """Attention pairs and persistent state at T = 256 (per layer, summed over heads) for streaming decoding."""
    b = cfg["part_b"]
    T, H, d, W = b["model"]["seq_len"], b["model"]["heads"], b["model"]["head_dim"], b["window"]
    i = np.arange(T)
    dense = int((i + 1).sum())
    window = int(np.minimum(i + 1, W).sum())
    dil = int((i // b["dilated_offsets"]["step"] + 1).clip(max=64).sum())
    fp32 = 4
    return {"T": T, "pairs_per_head": {"dense": dense, "window": window, "dilated_head": dil},
            "pairs_per_layer": {"dense": H * dense, "window": H * window, "local_dilated": 2 * window + 2 * dil,
                                "linear_elu1": 0, "gated_linear": 0},
            "accessible_positions_per_query_at_T": {"dense": T, "window": W, "local_dilated_union": "<= 64 + 64",
                                                    "linear": "all (compressed into d x d state)"},
            "state_bytes_per_layer_fp32": {
                "dense_kv_cache": 2 * T * H * d * fp32, "window_kv_cache": 2 * W * H * d * fp32,
                "local_dilated_kv_cache": 2 * H * d * fp32 * W // 2 + 2 * (H // 2) * d * fp32 * (b["dilated_offsets"]["stop"] + 1),
                "linear_state_S_plus_z": H * (d * d + d) * fp32, "gated_linear_state_S_plus_z": H * (d * d + d) * fp32},
            "receptive_field_two_layer_window": 2 * (W - 1)}


@torch.no_grad()
def forward_sweep(cfg):
    b = cfg["part_b"]
    H, d = b["model"]["heads"], b["model"]["head_dim"]
    B = b["sweep_batch"]
    out = {"environment": environment_info(), "B": B, "H": H, "d": d, "unit": "ms", "reps": 10, "warmup": 3,
           "theoretical_T256": theoretical(cfg), "results": {}}
    g = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    dl = b["dilated_offsets"]
    for T in b["forward_sweep_lens"]:
        q, k, v = (torch.randn(B, H, T, d, generator=g, device="cuda") for _ in range(3))
        x = torch.randn(B, T, H * d, generator=g, device="cuda")
        gate = torch.nn.Linear(H * d, H).cuda()

        def lin_quadratic():
            fq, fk = F.elu(q) + 1, F.elu(k) + 1
            a = (fq @ fk.transpose(-1, -2)).tril()
            return (a @ v) / (a.sum(-1, keepdim=True) + EPS)

        def lin_prefix():  # causal recurrence via prefix sums: materialises B x H x T x d x d
            fq, fk = F.elu(q) + 1, F.elu(k) + 1
            S = torch.cumsum(fk[..., :, None] * v[..., None, :], dim=2)
            z = torch.cumsum(fk, dim=2)
            return (fq[..., None, :] @ S).squeeze(-2) / ((fq * z).sum(-1, keepdim=True) + EPS)

        def gated_quadratic():
            fq, fk = F.elu(q) + 1, (F.elu(k) + 1) * torch.sigmoid(gate(x)).transpose(1, 2)[..., None]
            a = (fq @ fk.transpose(-1, -2)).tril()
            return (a @ v) / (a.sum(-1, keepdim=True) + EPS)

        impls = {"dense_sdpa_causal": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)}
        for kind in ("window", "local_dilated"):
            def f(kind=kind):
                m = allowed_mask(kind, T, H, b["window"], (dl["start"], dl["stop"], dl["step"]), q.device)
                return F.scaled_dot_product_attention(q, k, v, attn_mask=m[None])
            impls[f"{kind}_sdpa_dense_bool_mask"] = f
        impls.update(linear_masked_quadratic=lin_quadratic, linear_prefix_sum=lin_prefix,
                     gated_linear_masked_quadratic=gated_quadratic)
        if T <= 4096:
            ref = lin_quadratic()
            out.setdefault("linear_forms_agree", {})[str(T)] = float((lin_prefix() - ref).abs().max())
        for name, fn in impls.items():
            try:
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                ts = []
                for _ in range(10):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    fn()
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t)
                out["results"][f"T{T}/{name}"] = {"mean_ms": 1e3 * float(np.mean(ts)), "std_ms": 1e3 * float(np.std(ts)),
                                                  "peak_allocated_mb_above_inputs":
                                                      (torch.cuda.max_memory_allocated() - base) / 2**20}
            except (torch.OutOfMemoryError, torch.AcceleratorError) as e:
                if "out of memory" not in str(e).lower(): raise
                out["results"][f"T{T}/{name}"] = "OOM"
            torch.cuda.empty_cache()
        log(f"forward sweep T={T} done")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task2.yaml")
    ap.add_argument("--control", required=True, choices=["test_time_window", "forward_sweep"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = rel(cfg["paths"]["results"]) / "partB"
    if args.control == "test_time_window":
        save_json(test_time_window(cfg), out / "mask_control.json")
    else:
        save_json(forward_sweep(cfg), out / "forward_sweep.json")


if __name__ == "__main__":
    main()
