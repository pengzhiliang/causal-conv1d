#!/usr/bin/env python
"""Benchmark causal_conv1d_fn vs PyTorch F.conv1d (depthwise causal)."""

import argparse
import gc
import torch
import torch.nn.functional as F
from causal_conv1d import causal_conv1d_fn
from causal_conv1d.causal_conv1d_interface import causal_conv1d_ref


def do_bench(fn, warmup=25, rep=200):
    """CUDA-event based timing, returns median ms."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rep):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def pytorch_causal_conv1d(x, weight, bias, activation):
    """Reference: F.conv1d with left-padding, depthwise."""
    dim, width = weight.shape
    x_padded = F.pad(x, (width - 1, 0))
    out = F.conv1d(x_padded, weight.unsqueeze(1), bias, groups=dim)
    if activation in ("silu", "swish"):
        out = F.silu(out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--dim", type=int, nargs="+", default=[768, 2048, 4096])
    p.add_argument("--seqlen", type=int, nargs="+", default=[512, 2048, 8192])
    p.add_argument("--width", type=int, default=4, choices=[2, 3, 4, 5, 6, 7, 8])
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16")
    p.add_argument("--activation", choices=["none", "silu"], default="silu")
    p.add_argument("--backward", action="store_true", help="Also benchmark backward pass")
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--rep", type=int, default=200)
    args = p.parse_args()

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    act = None if args.activation == "none" else args.activation

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"dtype={args.dtype}  width={args.width}  activation={args.activation}  backward={args.backward}")
    print()

    header = f"{'batch':>5} {'dim':>5} {'seqlen':>6} │ {'PyTorch(ms)':>11} {'CausalConv1d(ms)':>16} {'Speedup':>8}"
    if args.backward:
        header += f" │ {'PT_bwd(ms)':>10} {'CC_bwd(ms)':>10} {'Speedup':>8}"
    print(header)
    print("─" * len(header))

    for batch in args.batch:
        for dim in args.dim:
            for seqlen in args.seqlen:
                torch.cuda.empty_cache()
                gc.collect()

                x = torch.randn(batch, dim, seqlen, device="cuda", dtype=dtype)
                weight = torch.randn(dim, args.width, device="cuda", dtype=dtype)
                bias = torch.randn(dim, device="cuda", dtype=dtype)

                # ── Forward ──
                def fwd_pt():
                    return pytorch_causal_conv1d(x, weight, bias, act)

                def fwd_cc():
                    return causal_conv1d_fn(x, weight, bias, activation=act)

                ms_pt = do_bench(fwd_pt, args.warmup, args.rep)
                ms_cc = do_bench(fwd_cc, args.warmup, args.rep)
                speedup = ms_pt / ms_cc

                line = f"{batch:>5} {dim:>5} {seqlen:>6} │ {ms_pt:>11.3f} {ms_cc:>16.3f} {speedup:>7.2f}x"

                # ── Backward ──
                if args.backward:
                    x_pt = x.clone().requires_grad_(True)
                    x_cc = x.clone().requires_grad_(True)
                    w_pt = weight.clone().requires_grad_(True)
                    w_cc = weight.clone().requires_grad_(True)
                    b_pt = bias.clone().requires_grad_(True)
                    b_cc = bias.clone().requires_grad_(True)

                    def bwd_pt():
                        out = pytorch_causal_conv1d(x_pt, w_pt, b_pt, act)
                        out.sum().backward(retain_graph=True)

                    def bwd_cc():
                        out = causal_conv1d_fn(x_cc, w_cc, b_cc, activation=act)
                        out.sum().backward(retain_graph=True)

                    ms_pt_b = do_bench(bwd_pt, args.warmup, args.rep)
                    ms_cc_b = do_bench(bwd_cc, args.warmup, args.rep)
                    speedup_b = ms_pt_b / ms_cc_b
                    line += f" │ {ms_pt_b:>10.3f} {ms_cc_b:>10.3f} {speedup_b:>7.2f}x"

                print(line)

    print()


if __name__ == "__main__":
    main()
