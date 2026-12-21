#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Attribute a CUDA memory snapshot's step-local memory to model components and training phases.

Replays the device trace of a snapshot taken with torch.cuda.memory._record_memory_history around one training step.
Every allocation is labelled with a component (from its Python frames: full attention, GatedDeltaNet, MLP, norms,
loss, ...) and a phase (forward, checkpoint recompute, backward, ZeRO gradient handling, optimizer). Reports:
  1. the global peak of live step-local bytes, and which component/phase was allocating at that moment;
  2. per (component, phase): the highest live total reached while that component allocated;
  3. at the global peak: live bytes grouped by the component/phase that allocated them.
Memory allocated before recording started (parameters, gradients, optimizer state) is not in the trace; the
difference between the trace peak and torch.cuda.max_memory_allocated is that baseline.

Usage: python profile_components.py snap.pickle [snap2.pickle ...] [--top 25]
"""

import argparse
import collections
import inspect
import pickle

GIB = 1024**3


def _class_ranges():
    """{modeling file: [(first line, last line, class)]}, so a frame in a modeling file maps to its class."""
    import importlib

    ranges = {}
    for modname in (
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "transformers.models.qwen3.modeling_qwen3",
        "transformers.models.olmo_hybrid.modeling_olmo_hybrid",
        "transformers.models.granite.modeling_granite",
    ):
        try:
            mq = importlib.import_module(modname)
        except Exception:  # noqa: BLE001
            continue
        fname = modname.rsplit(".", 1)[-1] + ".py"
        for name, cls in vars(mq).items():
            if inspect.isclass(cls) and getattr(cls, "__module__", "") == mq.__name__:
                try:
                    lines, start = inspect.getsourcelines(cls)
                except (OSError, TypeError):
                    continue
                ranges.setdefault(fname, []).append((start, start + len(lines) - 1, name))
    return ranges


CLASS_COMPONENT = {
    "Qwen3_5Attention": "full_attention",
    "Qwen3_5GatedDeltaNet": "gdn",
    "Qwen3_5MLP": "mlp",
    "Qwen3_5RMSNorm": "norm",
    "Qwen3_5RMSNormGated": "gdn",
    "Qwen3_5DecoderLayer": "decoder_layer",
    "Qwen3_5TextModel": "text_model",
    "Qwen3_5ForCausalLM": "lm_head_loss",
    "Qwen3Attention": "full_attention",
    "Qwen3MLP": "mlp",
    "Qwen3RMSNorm": "norm",
    "Qwen3DecoderLayer": "decoder_layer",
    "Qwen3Model": "text_model",
    "Qwen3ForCausalLM": "lm_head_loss",
    "OlmoHybridAttention": "full_attention",
    "OlmoHybridGatedDeltaNet": "gdn",
    "OlmoHybridRMSNormGated": "gdn",
    "OlmoHybridMLP": "mlp",
    "OlmoHybridRMSNorm": "norm",
    "OlmoHybridAttentionDecoderLayer": "decoder_layer",
    "OlmoHybridLinearAttentionDecoderLayer": "decoder_layer",
    "OlmoHybridModel": "text_model",
    "OlmoHybridForCausalLM": "lm_head_loss",
    "GraniteAttention": "full_attention",
    "GraniteMLP": "mlp",
    "GraniteRMSNorm": "norm",
    "GraniteDecoderLayer": "decoder_layer",
    "GraniteModel": "text_model",
    "GraniteForCausalLM": "lm_head_loss",
}

# (substring of "file:function", component), first match from the innermost Python frame outwards wins.
FRAME_RULES = [
    ("qwen3_5.py:lce_forward", "lm_head_loss"),
    ("tiled_logits.py", "lm_head_loss"),  # Arctic Platform's tiled loss (sft_ce, logits_optimization=memory)
    ("processor.py:sft_ce_sum_from_hidden", "lm_head_loss"),
    ("fused_linear_cross_entropy", "lm_head_loss"),
    ("cross_entropy", "lm_head_loss"),
    ("causal_conv1d", "gdn"),
    ("gated_delta_rule", "gdn"),
    ("fla/", "gdn"),
    ("fused_norm_gate", "gdn"),
    ("l2norm", "gdn"),
    ("rms_norm_gated", "gdn"),
    ("flash_attn", "full_attention"),
    ("flash_attention", "full_attention"),
    ("apply_rotary_pos_emb", "full_attention"),
    ("tiled_mlp.py", "mlp"),
    ("swiglu", "mlp"),
    ("_fused_add_rms_norm", "norm"),
    ("rms_norm", "norm"),
    ("sparse.py:forward", "embedding"),
    ("qwen3_5_dense_parity.py:_decoder_layer_forward", "decoder_layer"),
    ("qwen3_5_dense_parity.py:_text_model_forward_body", "text_model"),
    ("packed_seq_tiled_remat.py", "tiled_remat_glue"),
    ("tiled_rematerialization.py", "tiled_remat_glue"),
]


def _short(fr):
    f = fr.get("filename", "")
    return "/".join(f.split("/")[-2:]) + ":" + fr.get("name", "")


def classify(frames, ranges):
    py = [fr for fr in (frames or []) if fr.get("filename", "").endswith(".py")]
    names = [_short(fr) for fr in py]
    joined = " ".join(names)
    funcs = [fr.get("name", "") for fr in py]
    # "forward_backward" is the worker entry point, present in every stack; it says nothing about the phase.
    # Worker entry points ("forward_backward", "_forward_maybe_backward") sit in every stack; they say nothing
    # about the phase, so any frame name containing "forward" is not evidence of backward.
    bwd_names = [f for f in funcs if "forward" not in f]
    in_backward = ("autograd/graph.py:_engine_run_backward" in joined
                   or any(f == "backward" or f.endswith("_backward") or f.endswith("_bwd") or "_bwd_" in f for f in bwd_names))
    recompute = ("utils/checkpoint.py:recompute_fn" in joined or "utils/checkpoint.py:unpack_hook" in joined
                 or ("tiled_rematerialization.py:backward" in joined and "_run_one_tile" in joined))
    if "stage_1_and_2.py:step" in joined or "cpu_adam" in joined or "_optimizer_step" in joined:
        phase = "optimizer"
    elif "stage_1_and_2.py" in joined and ("reduce" in joined or "grad_handling_hook" in joined or "copy_grads" in joined):
        phase = "zero_grads"
    elif recompute and not any(f.endswith("_backward") or f.endswith("_bwd") or "_bwd_" in f for f in bwd_names[:6]):
        phase = "recompute"
    elif in_backward:
        phase = "backward"
    else:
        phase = "forward"
    comp = None
    for fr, name in zip(py, names):
        fname = name.split(":")[0].split("/")[-1]
        if fname in ranges:
            line = fr.get("line") or 0
            for lo, hi, cls in ranges[fname]:
                if lo <= line <= hi and cls in CLASS_COMPONENT:
                    comp = CLASS_COMPONENT[cls]
                    break
            if comp:
                break
        for key, c in FRAME_RULES:
            if key in name:
                comp = c
                break
        if comp:
            break
    if comp is None:
        if "zero/" in joined or "deepspeed" in joined:
            comp = "deepspeed"
        else:
            comp = "other"
    return comp, phase


def profile(path, ranges, top):
    snap = pickle.load(open(path, "rb"))
    trace = (snap.get("device_traces") or [[]])[0]
    live = {}
    cur = peak = 0
    peak_ev = None
    peak_index = -1
    comp_peak = collections.defaultdict(int)
    comp_alloc = collections.Counter()
    comp_n = collections.Counter()
    cache = {}
    for i, ev in enumerate(trace):
        a = ev.get("action")
        if a == "alloc":
            size = int(ev.get("size") or 0)
            fr = ev.get("frames")
            key = id(fr)
            lab = cache.get(key)
            if lab is None:
                lab = classify(fr, ranges)
                cache[key] = lab
            live[ev.get("addr")] = (size, lab)
            cur += size
            comp_alloc[lab] += size
            comp_n[lab] += 1
            if cur > comp_peak[lab]:
                comp_peak[lab] = cur
            if cur > peak:
                peak, peak_ev = cur, (i, lab, ev.get("frames"))
                peak_index = i
        elif a in ("free_completed", "free_requested"):
            p = live.pop(ev.get("addr"), None)
            if p is not None:
                cur -= p[0]
    # second pass to the peak index for the live set (avoids copying the dict at every new peak)
    live = {}
    for ev in trace[: peak_index + 1]:
        a = ev.get("action")
        if a == "alloc":
            fr = ev.get("frames")
            live[ev.get("addr")] = (int(ev.get("size") or 0), cache.get(id(fr)) or classify(fr, ranges))
        elif a in ("free_completed", "free_requested"):
            live.pop(ev.get("addr"), None)
    held = collections.Counter()
    for size, lab in live.values():
        held[lab] += size

    print(f"\n######## {path}")
    print(f"events={len(trace)}  step-local trace peak={peak/GIB:.2f} GiB  at event {peak_ev[0]} "
          f"while allocating in component={peak_ev[1][0]} phase={peak_ev[1][1]}")
    py = [_short(fr) + f":{fr.get('line')}" for fr in (peak_ev[2] or []) if fr.get("filename", "").endswith(".py")][:8]
    print("  peak allocation stack (innermost first): " + " <- ".join(py))
    print("\n  [highest live total reached while each component/phase allocated]")
    print(f"  {'component':18s} {'phase':10s} {'peak live GiB':>13s} {'allocs':>8s} {'GiB allocated':>14s}")
    for lab, v in sorted(comp_peak.items(), key=lambda kv: -kv[1])[:top]:
        print(f"  {lab[0]:18s} {lab[1]:10s} {v/GIB:13.2f} {comp_n[lab]:8d} {comp_alloc[lab]/GIB:14.1f}")
    print("\n  [live at the global peak, grouped by who allocated it]")
    for lab, v in sorted(held.items(), key=lambda kv: -kv[1])[:top]:
        print(f"  {lab[0]:18s} {lab[1]:10s} {v/GIB:10.2f} GiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshots", nargs="+")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    ranges = _class_ranges()
    print("modeling class ranges found: " + ", ".join(f"{k}={len(v)}" for k, v in ranges.items()))
    for p in args.snapshots:
        profile(p, ranges, args.top)


if __name__ == "__main__":
    main()
