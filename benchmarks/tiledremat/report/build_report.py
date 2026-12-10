import collections
import json
import math
import os
import re
from html import escape

ARMS = ["gc", "tiling", "offload", "tiling_offload"]
LABEL = {"gc": "gc", "offload": "offload", "tiling": "tiling", "tiling_offload": "tiling + offload"}
COLOR = {"gc": "#2a78d6", "offload": "#eb6834", "tiling": "#1baf7a", "tiling_offload": "#eda100"}
TEXT, TEXT2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"

MODELS = ["Qwen3.5-4B", "Qwen3-4B", "Qwen3-8B", "Qwen3.5-9B", "Qwen3.5-27B", "Qwen3-32B"]
# 8K-budget step times (s) at each model's gc length, latest stack (AP 938c8d91, fused norm, DS c8bce3196; job
# 20261208T144951Z), mean of 3 timed steps, single rank.
STEP = {
    "Qwen3.5-4B":  {"gc": 29.4, "offload": 31.5, "tiling": 33.2, "tiling_offload": 34.6},
    "Qwen3-4B":    {"gc": 42.3, "offload": 43.4, "tiling": 44.6, "tiling_offload": 45.9},
    "Qwen3-8B":    {"gc": 60.2, "offload": 59.2, "tiling": 62.1, "tiling_offload": 63.6},
    "Qwen3.5-9B":  {"gc": 48.4, "offload": 48.9, "tiling": 49.8, "tiling_offload": 52.0},
    "Qwen3.5-27B": {"gc": 104.3, "offload": 110.9, "tiling": 106.3, "tiling_offload": 107.1},
    "Qwen3-32B":   {"gc": 143.3, "offload": 138.2, "tiling": 142.1, "tiling_offload": 145.5},
}
# Max seqlen walls (tokens): AP 1-GPU table (handoff 9.11, stack of 2026-11-15). Dagger = relies on causal-conv1d split.
WALL_NOV15 = {
    "Qwen3.5-4B":  {"gc": 270336, "offload": 688128, "tiling": 368640, "tiling_offload": 1918720},
    "Qwen3-4B":    {"gc": 491520, "offload": 1346560, "tiling": 609280, "tiling_offload": 2630656},
    "Qwen3-8B":    {"gc": 327680, "offload": 1094656, "tiling": 364544, "tiling_offload": 1553408},
    "Qwen3.5-9B":  {"gc": 165888, "offload": 499712, "tiling": 212992, "tiling_offload": 1187840},
    "Qwen3.5-27B": {"gc": 49152, "offload": 258048, "tiling": 57344, "tiling_offload": 413696},
    "Qwen3-32B":   {"gc": 90112, "offload": 434176, "tiling": 106496, "tiling_offload": 816000},
}

CAUSAL_SPLIT = {("Qwen3.5-4B", "tiling_offload"), ("Qwen3.5-9B", "tiling_offload"), ("Qwen3.5-4B", "offload")}
# Latest-stack walls (AP 938c8d91, fused norm, DS c8bce3196, 8K budget, uncapped): converged searches from jobs
# 20261208T010545Z (Qwen3.5-9B gc and offload) and 20261208T144951Z (everything else here). Qwen3 gc and offload are not
# re-searched; the fused norm does not apply to Qwen3, and their 2026-11-15 walls still pass on this stack.
WALL_NOW = {
    "Qwen3.5-4B":  {"gc": 270336, "offload": 688128, "tiling": 368640, "tiling_offload": 1988438},
    "Qwen3-4B":    {"tiling": 603192, "tiling_offload": 2601768},
    "Qwen3-8B":    {"tiling": 364544, "tiling_offload": 1569792},
    "Qwen3.5-9B":  {"gc": 180224, "offload": 591872, "tiling": 212992, "tiling_offload": 1261568},
    "Qwen3.5-27B": {"gc": 51200, "offload": 290960, "tiling": 57344, "tiling_offload": 708608},
    "Qwen3-32B":   {"tiling": 106496, "tiling_offload": 816000},
}


# Latest wall per (model, arm): latest-stack searches, else the 2026-11-15 table (Qwen3 gc and offload). SOURCE records which.
WALL_LATEST = {}
SOURCE = {}
for m in WALL_NOV15:
    WALL_LATEST[m] = {}
    SOURCE[m] = {}
    for a in ARMS:
        if a in WALL_NOW.get(m, {}):
            WALL_LATEST[m][a] = WALL_NOW[m][a]
            SOURCE[m][a] = "latest stack"
        else:
            WALL_LATEST[m][a] = WALL_NOV15[m][a]
            SOURCE[m][a] = "2026-11-15"

def dagger(model, arm):
    return model.startswith("Qwen3.5") and WALL_LATEST[model][arm] > 524_288


def fmt_tokens(n):
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M".replace(".00M", "M")
    return f"{n / 1000:.0f}k"

def svg_text(x, y, s, size=12, color=TEXT, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}" font-family="system-ui, sans-serif">{escape(s)}</text>')

def legend(x, y):
    out, cx = [], x
    for arm in ARMS:
        out.append(f'<rect x="{cx:.1f}" y="{y - 9:.1f}" width="12" height="12" rx="2" fill="{COLOR[arm]}"/>')
        out.append(svg_text(cx + 18, y + 1, LABEL[arm], 12, TEXT2))
        cx += 18 + 8 * len(LABEL[arm]) + 22
    return "".join(out)

def speed_chart():
    left, plot_w, top = 170, 600, 62
    xmax = 1.3
    row_h = 4 * 17 + 14
    height = top + row_h * len(MODELS) + 46
    width = left + plot_w + 90
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-labelledby="speed-title speed-desc">',
             f'<title id="speed-title">Step time relative to gc, by model and arm</title>',
             f'<desc id="speed-desc">Bars show mean 8K-budget step time divided by gc step time, for each model and arm.</desc>',
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             svg_text(10, 22, "Step time relative to gc (8K token budget, single rank)", 15, TEXT, weight="bold"),
             legend(left, 44)]
    xscale = lambda v: left + v / xmax * plot_w
    for t in [0, 0.25, 0.5, 0.75, 1.0, 1.25]:
        x = xscale(t)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + row_h * len(MODELS)}" stroke="{GRID}"/>')
        parts.append(svg_text(x, top + row_h * len(MODELS) + 16, f"{t:.2f}×", 11, TEXT2, "middle"))
    x1 = xscale(1.0)
    parts.append(f'<line x1="{x1:.1f}" y1="{top - 6}" x2="{x1:.1f}" y2="{top + row_h * len(MODELS)}" '
                 f'stroke="{TEXT2}" stroke-dasharray="4 3"/>')
    for i, model in enumerate(MODELS):
        y0 = top + i * row_h
        parts.append(svg_text(left - 12, y0 + 2 * 17 + 4, model, 13, TEXT, "end"))
        for j, arm in enumerate(ARMS):
            ratio = STEP[model][arm] / STEP[model]["gc"]
            y = y0 + j * 17
            w = xscale(ratio) - left
            parts.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="14" rx="3" fill="{COLOR[arm]}">'
                         f'<title>{model} {LABEL[arm]}: {STEP[model][arm]:.1f} s, {ratio:.3f}× gc</title></rect>')
            parts.append(svg_text(left + w + 6, y + 11, f"{ratio:.2f}×", 11, TEXT2))
    parts.append("</svg>")
    return "".join(parts)

def seqlen_chart():
    left, plot_w, top = 170, 600, 62
    xmax = 2.9e6
    xs = lambda n: left + n / xmax * plot_w
    row_h = 4 * 17 + 14
    height = top + row_h * len(MODELS) + 46
    width = left + plot_w + 170
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-labelledby="seq-title seq-desc">',
             f'<title id="seq-title">Max packed sequence length (tokens), by model and arm</title>',
             f'<desc id="seq-desc">Latest max sequence length per model and arm. Tiling arms are current-stack walls at the 8K budget; gc and offload are from the 2026-11-15 table.</desc>',
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             svg_text(10, 22, "Max packed sequence length (tokens, 1 GPU)", 15, TEXT, weight="bold"),
             legend(left, 44)]
    for t in [0, 500_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000]:
        x = xs(t)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + row_h * len(MODELS)}" stroke="{GRID}"/>')
        parts.append(svg_text(x, top + row_h * len(MODELS) + 16, fmt_tokens(t) if t else "0", 11, TEXT2, "middle"))
    for i, model in enumerate(MODELS):
        y0 = top + i * row_h
        parts.append(svg_text(left - 12, y0 + 2 * 17 + 4, model, 13, TEXT, "end"))
        for j, arm in enumerate(ARMS):
            n = WALL_LATEST[model][arm]
            y = y0 + j * 17
            w = xs(n) - left
            parts.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="14" rx="3" fill="{COLOR[arm]}">'
                         f'<title>{model} {LABEL[arm]}: {n:,} tokens ({SOURCE[model][arm]})</title></rect>')
            label = fmt_tokens(n) + ("†" if dagger(model, arm) else "") + ("‡" if (model, arm) in FAILS_NOW else "")
            rec = probe(model, arm)
            if rec:
                label += f"  ·  {rec['peak_gib']:.1f} GiB HBM"
            parts.append(svg_text(left + w + 6, y + 11, label, 11, TEXT2))
    parts.append("</svg>")
    return "".join(parts)

# Matching-gc length: the gc length of each model's cap-120 run (tokens per step = length, one row per step).
GC_LEN = {"Qwen3.5-4B": 229376, "Qwen3-4B": 425984, "Qwen3-8B": 278528, "Qwen3.5-9B": 147456,
          "Qwen3.5-27B": 40960, "Qwen3-32B": 73728}
# Step time (s) at each arm's max length: the 2026-11-15 AP table (handoff 9.11), except Qwen3.5 gc and offload, which are
# the mean of the 3 timed steps at the current-stack wall (_ap_q35_gc_offload_walls_20261204).
STEP_AT_WALL = {
    "Qwen3.5-4B":  {"gc": 41.33, "offload": 95.27, "tiling": 66.5, "tiling_offload": 312.4},
    "Qwen3-4B":    {"gc": 46.87, "offload": 110.13, "tiling": 66.1, "tiling_offload": 258.0},
    "Qwen3-8B":    {"gc": 66.07, "offload": 163.87, "tiling": 76.6, "tiling_offload": 251.8},
    "Qwen3.5-9B":  {"gc": 57.23, "offload": 120.43, "tiling": 73.1, "tiling_offload": 428.6},
    "Qwen3.5-27B": {"gc": 115.03, "offload": 242.14, "tiling": 114.9, "tiling_offload": 353.5},
    "Qwen3-32B":   {"gc": 151.93, "offload": 481.47, "tiling": 162.5, "tiling_offload": 555.1},
}
# Cells whose wall is not yet re-searched on the current stack. Empty since the Qwen3.5-27B gc and offload searches.
FAILS_NOW = set()

# One probe per (model, arm) at the latest wall on today's stack (job 20261207T162805Z: AP 938c8d91, fused norm, 8K):
# length, passed, peak allocated GiB (torch max_memory_allocated), host RSS GiB, mean step s of 3 timed steps.
_PROBE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "wall_probes_20261207.json")
PROBES = json.load(open(_PROBE_FILE)) if os.path.exists(_PROBE_FILE) else {}
# Passing probes at walls that moved in the latest-stack searches (jobs 20261208T010545Z and 20261208T144951Z), and the
# Qwen3.5-27B gc wall, whose 51,200 probe passed there (the 20261207 probe needed the 49,664 retry).
PROBES.setdefault("Qwen3.5-27B", {}).update({
    "gc": {"length": 51200, "passed": True, "failure": None, "peak_gib": 128.31, "host_rss_gib": 527, "step_s": 99.9},
    "offload": {"length": 290960, "passed": True, "failure": None, "peak_gib": 135.41, "host_rss_gib": 1047, "step_s": 234.35},
    "tiling_offload": {"length": 708608, "passed": True, "failure": None, "peak_gib": 134.75, "host_rss_gib": 1567,
                       "step_s": 540.49},
})
PROBES.setdefault("Qwen3-4B", {}).update({
    "tiling": {"length": 603192, "passed": True, "failure": None, "peak_gib": 136.8, "host_rss_gib": 74, "step_s": 57.57},
    "tiling_offload": {"length": 2601768, "passed": True, "failure": None, "peak_gib": 135.33, "host_rss_gib": 683,
                       "step_s": 216.93},
})
PROBES.setdefault("Qwen3.5-9B", {}).update({
    "gc": {"length": 180224, "passed": True, "failure": None, "peak_gib": 138015 / 1024, "host_rss_gib": 231, "step_s": 52.40},
    "offload": {"length": 591872, "passed": True, "failure": None, "peak_gib": 139263 / 1024, "host_rss_gib": 759,
                "step_s": 111.53},
})
HBM_GIB = 143155.9375 / 1024  # H200 memory visible to torch

def probe(model, arm):
    rec = PROBES.get(model, {}).get(arm)
    return rec if rec and rec["passed"] else None

def hbm_chart():
    left, plot_w, top = 170, 600, 62
    xmax = 150.0
    xs = lambda v: left + v / xmax * plot_w
    row_h = 4 * 17 + 14
    height = top + row_h * len(MODELS) + 46
    width = left + plot_w + 170
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-labelledby="hbm-title hbm-desc">',
             f'<title id="hbm-title">Peak HBM allocated at each arm\'s max length</title>',
             f'<desc id="hbm-desc">Peak torch-allocated GPU memory in GiB during the probe at each arm\'s latest wall, against the {HBM_GIB:.1f} GiB visible on an H200.</desc>',
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             svg_text(10, 22, "Peak HBM allocated at each arm's max length (GiB, H200)", 15, TEXT, weight="bold"),
             legend(left, 44)]
    for t in [0, 25, 50, 75, 100, 125, 150]:
        x = xs(t)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + row_h * len(MODELS)}" stroke="{GRID}"/>')
        parts.append(svg_text(x, top + row_h * len(MODELS) + 16, f"{t}", 11, TEXT2, "middle"))
    xc = xs(HBM_GIB)
    parts.append(f'<line x1="{xc:.1f}" y1="{top - 6}" x2="{xc:.1f}" y2="{top + row_h * len(MODELS)}" stroke="{TEXT2}" stroke-dasharray="4 3"/>')
    parts.append(svg_text(xc + 4, top - 10, f"{HBM_GIB:.1f} GiB", 11, TEXT2))
    for i, model in enumerate(MODELS):
        y0 = top + i * row_h
        parts.append(svg_text(left - 12, y0 + 2 * 17 + 4, model, 13, TEXT, "end"))
        for j, arm in enumerate(ARMS):
            y = y0 + j * 17
            rec = probe(model, arm)
            if not rec:
                parts.append(svg_text(left + 6, y + 11, "pending", 11, TEXT2))
                continue
            w = xs(rec["peak_gib"]) - left
            parts.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="14" rx="3" fill="{COLOR[arm]}">'
                         f'<title>{model} {LABEL[arm]}: {rec["peak_gib"]:.1f} GiB at {rec["length"]:,} tokens '
                         f'({rec["peak_gib"] / HBM_GIB * 100:.1f}% of HBM), host RSS {rec["host_rss_gib"]:.0f} GiB</title></rect>')
            parts.append(svg_text(left + w - 6, y + 11, f"{rec['peak_gib']:.1f} GiB @ {fmt_tokens(rec['length'])}", 11,
                                  TEXT, "end", "bold"))
    parts.append("</svg>")
    return "".join(parts)

def probe_table():
    rows = []
    for m in MODELS:
        for a in ARMS:
            rec = PROBES.get(m, {}).get(a)
            if not rec:
                rows.append(f"<tr><th>{escape(m)}</th><td>{escape(LABEL[a])}</td><td colspan='6'>pending</td></tr>")
                continue
            gc = probe(m, "gc")
            tps = rec["length"] / rec["step_s"] if rec["passed"] else None
            rel = f"{tps / (gc['length'] / gc['step_s']):.2f}×" if tps and gc else ""
            rows.append(f"<tr><th>{escape(m)}</th><td>{escape(LABEL[a])}</td><td>{rec['length']:,}</td>"
                        f"<td>{'pass' if rec['passed'] else escape(str(rec['failure']))}</td>"
                        f"<td>{rec['step_s']:.1f}</td><td>{tps:,.0f}</td><td>{rel}</td>"
                        f"<td>{rec['peak_gib']:.1f}</td><td>{rec['host_rss_gib']:.0f}</td></tr>")
    return ("<table><caption>Probes at each arm's latest wall, today's stack (AP 938c8d91, fused norm, 8K): step = mean of 3 timed steps; peak HBM = torch max allocated</caption>"
            "<thead><tr><th>Model</th><th>Arm</th><th>length</th><th>result</th><th>step s</th><th>tokens/s</th><th>× gc</th>"
            "<th>peak HBM GiB</th><th>host RSS GiB</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")

# HBM cost per 100Ki (102,400) tokens. Model shapes from the HF configs; text-model parameter counts from the safetensors headers
# (Qwen3.5 visual tower and MTP head excluded). Qwen3.5 runs fp32 parity, which keeps two bf16 [T, hidden] checkpoint
# boundaries per layer instead of one.
SHAPE = {  # hidden, layers, boundaries per layer, text params (B)
    "Qwen3.5-4B": (2560, 32, 2, 4.2058), "Qwen3-4B": (2560, 36, 1, 4.0225), "Qwen3-8B": (4096, 36, 1, 8.1907),
    "Qwen3.5-9B": (4096, 32, 2, 8.9538), "Qwen3.5-27B": (5120, 64, 2, 26.896), "Qwen3-32B": (5120, 64, 1, 32.7621),
}
# Qwen3.5-4B peaks at 229,376 tokens (job 20261207T000222Z), the second point for a measured two-point slope.
PEAK_229K_Q35_4B = {"gc": 116.48, "tiling": 90.01, "offload": 53.05, "tiling_offload": 24.38}

PER_TOKENS = 102400  # report HBM costs per 100Ki tokens

def boundary_gib_per_1k(model):
    hidden, layers, n, _ = SHAPE[model]
    return n * 2 * hidden * layers * PER_TOKENS / 2**30

def weights_gib(model):
    return SHAPE[model][3] * 1e9 * 2 / 2**30

def hbm_slope(model, arm):
    """(peak - bf16 weights) / length, GiB per 100Ki tokens, from the probe at the arm's wall."""
    rec = probe(model, arm)
    if not rec:
        return None
    return (rec["peak_gib"] - weights_gib(model)) / (rec["length"] / PER_TOKENS)

def measured_slope_q35_4b(arm):
    rec = probe("Qwen3.5-4B", arm)
    return (rec["peak_gib"] - PEAK_229K_Q35_4B[arm]) / ((rec["length"] - 229376) / PER_TOKENS)

def slope_chart():
    left, plot_w, top = 170, 600, 62
    xmax = 180
    xs = lambda v: left + v / xmax * plot_w
    row_h = 4 * 17 + 14
    height = top + row_h * len(MODELS) + 46
    width = left + plot_w + 150
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-labelledby="sl-title sl-desc">',
             f'<title id="sl-title">HBM cost per 100Ki tokens, by model and arm</title>',
             f'<desc id="sl-desc">GiB of GPU memory per 100Ki (102,400) tokens of packed sequence: peak at the wall minus bf16 weights, divided by length. A tick on each gc bar marks the checkpoint-boundary term.</desc>',
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             svg_text(10, 22, "HBM cost per 100Ki tokens (GiB): (peak at wall − bf16 weights) ÷ length", 15, TEXT, weight="bold"),
             legend(left, 44)]
    for t in [0, 30, 60, 90, 120, 150, 180]:
        x = xs(t)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + row_h * len(MODELS)}" stroke="{GRID}"/>')
        parts.append(svg_text(x, top + row_h * len(MODELS) + 16, f"{t}", 11, TEXT2, "middle"))
    for i, model in enumerate(MODELS):
        y0 = top + i * row_h
        parts.append(svg_text(left - 12, y0 + 2 * 17 + 4, model, 13, TEXT, "end"))
        b = boundary_gib_per_1k(model)
        for j, arm in enumerate(ARMS):
            y = y0 + j * 17
            v = hbm_slope(model, arm)
            if v is None:
                parts.append(svg_text(left + 6, y + 11, "pending", 11, TEXT2))
                continue
            w = xs(v) - left
            parts.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="14" rx="3" fill="{COLOR[arm]}">'
                         f'<title>{model} {LABEL[arm]}: {v:.1f} GiB per 100Ki tokens ({probe(model, arm)["length"]:,} tokens, '
                         f'{probe(model, arm)["peak_gib"]:.1f} GiB peak, {weights_gib(model):.1f} GiB weights)</title></rect>')
            parts.append(svg_text(left + w + 6, y + 11, f"{v:.1f}", 11, TEXT2))
            if arm == "gc":
                xb = xs(b)
                parts.append(f'<line x1="{xb:.1f}" y1="{y - 2}" x2="{xb:.1f}" y2="{y + 16}" stroke="{TEXT}" stroke-width="2">'
                             f'<title>checkpoint boundaries: {b:.1f} GiB per 100Ki tokens</title></line>')
    parts.append("</svg>")
    return "".join(parts)

# Component breakdown: one CUDA memory snapshot per (model, arm) at the model's gc length (latest stack, job on GPU 1,
# 2026-12-09), attributed by autorun/profile_components.py. Live bytes at the step-local peak, grouped into components.
# Weights and optimizer state are outside the snapshot; ZeRO gradient buffers are a fixed size per model.
COMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "components")
COMPONENTS = [  # name, colour
    ("checkpoint boundaries", "#4c6ef5"), ("GDN working set", "#12b886"), ("attention working set", "#7950f2"),
    ("MLP working set", "#fd7e14"), ("norm temporaries", "#fab005"), ("loss", "#e64980"),
    ("tiling glue", "#868e96"), ("other", "#ced4da"),
]
COMP_COLOR = dict(COMPONENTS)
_TAG = {"Qwen3.5-4B": "q35_4b", "Qwen3-4B": "q3_4b", "Qwen3-8B": "q3_8b", "Qwen3.5-9B": "q35_9b", "Qwen3.5-27B": "q35_27b",
        "Qwen3-32B": "q3_32b"}

def _component(comp, phase):
    if phase == "forward" and comp in ("norm", "mlp", "decoder_layer"):
        return "checkpoint boundaries"
    return {"gdn": "GDN working set", "full_attention": "attention working set", "mlp": "MLP working set",
            "norm": "norm temporaries", "lm_head_loss": "loss", "tiled_remat_glue": "tiling glue",
            "deepspeed": "ZeRO buffers"}.get(comp, "other")

def breakdown(model, arm):
    """{component: GiB live at the step peak}, the peak GiB and where it happened; None when not yet profiled."""
    path = os.path.join(COMP_DIR, f"{arm}_{_TAG[model]}.txt")
    if not os.path.exists(path):
        return None
    text = open(path).read()
    section = text.split("[live at the global peak, grouped by who allocated it]")[1].split("\n\n")[0]
    out = collections.Counter()
    for comp, phase, gib in re.findall(r"^\s+(\S+)\s+(\S+)\s+([\d.]+) GiB", section, re.M):
        out[_component(comp, phase)] += float(gib)
    m = re.search(r"step-local trace peak=([\d.]+) GiB.*?component=(\S+) phase=(\S+)", text)
    return out, float(m.group(1)), f"{m.group(2)} {m.group(3)}"

def component_chart():
    left, plot_w, top = 230, 560, 84
    xmax = 140
    xs = lambda v: left + v / xmax * plot_w
    row_h = 4 * 17 + 14
    height = top + row_h * len(MODELS) + 46
    width = left + plot_w + 70
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-labelledby="cb-title cb-desc">',
             f'<title id="cb-title">HBM cost per 100Ki tokens by component, at each model\'s gc length</title>',
             f'<desc id="cb-desc">Stacked bars: GiB per 100Ki tokens live at the step peak, by component, for each model and arm.</desc>',
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             svg_text(10, 22, "HBM cost per 100Ki tokens by component (GiB, live at the step peak, gc length)", 15, TEXT, weight="bold")]
    for k, (name, color) in enumerate(COMPONENTS):  # two rows of four
        cx, cy = 10 + (k % 4) * 205, 44 + (k // 4) * 18
        parts.append(f'<rect x="{cx}" y="{cy - 9}" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(svg_text(cx + 17, cy + 1, name, 11.5, TEXT2))
    for t in [0, 20, 40, 60, 80, 100, 120, 140]:
        x = xs(t)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + row_h * len(MODELS)}" stroke="{GRID}"/>')
        parts.append(svg_text(x, top + row_h * len(MODELS) + 16, f"{t}", 11, TEXT2, "middle"))
    for i, model in enumerate(MODELS):
        y0 = top + i * row_h
        parts.append(svg_text(left - 112, y0 + 2 * 17 + 4, model, 13, TEXT, "end"))
        for j, arm in enumerate(ARMS):
            y = y0 + j * 17
            parts.append(svg_text(left - 8, y + 11, LABEL[arm], 11, TEXT2, "end"))
            b = breakdown(model, arm)
            if b is None:
                parts.append(svg_text(left + 6, y + 11, "pending", 11, TEXT2))
                continue
            comps, peak, where = b
            scale = PER_TOKENS / GC_LEN[model]
            x = left
            for name, color in COMPONENTS:
                v = comps.get(name, 0) * scale
                if v <= 0:
                    continue
                w = max(xs(v) - left - 2, 0.5)
                parts.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="14" rx="2" fill="{color}">'
                             f'<title>{model} {LABEL[arm]}: {name} {v:.1f} GiB per 100Ki ({comps[name]:.2f} GiB at '
                             f'{GC_LEN[model]:,} tokens)</title></rect>')
                x += w + 2
            total = sum(v for k, v in comps.items() if k != "ZeRO buffers") * scale
            parts.append(svg_text(x + 4, y + 11, f"{total:.1f}", 11, TEXT2))
    parts.append("</svg>")
    return "".join(parts)

DENSE_MODELS = ["Qwen3-4B", "Qwen3-8B", "Qwen3-32B"]
GDN_MODELS = ["Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.5-27B"]

def component_rows(models):
    """[(model, arm, {component: GiB per 100Ki}, ZeRO GiB, peak-at)] for profiled cells, and the components that are
    nonzero in at least one of them (so a table shows no all-blank columns)."""
    rows, used = [], set()
    for m in models:
        scale = PER_TOKENS / GC_LEN[m]
        for a in ARMS:
            b = breakdown(m, a)
            if b is None:
                continue
            comps, peak, where = b
            per = {n: comps.get(n, 0) * scale for n, _ in COMPONENTS}
            used |= {n for n, v in per.items() if v >= 0.05}
            rows.append((m, a, per, comps.get("ZeRO buffers", 0), where))
    return rows, [n for n, _ in COMPONENTS if n in used]

def component_table_for(title, models):
    rows, cols = component_rows(models)
    head = "".join(f"<th>{escape(n)}</th>" for n in cols)
    body = []
    for m, a, per, zero, where in rows:
        cells = "".join(f"<td>{per[n]:.1f}</td>" for n in cols)
        body.append(f"<tr><th>{escape(m)}</th><td>{escape(LABEL[a])}</td>{cells}<td>{sum(per.values()):.1f}</td>"
                    f"<td>{zero:.1f}</td><td>{escape(where)}</td></tr>")
    return (f"<table><caption>{escape(title)}: HBM cost per 100Ki tokens by component (GiB), live at the step-local peak of one step at "
            "each model's gc length; ZeRO gradient buffers are a fixed size, in GiB, not per token; peak at = which component and phase "
            "was allocating at the peak</caption>"
            f"<thead><tr><th>Model</th><th>Arm</th>{head}<th>total per 100Ki</th><th>ZeRO buffers GiB</th><th>peak at</th></tr></thead>"
            "<tbody>" + "".join(body) + "</tbody></table>")

def component_table():
    return (component_table_for("Dense models (Qwen3: softmax attention in every layer)", DENSE_MODELS)
            + component_table_for("Hybrid GDN models (Qwen3.5: GatedDeltaNet with full attention every 4th layer)", GDN_MODELS))

def slope_table():
    head = "".join(f"<th>{escape(LABEL[a])}</th>" for a in ARMS)
    rows = []
    for m in MODELS:
        hidden, layers, n, params = SHAPE[m]
        b = boundary_gib_per_1k(m)
        vals = [hbm_slope(m, a) for a in ARMS]
        cells = "".join(f"<td>{v:.1f}</td>" if v is not None else "<td>pending</td>" for v in vals)
        off = hbm_slope(m, "offload")
        rows.append(f"<tr><th>{escape(m)}</th><td>{hidden:,} × {layers} × {n}</td><td>{b:.1f}</td><td>{weights_gib(m):.1f}</td>{cells}"
                    f"<td>{(hbm_slope(m, 'gc') - b):.1f}</td></tr>")
    meas = "".join(f"<td>{measured_slope_q35_4b(a):.1f}</td>" for a in ARMS)
    rows.append(f"<tr><th>Qwen3.5-4B, two-point</th><td colspan='3'>slope between 229,376 tokens and the wall</td>{meas}<td></td></tr>")
    return ("<table><caption>HBM cost per 100Ki (102,400) tokens (GiB). Boundary term = bf16 checkpoint boundaries per 100Ki tokens (2 B × hidden × layers × boundaries per layer); "
            "gc − boundary ≈ one layer's recompute + backward working set, which is also about what offload leaves on the GPU</caption>"
            f"<thead><tr><th>Model</th><th>hidden × layers × boundaries</th><th>boundary term</th><th>bf16 weights GiB</th>{head}<th>gc − boundary</th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table>")

def tok_per_s_matching_gc():
    return {m: {a: GC_LEN[m] / STEP[m][a] for a in ARMS} for m in MODELS}

def tok_per_s_at_max():
    """Today's probe (its length / its step) where it passed, else the latest wall / 2026-11-15 step time."""
    out = {}
    for m in MODELS:
        out[m] = {}
        for a in ARMS:
            rec = probe(m, a)
            if rec:
                out[m][a] = rec["length"] / rec["step_s"]
            else:
                step = STEP_AT_WALL[m][a]
                out[m][a] = (WALL_LATEST[m][a] / step) if step else None
    return out

def tok_chart(title, desc, values, xmax_hint, note_missing=True):
    left, plot_w, top = 170, 600, 62
    xmax = xmax_hint
    row_h = 4 * 17 + 14
    height = top + row_h * len(MODELS) + 46
    width = left + plot_w + 90
    xscale = lambda v: left + v / xmax * plot_w
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-labelledby="t-title t-desc">',
             f'<title id="t-title">{escape(title)}</title><desc id="t-desc">{escape(desc)}</desc>',
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             svg_text(10, 22, title, 15, TEXT, weight="bold"), legend(left, 44)]
    step = xmax / 5 if xmax >= 5 else 1
    ticks = [i * (xmax / 5) for i in range(6)]
    for t in ticks:
        x = xscale(t)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + row_h * len(MODELS)}" stroke="{GRID}"/>')
        parts.append(svg_text(x, top + row_h * len(MODELS) + 16, f"{t / 1000:.0f}k", 11, TEXT2, "middle"))
    for i, model in enumerate(MODELS):
        y0 = top + i * row_h
        parts.append(svg_text(left - 12, y0 + 2 * 17 + 4, model, 13, TEXT, "end"))
        for j, arm in enumerate(ARMS):
            y = y0 + j * 17
            v = values[model][arm]
            if v is None:
                parts.append(svg_text(left + 6, y + 11, "not reported", 11, TEXT2))
                continue
            w = xscale(v) - left
            parts.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="14" rx="3" fill="{COLOR[arm]}">'
                         f'<title>{model} {LABEL[arm]}: {v:,.0f} tokens/s</title></rect>')
            mark = "*" if "max length" in title and not probe(model, arm) else ""
            parts.append(svg_text(left + w + 6, y + 11, f"{v / 1000:.1f}k{mark}", 11, TEXT2))
    parts.append("</svg>")
    return "".join(parts)

def tok_charts():
    a = tok_per_s_matching_gc()
    b = tok_per_s_at_max()
    xmax_a = max(v for m in a for v in a[m].values()) * 1.15
    xmax_b = max(v for m in b for v in b[m].values() if v) * 1.15
    chart_a = tok_chart("Tokens/s at the matching gc length (8K, current stack)",
                        "Tokens per second at each model's gc length, for each arm.", a, xmax_a)
    chart_b = tok_chart("Tokens/s at each arm's max length (today's probes; * = 2026-11-15 step time)",
                        "Tokens per second at each arm's max length: today's probe where available, else the 2026-11-15 step time.", b, xmax_b)
    return chart_a, chart_b


# Forward-backward profile, Qwen3.5-4B, 229,376 tokens, 8K budget (job 20261204T134952Z, two repeats per arm):
# (unprofiled fwd_bwd s per repeat, unprofiled optimizer-step s per repeat, GPU busy s, GPU idle s from one profiled step).
FWD_LEN = 229376
FWD = {
    "gc":             ([20.65, 20.59], [11.48, 11.40], 20.43, 0.22),
    "offload":        ([21.25, 21.23], [10.75, 13.02], 21.08, 0.23),
    "tiling":         ([24.55, 24.41], [11.39, 11.48], 23.37, 1.42),
    "tiling_offload": ([25.61, 25.58], [10.98, 11.05], 24.97, 1.22),
}

def fwd_mean(arm):
    v = FWD[arm][0]
    return sum(v) / len(v)

def fwd_chart():
    left, plot_w, top = 170, 600, 62
    xmax = 30.0
    xs = lambda v: left + v / xmax * plot_w
    height = top + 4 * 30 + 46
    width = left + plot_w + 140
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-labelledby="fb-title fb-desc">',
             f'<title id="fb-title">Forward-backward time by arm, Qwen3.5-4B</title>',
             f'<desc id="fb-desc">Unprofiled forward-backward seconds per step at 229,376 tokens, mean of two repeats, with ratio to gc.</desc>',
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             svg_text(10, 22, "Forward-backward time, Qwen3.5-4B (229,376 tokens, 8K budget)", 15, TEXT, weight="bold"),
             legend(left, 44)]
    for t in [0, 5, 10, 15, 20, 25, 30]:
        x = xs(t)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + 4 * 30}" stroke="{GRID}"/>')
        parts.append(svg_text(x, top + 4 * 30 + 16, f"{t} s", 11, TEXT2, "middle"))
    base = fwd_mean("gc")
    for j, arm in enumerate(ARMS):
        y = top + j * 30
        v = fwd_mean(arm)
        w = xs(v) - left
        tokens_per_s = FWD_LEN / v
        parts.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="22" rx="3" fill="{COLOR[arm]}">'
                     f'<title>{LABEL[arm]}: {v:.2f} s fwd_bwd ({FWD[arm][0][0]:.2f}, {FWD[arm][0][1]:.2f}), '
                     f'{v / base:.3f}× gc, {tokens_per_s:,.0f} tokens/s</title></rect>')
        parts.append(svg_text(left - 12, y + 16, LABEL[arm], 13, TEXT, "end"))
        parts.append(svg_text(left + w + 6, y + 16, f"{v:.1f} s  ({v / base:.2f}×, {tokens_per_s / 1000:.1f}k tok/s)", 11, TEXT2))
    parts.append("</svg>")
    return "".join(parts)

def fwd_table():
    base = fwd_mean("gc")
    rows = []
    for arm in ARMS:
        fb, st, busy, idle = FWD[arm]
        v = fwd_mean(arm)
        rows.append(f"<tr><th>{escape(LABEL[arm])}</th><td>{fb[0]:.2f} / {fb[1]:.2f}</td><td>{v / base:.3f}×</td>"
                    f"<td>{FWD_LEN / v:,.0f}</td><td>{busy:.1f}</td><td>{idle:.1f}</td><td>{st[0]:.1f} / {st[1]:.1f}</td></tr>")
    return ("<table><caption>Qwen3.5-4B, 229,376 tokens, 8K budget: forward-backward (two repeats), ratio to gc, tokens/s, GPU busy and idle in one profiled step, and optimizer step</caption>"
            "<thead><tr><th>Arm</th><th>fwd_bwd s (rep1 / rep2)</th><th>× gc</th><th>tokens/s</th><th>GPU busy s</th><th>GPU idle s</th>"
            "<th>optimizer step s</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")

# Token budget 16K vs 8K, eager norm (job 20261206T062314Z). Step s at the gc length: mean of 3 timed steps.
STEP_16K = {
    "Qwen3.5-4B":  {"tiling": 36.43, "tiling_offload": 37.46},
    "Qwen3-4B":    {"tiling": 44.38, "tiling_offload": 45.19},
    "Qwen3-8B":    {"tiling": 61.70, "tiling_offload": 61.40},
    "Qwen3.5-9B":  {"tiling": 54.03, "tiling_offload": 55.11},
    "Qwen3.5-27B": {"tiling": 108.79, "tiling_offload": 111.29},
    "Qwen3-32B":   {"tiling": 146.01, "tiling_offload": 143.73},
}
# 16K walls. Tiling: all six converged. Tiling+offload: two converged; the other four aborted on host OOM (Ray killed the
# worker at ~1.81 of 1.9 TB) after passing at the 8K wall and failing 12-25% above it, so they are bounds.
WALL_16K = {
    "Qwen3.5-4B":  {"tiling": 368640, "tiling_offload": "≥1,988,438, <2,234,198"},
    "Qwen3-4B":    {"tiling": 603192, "tiling_offload": "≥2,569,000, <3,211,250"},
    "Qwen3-8B":    {"tiling": 364544, "tiling_offload": "≥1,569,792, <1,962,240"},
    "Qwen3.5-9B":  {"tiling": 212992, "tiling_offload": "≥1,261,568, <1,417,216"},
    "Qwen3.5-27B": {"tiling": 57344, "tiling_offload": 618496},
    "Qwen3-32B":   {"tiling": 106496, "tiling_offload": 816000},
}

def budget_table():
    rows = []
    for m in MODELS:
        cells = []
        for a in ("tiling", "tiling_offload"):
            r = STEP_16K[m][a] / STEP[m][a]
            w16, w8 = WALL_16K[m][a], WALL_NOW[m][a]
            wtxt = f"{w16:,} ({w16 / w8:.3f}×)" if isinstance(w16, int) else w16
            cells.append(f"<td>{STEP_16K[m][a]:.1f} s ({r:.3f}×)</td><td>{wtxt}</td>")
        rows.append(f"<tr><th>{escape(m)}</th>{''.join(cells)}</tr>")
    return ("<table><caption>Token budget 16K (eager norm, job 20261206) against the 8K latest-stack step times and walls, so the ratios mix the budget change with the fused norm. Tiling + offload walls given as a range are bounds from searches aborted on host OOM. Qwen3.5-27B tiling + offload reached 708,608 at 8K on the latest stack, above the 16K eager-norm 618,496</caption>"
            "<thead><tr><th>Model</th><th>tiling step</th><th>tiling wall</th><th>tiling + offload step</th>"
            "<th>tiling + offload wall</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


# Fused Triton add + RMSNorm (ARCTIC_FUSED_ADD_RMS_NORM=1, AP 7d4e1865), Qwen3.5-4B, 229,376 tokens, 8K budget
# (job 20261207T000222Z, two repeats each): unprofiled fwd_bwd s eager, fused; peak allocated GiB (same both ways).
FUSED = {
    "gc":             ([20.25, 20.24], [17.81, 17.81], 116.48),
    "offload":        ([20.87, 20.88], [18.47, 18.43], 53.05),
    "tiling":         ([23.79, 23.77], [20.56, 20.51], 90.01),
    "tiling_offload": ([25.35, 25.36], [22.22, 22.20], 24.38),
}
# Tiling with the fused norm (one run each, jobs 20261207T12-14): fwd_bwd s, peak allocated GiB, kernels.
TILING_VARIANTS = [
    ("8K, norm chunked (7d4e1865)", 20.54, 90.01, 300249),
    ("8K, norm unchunked (938c8d91)", 20.14, 90.01, 272070),
    ("16K, unchunked", 19.79, 90.01, 169094),
    ("32K, unchunked", 19.70, 90.01, 123409),
    ("8K, unchunked, forward untiled", 20.62, 108.00, 186238),
    ("16K, unchunked, forward untiled", 19.74, 108.00, 128606),
    ("32K, unchunked, forward untiled", 19.65, 108.00, 103225),
]

def fused_chart():
    left, plot_w, top = 170, 600, 62
    xmax = 30.0
    xs = lambda v: left + v / xmax * plot_w
    pair_h = 2 * 17 + 14
    height = top + 4 * pair_h + 46
    width = left + plot_w + 160
    parts = [f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" '
             f'aria-labelledby="fu-title fu-desc">',
             f'<title id="fu-title">Forward-backward time with the eager and the fused norm, Qwen3.5-4B</title>',
             f'<desc id="fu-desc">For each arm, unprofiled forward-backward seconds with the eager norm (light bar) and the fused Triton norm (solid bar), mean of two repeats.</desc>',
             f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
             svg_text(10, 22, "Forward-backward time: eager vs fused norm, Qwen3.5-4B (229,376 tokens, 8K)", 15, TEXT, weight="bold"),
             legend(left, 44)]
    for t in [0, 5, 10, 15, 20, 25, 30]:
        x = xs(t)
        parts.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{top + 4 * pair_h}" stroke="{GRID}"/>')
        parts.append(svg_text(x, top + 4 * pair_h + 16, f"{t} s", 11, TEXT2, "middle"))
    base = sum(FUSED["gc"][1]) / 2
    for j, arm in enumerate(ARMS):
        y0 = top + j * pair_h
        parts.append(svg_text(left - 12, y0 + 20, LABEL[arm], 13, TEXT, "end"))
        eager, fused, peak = FUSED[arm]
        for k, (name, vals, opacity) in enumerate((("eager", eager, 0.4), ("fused", fused, 1.0))):
            v = sum(vals) / 2
            y = y0 + k * 17
            w = xs(v) - left
            parts.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="14" rx="3" fill="{COLOR[arm]}" fill-opacity="{opacity}">'
                         f'<title>{LABEL[arm]}, {name} norm: {v:.2f} s ({vals[0]:.2f}, {vals[1]:.2f}), {v / base:.3f}× fused gc, peak {peak:.1f} GiB</title></rect>')
            extra = f", {v / base:.2f}× gc" if name == "fused" else ""
            parts.append(svg_text(left + w + 6, y + 11, f"{name} {v:.2f} s{extra}", 11, TEXT2))
    parts.append("</svg>")
    return "".join(parts)

def fused_tables():
    rows = []
    for arm in ARMS:
        eager, fused, peak = FUSED[arm]
        e, f = sum(eager) / 2, sum(fused) / 2
        rows.append(f"<tr><th>{escape(LABEL[arm])}</th><td>{e:.2f}</td><td>{f:.2f}</td><td>{f - e:+.2f} ({(f - e) / e * 100:+.1f}%)</td>"
                    f"<td>{f / (sum(FUSED['gc'][1]) / 2):.3f}×</td><td>{peak:.2f}</td></tr>")
    base = sum(FUSED["gc"][1]) / 2
    vrows = "".join(f"<tr><th>{escape(n)}</th><td>{v:.2f}</td><td>{v / base:.3f}×</td><td>{pk:.2f}</td><td>{k:,}</td></tr>"
                    for n, v, pk, k in TILING_VARIANTS)
    return ("<table><caption>Fused Triton add + RMSNorm, Qwen3.5-4B, 229,376 tokens, 8K budget: forward-backward s (mean of two repeats) and peak allocated GiB (unchanged by the fused norm)</caption>"
            "<thead><tr><th>Arm</th><th>eager s</th><th>fused s</th><th>change</th><th>× fused gc</th><th>peak GiB</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>"
            "<table><caption>Tiling with the fused norm: budget, norm chunking and forward tiling (one run each); × gc is against fused gc, 17.81 s</caption>"
            "<thead><tr><th>Tiling config</th><th>fwd_bwd s</th><th>× gc</th><th>peak GiB</th><th>kernels</th></tr></thead><tbody>"
            + vrows + "</tbody></table>")


def tables():
    head = "".join(f"<th>{escape(LABEL[a])}</th>" for a in ARMS)
    speed_rows = []
    for model in MODELS:
        cells = "".join(f"<td>{STEP[model][a] / STEP[model]['gc']:.3f}× ({STEP[model][a]:.1f} s)</td>" for a in ARMS)
        speed_rows.append(f"<tr><th>{escape(model)}</th>{cells}</tr>")
    wall_rows = []
    for model in MODELS:
        cells = []
        for a in ARMS:
            v = f"{WALL_LATEST[model][a]:,}" + ("†" if dagger(model, a) else "") + ("‡" if (model, a) in FAILS_NOW else "")
            cells.append(f"<td>{v} <span class='src'>({ 'latest' if SOURCE[model][a] == 'latest stack' else '11-15' })</span></td>")
        wall_rows.append(f"<tr><th>{escape(model)}</th>{''.join(cells)}</tr>")
    return (f"<table><caption>Step time at 8K budget at each model's gc length: ratio to gc (seconds), latest stack</caption><thead><tr><th>Model</th>{head}</tr></thead>"
            f"<tbody>{''.join(speed_rows)}</tbody></table>" + fwd_table() +
            f"<table><caption>Latest max sequence length (tokens): latest = search on the latest stack (AP 938c8d91, fused norm), 11-15 = 2026-11-15 table (Qwen3 gc and offload, which still pass on the latest stack)</caption>"
            f"<thead><tr><th>Model</th>{head}</tr></thead><tbody>{''.join(wall_rows)}</tbody></table>" + budget_table())

CSS = f"""
body {{ background:{SURFACE}; color:{TEXT}; font-family: system-ui, sans-serif; margin: 24px; max-width: 980px; }}
h1 {{ font-size: 20px; margin: 0 0 4px; }}
p.note {{ color:{TEXT2}; font-size: 13px; line-height: 1.45; margin: 6px 0 14px; }}
figure {{ margin: 18px 0; }}
figcaption {{ color:{TEXT2}; font-size: 12.5px; margin-top: 6px; }}
table {{ border-collapse: collapse; font-size: 12.5px; margin: 10px 0 18px; }}
caption {{ text-align:left; color:{TEXT2}; padding-bottom: 4px; }}
th, td {{ border-bottom: 1px solid {GRID}; padding: 4px 10px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
"""

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>AP SFT: speed and max sequence length by arm and model</title>
<style>{CSS}</style></head><body>
<h1>AP SFT: speed and max sequence length by arm and model</h1>
<p class="note">Qwen3-family models, one H200 per run. Arms: gc (gradient checkpointing), tiling (packed-sequence tiled remat with tile-forward),
offload (Arctic activation offload), tiling + offload. Latest stack: AP stas/tiled-act 938c8d91 with the fused norm (ARCTIC_FUSED_ADD_RMS_NORM=1), DS c8bce3196, 8K token budget,
single rank, one probe per cell (mean of 3 timed steps). Walls are maximum packed lengths from searches on the latest stack, except the Qwen3 gc and offload walls,
which are from the 2026-11-15 AP table and still pass on the latest stack. † marks walls that rely on the causal-conv1d split above 524,288 tokens.</p>
<figure>{speed_chart()}<figcaption>Latest stack (job 20261208T144951Z), at each model's gc length. Bars start at zero; the dashed line is gc. Hover a bar for seconds per step. Full steps include the CPU optimizer step, so on the 27B and 32B models ratios within about ±3% are noise.</figcaption></figure>
<figure>{fwd_chart()}<figcaption>Eager norm (job 20261204). Unprofiled forward-backward only (excludes the CPU optimizer step), mean of two repeats; hover for each repeat. Qwen3.5-4B is the only model profiled this way.</figcaption></figure>
<figure>{fused_chart()}<figcaption>Light bar = eager norm, solid bar = fused Triton norm (ARCTIC_FUSED_ADD_RMS_NORM=1, stas/tiled-act 7d4e1865, norm chunked for the tiling arms). Every arm gains 12-14%; peak memory is unchanged. With norm chunking off (938c8d91) tiling drops further to 20.14 s, and a 32K budget to 19.70 s (1.106× gc). The remaining ~1.8 s is mostly a third mixer forward (the layer checkpoint recompute plus the per-tile recompute), independent of tile count.</figcaption></figure>
{fused_tables()}
<figure>{seqlen_chart()}<figcaption>Bars start at zero. Labels add the peak HBM allocated in today's probe at that length. Hover a bar for the exact wall and its source. Walls that moved on the latest stack: Qwen3.5-9B gc 172,032 → 180,224 and offload 493,568 → 591,872; Qwen3.5-27B offload 250,000 → 290,960 and tiling + offload 536,576 → 708,608; Qwen3-4B tiling 595,000 → 603,192 and tiling + offload 2,569,000 → 2,601,768. The rest were re-searched and held. Qwen3 gc and offload are from the 2026-11-15 table.</figcaption></figure>
<figure>{tok_charts()[0]}<figcaption>Tokens per second = gc length ÷ step time, at each model's gc length from the speed job (single rank, 8K).</figcaption></figure>
<figure>{tok_charts()[1]}<figcaption>Tokens per second = probe length ÷ mean step time (3 timed steps, optimizer step included), from one probe per cell at the latest wall on today's stack (AP 938c8d91, fused norm, 8K). Cells marked * are not yet probed and use the 2026-11-15 step time; cells whose wall moved use the passing probe at the new wall.</figcaption></figure>
<figure>{hbm_chart()}<figcaption>Peak torch-allocated HBM during the same probes; the dashed line is the {HBM_GIB:.1f} GiB an H200 exposes. Most walls peak within 2-6 GiB of it. All walls are re-searched on the latest stack except Qwen3 gc and offload. A low peak at a converged wall (Qwen3.5-27B gc 128.3 GiB, Qwen3-8B tiling + offload 126.0 GiB) means the next step up failed on a single large allocation, not that memory filled gradually. Hover for host RSS.</figcaption></figure>
{probe_table()}
<figure>{slope_chart()}<figcaption>GPU memory each arm needs per 100Ki (102,400) tokens of packed sequence, from today's wall probes: (peak − bf16 text weights) ÷ length. The black tick on each gc bar is the checkpoint-boundary term (2 B × hidden × layers, doubled for Qwen3.5's fp32 parity mode). Offload moves the boundaries to the host, so offload's slope is what's left: one layer's recompute + backward working set. Tiling shrinks that working set and leaves the boundaries, so it saves little where boundaries dominate (Qwen3.5-27B: 125 of gc's 156 GiB per 100Ki). Using weights as the fixed term ignores a few GiB of other fixed memory: on Qwen3.5-4B the slopes agree within 3% of the two-point measurement in the table below.</figcaption></figure>
{slope_table()}
<figure>{component_chart()}<figcaption>What the per-token cost is made of: one CUDA memory snapshot per model and arm at the model's gc length (latest stack), with the memory live at the step's peak grouped by the component that allocated it and scaled to 100Ki tokens. Checkpoint boundaries are the layer outputs (Qwen3) or the residual stream plus branch outputs (Qwen3.5 fp32 parity); only the layers whose boundaries are still live at the peak count, so arms that peak at different points of backward differ by a layer or two (e.g. Qwen3.5-4B: 30 layers live under gc, 31 under tiling). Tiled MLP is on in every arm, gc included. ZeRO gradient buffers are a fixed size per model and are left out of the bars (see the table); at short lengths they set the peak (Qwen3.5-27B). Weights and optimizer state are outside the snapshot.</figcaption></figure>
{component_table()}
{tables()}
</body></html>
"""

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ap_sft_arms_report.html"), "w") as f:
    f.write(html)
print("WROTE", len(html))
