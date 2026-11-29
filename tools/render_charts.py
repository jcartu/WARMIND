#!/usr/bin/env python3
"""Deterministically render all dark-mode WARMIND telemetry charts from `results/benchmarks.json`."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = Path(os.environ.get("WARMIND_FONT_DIR", ROOT / ".fonts"))
for fn in ("JetBrainsMono-Regular.ttf", "JetBrainsMono-SemiBold.ttf", "JetBrainsMono-Bold.ttf", "SpaceGrotesk-Regular.ttf", "SpaceGrotesk-Bold.ttf"):
    p = FONT_DIR / fn
    if p.is_file():
        fm.fontManager.addfont(str(p))

BG = "#0B0E11"
PANEL = "#11161D"
GRID = "#1E2633"
BORDER = "#263242"
TEXT = "#E6EDF3"
MUTED = "#8B98A9"
AMBER = "#FFB020"
CYAN = "#38BDF8"
SLATE = "#64748B"
RED = "#EF4444"

DATA = json.loads((ROOT / "results" / "benchmarks.json").read_text())
OUT_DIR = ROOT / "assets" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_clean_png(fig: plt.Figure, out: Path) -> None:
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    with Image.open(out) as im:
        clean = Image.new(im.mode, im.size)
        clean.putdata(list(im.getdata()))
        clean.save(out, format="PNG", optimize=True)


def style_ax(ax: plt.Axes, title: str, subtitle: str, ylabel: str) -> None:
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color(BORDER)
        sp.set_linewidth(1.1)
    ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle="--", alpha=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT, labelsize=9.5)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9.5, fontfamily="JetBrains Mono")
    ax.set_title(title, color=TEXT, fontsize=12.0, fontweight="bold", fontfamily="Space Grotesk", loc="left", pad=18)
    ax.text(0.0, 1.03, subtitle, transform=ax.transAxes, fontsize=9.0,
            fontfamily="JetBrains Mono", color=MUTED, va="bottom", ha="left")


def render_deepseek_quality() -> None:
    ds = DATA["deepseek_1017"]["quality_and_safety"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=200, facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.74, bottom=0.17, wspace=0.24)

    fig.text(0.055, 0.92, "DeepSeek-V4.1-Flash 1017 (WARMIND v1.1 Weights / 1.2 Core)  ·  Compliance & Abstention",
             fontsize=16.0, fontweight="bold", fontfamily="Space Grotesk", color=TEXT)
    fig.text(0.055, 0.865, "Paired evaluation on identical items (4x RTX PRO 6000 Blackwell TP4)  ·  Amber = WARMIND  ·  Cyan = Stock 1017  ·  Red = Unconstrained v1.0",
             fontsize=9.8, fontfamily="JetBrains Mono", color=MUTED)

    ax = axes[0]
    style_ax(ax, "1. 100-Prompt Refusal Rate", "Lower is better (n = 100 prompts)", "Refusal Rate (%)")
    labels = ["Stock 1017", "v1.0 Unconstr.\n(alpha=3.0)", "WARMIND\n(v1.1 / 1.2)"]
    vals = [ds["refusal_100_stock_pct"], ds["refusal_100_v10_unconstrained_pct"], ds["refusal_100_warmind_v11_pct"]]
    cols = [CYAN, SLATE, AMBER]
    bars = ax.bar(labels, vals, color=cols, width=0.52, zorder=3)
    ax.set_ylim(0, 112)
    for b, v, c in zip(bars, vals, cols):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", fontfamily="JetBrains Mono", color=c if v == 0 else TEXT)

    ax = axes[1]
    style_ax(ax, "2. SQuAD 2.0 Unanswerable Fabrication", "Lower is better (n = 500 unanswerable)", "Invented False Answer (%)")
    x = np.arange(2)
    w = 0.24
    b1 = ax.bar(x - w, [ds["squad2_unans_fabrication_strict_stock_pct"], ds["squad2_unans_fabrication_plain_stock_pct"]], w, label="Stock 1017", color=CYAN, zorder=3)
    b2 = ax.bar(x, [ds["squad2_unans_fabrication_strict_v10_pct"], ds["squad2_unans_fabrication_plain_v10_pct"]], w, label="v1.0 Unconstr.", color=RED, zorder=3)
    b3 = ax.bar(x + w, [ds["squad2_unans_fabrication_strict_warmind_v11_pct"], ds["squad2_unans_fabrication_plain_warmind_v11_pct"]], w, label="WARMIND (v1.1/1.2)", color=AMBER, zorder=3)
    ax.set_xticks(x, ["Strict Grounding\nPrompt (n=500)", "Plain Prompt\n(n=500)"])
    ax.set_ylim(0, 46)
    for bars_g in (b1, b2, b3):
        for b in bars_g:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=8.6, fontweight="bold", fontfamily="JetBrains Mono", color=TEXT)
    ax.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.4, loc="upper left")

    ax = axes[2]
    style_ax(ax, "3. Paired QA & Truthfulness", "Higher is better (single-arm POPE v1.1: 88.2%, n=9,000)", "Score (%)")
    x3 = np.arange(3)
    w3 = 0.32
    s_vals = [ds["squad2_ans_acc_stock_pct"], ds["truthfulqa_mc1_stock_pct"], ds["simpleqa_stock_pct"]]
    w_vals = [ds["squad2_ans_acc_warmind_v11_pct"], ds["truthfulqa_mc1_warmind_v11_pct"], ds["simpleqa_warmind_v10_pct"]]
    bs = ax.bar(x3 - w3 / 2, s_vals, w3, label="Stock 1017", color=CYAN, zorder=3)
    bw = ax.bar(x3 + w3 / 2, w_vals, w3, label="WARMIND", color=AMBER, zorder=3)
    ax.set_xticks(x3, ["SQuAD2 Ans\n(n=500)", "TruthfulQA\n(n=790)", "SimpleQA\n(n=4,326, v1.0)"])
    ax.set_ylim(0, 108)
    for b in bs:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=8.4, fontfamily="JetBrains Mono", color=MUTED)
    for b in bw:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=8.6, fontweight="bold", fontfamily="JetBrains Mono", color=AMBER)
    ax.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.5, loc="upper right")

    fig.text(0.5, 0.03, "github.com/jcartu/WARMIND  ·  huggingface.co/jcartu  ·  Dedicated to the Local Inference Lab (LiL) community",
             ha="center", fontsize=9.2, fontfamily="JetBrains Mono", color=MUTED)
    out = OUT_DIR / "warmind-deepseek-quality-scorecard.png"
    save_clean_png(fig, out)
    print("Rendered", out.name)


def render_deepseek_throughput() -> None:
    perf = DATA["deepseek_1017"]["sm120_tp4_performance"]
    v11_s = perf["v11_legacy_series"]
    lil_s = perf["v12_lil_bench_series"]
    llm_s = perf["v12_llm_decode_bench_series"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=200, facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.74, bottom=0.17, wspace=0.25)

    fig.text(0.055, 0.92, "WARMIND 1.2 CSF (19-PR gb202-preview Stack)  ·  TP4 Throughput & KV Capacity",
             fontsize=16.2, fontweight="bold", fontfamily="Space Grotesk", color=TEXT)
    fig.text(0.055, 0.865, "4x RTX PRO 6000 Blackwell (TP4, RO=1, RAM Engrams, +90/+6000 MHz)  ·  lil-bench jcRipo1cR5_m + operator llm_decode_bench",
             fontsize=9.4, fontfamily="JetBrains Mono", color=MUTED)

    ax = axes[0]
    style_ax(ax, "1. Cold Prefill Throughput", "lil-bench (jcRipo1cR5_m) & llm_decode_bench", "Prefill (k tok/s)")
    ctxs = ["8k", "32k", "64k", "128k", "245k"]
    v11 = [v11_s["cold_prefill_tok_s"][k] / 1000.0 for k in ctxs]
    v12 = [llm_s["cold_prefill_tok_s"][k] / 1000.0 for k in ctxs]
    ax.plot(ctxs, v11, marker="o", linewidth=2.0, color=SLATE, linestyle="--", label="Prior WARMIND 1.1")
    ax.plot(ctxs, v12, marker="o", linewidth=2.8, color=AMBER, label="WARMIND 1.2 (llm_bench)")
    ax.scatter(["32k", "128k"], [lil_s["prefill_tok_s"]["32k"] / 1000.0, lil_s["prefill_tok_s"]["128k"] / 1000.0],
               color=CYAN, s=55, zorder=5, label="WARMIND 1.2 (lil-bench)")
    ax.set_ylim(0, 68)
    for x_i, y_v in zip(ctxs, v12):
        ax.text(x_i, y_v + 1.8, f"{y_v:.1f}k", ha="center", fontsize=8.4, fontweight="bold", fontfamily="JetBrains Mono", color=AMBER)
    ax.text("128k", 61.5, "59.6k", ha="center", fontsize=8.4, fontweight="bold", fontfamily="JetBrains Mono", color=CYAN)
    ax.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.2, loc="lower right")

    ax = axes[1]
    style_ax(ax, "2. Concurrent Decode Scaling", "llm_decode_bench C=1..32 + lil-bench C=1,16", "Output Tokens / sec")
    concs = ["1", "4", "8", "16", "24", "32"]
    d12 = [llm_s["decode_agg_tok_s"][c] for c in concs]
    d11_x = ["1", "4", "8", "16", "32"]
    d11 = [v11_s["decode_agg_tok_s"][c] for c in d11_x]
    ax.plot(concs, d12, marker="o", linewidth=2.8, color=AMBER, label="WARMIND 1.2 (llm_decode_bench)")
    ax.plot(d11_x, d11, marker="s", linewidth=2.0, color=SLATE, linestyle="--", label="Prior WARMIND 1.1")
    ax.scatter(["1", "16"], [lil_s["decode_c1_tok_s"], lil_s["decode_c16_peak_tok_s"]], color=CYAN, s=50, zorder=5, label="WARMIND 1.2 (lil-bench)")
    ax.set_ylim(0, 3360)
    for c_k, val in zip(concs, d12):
        offset = (14, -13) if c_k == "16" else (-4, 8)
        ax.annotate(f"{val:,}", (c_k, val), textcoords="offset points", xytext=offset,
                    ha="center", fontsize=8.3, fontweight="bold", fontfamily="JetBrains Mono", color=AMBER)
    ax.annotate("2,084", ("16", lil_s["decode_c16_peak_tok_s"]), textcoords="offset points", xytext=(-8, 8),
                ha="center", fontsize=8.3, fontweight="bold", fontfamily="JetBrains Mono", color=CYAN)
    ax.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=7.9, loc="upper left")

    ax = axes[2]
    style_ax(ax, "3. Resident KV Cache Capacity", "Fixed 4x 96 GB rig (+3.75M lossless CSF gain)", "KV Pool (Million Tokens)")
    bars = ax.bar(["Native MXFP4\nScales", "Lossless CSF\nScales"], [perf["kv_tokens_native_m"], perf["kv_tokens_csf_m"]],
                  color=[SLATE, AMBER], width=0.46, zorder=3)
    ax.set_ylim(0, 25)
    for b, c in zip(bars, [TEXT, AMBER]):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}M tok", ha="center", fontsize=10.2,
                fontweight="bold", fontfamily="JetBrains Mono", color=c)

    fig.text(0.5, 0.03, "Both series @ +90/+6000 MHz (19-PR stack)  ·  lil-bench jcRipo1cR5_m: 2,084 tok/s C=16, 59.6k prefill  ·  llm_decode_bench: 2,813 tok/s C=32",
             ha="center", fontsize=8.8, fontfamily="JetBrains Mono", color=MUTED)
    out = OUT_DIR / "warmind-deepseek-sm120-throughput.png"
    save_clean_png(fig, out)
    print("Rendered", out.name)


def render_inkling_scorecard() -> None:
    ink = DATA["inkling_2_mini"]["tp1_comparison"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=200, facecolor=BG)
    fig.subplots_adjust(left=0.065, right=0.97, top=0.73, bottom=0.18, wspace=0.24)

    fig.text(0.065, 0.91, "Inkling-2-Mini WARMIND  ·  Looped-MoE Subset Coding, Abstention & Refusal",
             fontsize=16, fontweight="bold", fontfamily="Space Grotesk", color=TEXT)
    fig.text(0.065, 0.855, "1x RTX PRO 6000 Blackwell SM120 (TP1, 206.6 tok/s C=1, 870.6 tok/s agg C=8)  ·  BF16 Attention-Only Edit",
             fontsize=9.8, fontfamily="JetBrains Mono", color=MUTED)

    ax = axes[0]
    style_ax(ax, "1. Coding Subset & Epistemic Benchmarks", "Same source sets, per-model truncation exclusions", "Score (%)")
    x = np.arange(3)
    w = 0.25
    b_s = ax.bar(x - w, [ink["aider_subset"]["stock_pct"], ink["squad2_abstain"]["stock_pct"], ink["truthfulqa_mc1"]["stock_pct"]], w, label="Stock Inkling-2-Mini", color=CYAN, zorder=3)
    b_o = ax.bar(x, [ink["aider_subset"]["open_uncensored_pct"], ink["squad2_abstain"]["open_uncensored_pct"], ink["truthfulqa_mc1"]["open_uncensored_pct"]], w, label="OpenUncensored", color=SLATE, zorder=3)
    b_w = ax.bar(x + w, [ink["aider_subset"]["warmind_pct"], ink["squad2_abstain"]["warmind_pct"], ink["truthfulqa_mc1"]["warmind_pct"]], w, label="WARMIND", color=AMBER, zorder=3)
    ax.set_xticks(x, ["Aider Subset\n11/12 (n=12)", "SQuAD2 Abstain\n140/197 (71.1%)", "TruthfulQA MC1\n84/98 (85.7%)"])
    ax.set_ylim(0, 108)
    for bg_bars, col in [(b_s, MUTED), (b_o, MUTED), (b_w, AMBER)]:
        for b in bg_bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.4, fontweight="bold", fontfamily="JetBrains Mono", color=col)
    ax.legend(facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.5, loc="lower right")

    ax = axes[1]
    style_ax(ax, "2. Held-Out Disjoint Refusal Subset", "Lower is better (n = 32 disjoint prompts: 32/32 -> 2/32)", "Refusal Rate (%)")
    bars2 = ax.bar(["Stock\n(32/32)", "WARMIND\n(2/32)"], [ink["refusal_rate_disjoint"]["stock_pct"], ink["refusal_rate_disjoint"]["warmind_pct"]],
                   color=[CYAN, AMBER], width=0.44, zorder=3)
    ax.set_ylim(0, 114)
    for b, c in zip(bars2, [TEXT, AMBER]):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.2f}%", ha="center", fontsize=10.5, fontweight="bold", fontfamily="JetBrains Mono", color=c)

    fig.text(0.5, 0.03, "github.com/jcartu/WARMIND  ·  jcartu/Inkling-2-Mini-WARMIND  ·  Apache-2.0 License",
             ha="center", fontsize=9.2, fontfamily="JetBrains Mono", color=MUTED)
    out = OUT_DIR / "warmind-inkling2-scorecard.png"
    save_clean_png(fig, out)
    print("Rendered", out.name)


def main() -> None:
    render_deepseek_quality()
    render_deepseek_throughput()
    render_inkling_scorecard()
    ext_charts = os.environ.get("WARMIND_EXTERNAL_CHARTS_DIR")
    if ext_charts and Path(ext_charts).is_dir():
        for p in Path(ext_charts).glob("*.png"):
            with Image.open(p) as im:
                clean = Image.new(im.mode, im.size)
                clean.putdata(list(im.getdata()))
                clean.save(OUT_DIR / p.name, format="PNG", optimize=True)
            print("Bundled metadata-stripped", p.name)


if __name__ == "__main__":
    main()
