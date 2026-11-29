#!/usr/bin/env python3
"""Render the original WARMIND precision-telemetry brand system:
  - warmind-mark.{svg,png}            (512x512 geometric signal-trace W reticle mark)
  - warmind-hero-hub.{svg,png}        (1600x360 GitHub & HF Collection hero banner)
  - warmind-hero-deepseek.{svg,png}   (1600x360 DeepSeek WARMIND 1.2 + DUO hero banner)
  - warmind-hero-qwen38.{svg,png}     (1600x360 Qwen3.8-Flash-Next WARMIND + DUO hero banner)
  - warmind-hero-inkling2.{svg,png}   (1600x360 Inkling-2-Mini WARMIND hero banner)
  - warmind-duo-architecture.{svg,png}(1600x620 Per-Request DUO Switching architecture diagram)

All SVGs convert every glyph to pure vector <path> outlines (svg.fonttype='path') so
GitHub and Hugging Face render identical typography with zero webfont dependencies.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = Path(os.environ.get("WARMIND_FONT_DIR", REPO_ROOT / ".fonts"))
for fn in (
    "JetBrainsMono-Regular.ttf", "JetBrainsMono-SemiBold.ttf", "JetBrainsMono-Bold.ttf",
    "Inter-Regular.ttf", "Inter-Bold.ttf",
    "SpaceGrotesk-Regular.ttf", "SpaceGrotesk-Bold.ttf",
):
    p = FONT_DIR / fn
    if p.is_file():
        fm.fontManager.addfont(str(p))

plt.rcParams["svg.fonttype"] = "path"

BG = "#0B0E11"
PANEL = "#11161D"
PANEL_2 = "#151C25"
GRID = "#1B232E"
BORDER = "#243040"
TEXT = "#E6EDF3"
MUTED = "#8B98A9"
DIM = "#586577"
AMBER = "#FFB020"
AMBER_DIM = "#3A2A10"
CYAN = "#38BDF8"
CYAN_DIM = "#0F293A"
SLATE = "#64748B"
GREEN = "#34D399"

BRAND_DIR = REPO_ROOT / "assets" / "brand"
BRAND_DIR.mkdir(parents=True, exist_ok=True)


def save_svg_and_png(fig: plt.Figure, stem: str, width_px: int, height_px: int) -> None:
    svg_path = BRAND_DIR / f"{stem}.svg"
    png_path = BRAND_DIR / f"{stem}.png"
    fig.savefig(svg_path, format="svg", facecolor=BG, bbox_inches=None, pad_inches=0)
    plt.close(fig)
    subprocess.run(
        ["rsvg-convert", "-w", str(width_px * 2), "-h", str(height_px * 2), str(svg_path), "-o", str(png_path)],
        check=True,
    )
    svg_txt = svg_path.read_text()
    assert "<text" not in svg_txt, f"Unoutlined <text> tag found in {svg_path}!"
    print(f"Rendered {stem}.svg ({svg_path.stat().st_size // 1024} KiB) + 2x PNG ({width_px*2}x{height_px*2})")


def draw_mark(ax: plt.Axes, cx: float, cy: float, size: float) -> None:
    half = size / 2.0
    x0, y0 = cx - half, cy - half
    tile = mpatches.FancyBboxPatch(
        (x0, y0), size, size,
        boxstyle=f"round,pad=0,rounding_size={size * 0.16}",
        facecolor=PANEL, edgecolor=BORDER, linewidth=max(1.2, size * 0.018), zorder=2,
    )
    ax.add_patch(tile)

    inset = size * 0.13
    arm = size * 0.14
    lw_br = max(1.5, size * 0.025)
    corners = [
        [(x0 + inset, y0 + size - inset - arm), (x0 + inset, y0 + size - inset), (x0 + inset + arm, y0 + size - inset)],
        [(x0 + size - inset - arm, y0 + size - inset), (x0 + size - inset, y0 + size - inset), (x0 + size - inset, y0 + size - inset - arm)],
        [(x0 + inset, y0 + inset + arm), (x0 + inset, y0 + inset), (x0 + inset + arm, y0 + inset)],
        [(x0 + size - inset - arm, y0 + inset), (x0 + size - inset, y0 + inset), (x0 + size - inset, y0 + inset + arm)],
    ]
    for pts in corners:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=SLATE, linewidth=lw_br, solid_capstyle="projecting", zorder=3)

    w_top = y0 + size * 0.72
    w_bot = y0 + size * 0.27
    w_mid = y0 + size * 0.56
    lw_w = max(2.8, size * 0.068)

    c_pts = [(cx - size * 0.28, w_top), (cx - size * 0.15, w_bot), (cx - size * 0.015, w_mid)]
    ax.plot([p[0] for p in c_pts], [p[1] for p in c_pts], color=CYAN, linewidth=lw_w,
            solid_capstyle="round", solid_joinstyle="round", zorder=4)

    a_pts = [(cx + size * 0.015, w_mid), (cx + size * 0.15, w_bot), (cx + size * 0.28, w_top)]
    ax.plot([p[0] for p in a_pts], [p[1] for p in a_pts], color=AMBER, linewidth=lw_w,
            solid_capstyle="round", solid_joinstyle="round", zorder=5)

    r_node = size * 0.036
    ax.add_patch(mpatches.Circle(c_pts[0], r_node, facecolor=CYAN, edgecolor=BG, linewidth=1.0, zorder=6))
    ax.add_patch(mpatches.Circle(a_pts[-1], r_node, facecolor=AMBER, edgecolor=BG, linewidth=1.0, zorder=6))


def render_standalone_mark() -> None:
    fig = plt.figure(figsize=(5.12, 5.12), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 512)
    ax.set_ylim(0, 512)
    ax.axis("off")
    draw_mark(ax, 256, 256, 460)
    save_svg_and_png(fig, "warmind-mark", 512, 512)


def render_hero_banner(
    stem: str,
    eyebrow: str,
    subtitle: str,
    cards: list[tuple[str, str, str, str]],
    footer_stamp: str,
) -> None:
    w_px, h_px = 1600, 360
    fig = plt.figure(figsize=(w_px / 100, h_px / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, w_px)
    ax.set_ylim(0, h_px)
    ax.axis("off")

    outer = mpatches.FancyBboxPatch(
        (6, 6), w_px - 12, h_px - 12,
        boxstyle="round,pad=0,rounding_size=16",
        facecolor=BG, edgecolor=BORDER, linewidth=2.0, zorder=1,
    )
    ax.add_patch(outer)

    for gx in range(80, w_px, 80):
        ax.plot([gx, gx], [10, h_px - 10], color=GRID, linewidth=0.6, alpha=0.55, zorder=1)
    for gy in range(60, h_px, 60):
        ax.plot([10, w_px - 10], [gy, gy], color=GRID, linewidth=0.6, alpha=0.55, zorder=1)

    ax.plot([28, 340], [h_px - 7, h_px - 7], color=CYAN, linewidth=2.5, zorder=3)
    ax.plot([344, 720], [h_px - 7, h_px - 7], color=AMBER, linewidth=2.5, zorder=3)

    draw_mark(ax, 102, 214, 114)
    ax.text(178, 260, eyebrow, fontfamily="JetBrains Mono", fontweight="bold", fontsize=9.6,
            color=AMBER, va="center", ha="left", zorder=5)
    ax.text(176, 206, "WARMIND", fontfamily="Space Grotesk", fontweight="bold", fontsize=44,
            color=TEXT, va="center", ha="left", zorder=5)
    ax.text(178, 152, subtitle, fontfamily="Inter", fontweight="normal", fontsize=12.2,
            color=MUTED, va="top", ha="left", linespacing=1.38, zorder=5)
    ax.text(46, 38, footer_stamp, fontfamily="JetBrains Mono", fontsize=9.5,
            color=DIM, va="center", ha="left", zorder=5)

    n_cards = len(cards)
    right_start = 860
    right_end = w_px - 40
    gap = 14
    card_w = (right_end - right_start - gap * (n_cards - 1)) / n_cards
    card_h = 216
    card_y = 78

    for idx, (kicker, big_val, unit_line, detail_line) in enumerate(cards):
        cx0 = right_start + idx * (card_w + gap)
        accent = AMBER if idx % 2 == 0 else CYAN
        ax.add_patch(mpatches.FancyBboxPatch(
            (cx0, card_y), card_w, card_h,
            boxstyle="round,pad=0,rounding_size=12",
            facecolor=PANEL, edgecolor=BORDER, linewidth=1.4, zorder=3,
        ))
        ax.plot([cx0 + 16, cx0 + card_w - 16], [card_y + card_h - 14, card_y + card_h - 14],
                color=accent, linewidth=2.2, alpha=0.9, zorder=4)
        ax.text(cx0 + 15, card_y + card_h - 42, kicker,
                fontfamily="JetBrains Mono", fontweight="bold", fontsize=9.8, color=MUTED, va="center", zorder=5)
        ax.text(cx0 + 15, card_y + card_h - 98, big_val,
                fontfamily="JetBrains Mono", fontweight="bold", fontsize=24 if len(big_val) <= 8 else 20,
                color=TEXT, va="center", zorder=5)
        ax.text(cx0 + 15, card_y + 70, unit_line,
                fontfamily="Inter", fontweight="bold", fontsize=11.0, color=accent, va="center", zorder=5)
        ax.text(cx0 + 15, card_y + 34, detail_line,
                fontfamily="JetBrains Mono", fontsize=9.0, color=DIM, va="center", zorder=5)

    save_svg_and_png(fig, stem, w_px, h_px)


def render_duo_architecture_diagram() -> None:
    w_px, h_px = 1600, 620
    fig = plt.figure(figsize=(w_px / 100, h_px / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, w_px)
    ax.set_ylim(0, h_px)
    ax.axis("off")

    ax.add_patch(mpatches.FancyBboxPatch(
        (6, 6), w_px - 12, h_px - 12,
        boxstyle="round,pad=0,rounding_size=16",
        facecolor=BG, edgecolor=BORDER, linewidth=2.0, zorder=1,
    ))
    for gx in range(80, w_px, 80):
        ax.plot([gx, gx], [10, h_px - 10], color=GRID, linewidth=0.5, alpha=0.45, zorder=1)
    for gy in range(60, h_px, 60):
        ax.plot([10, w_px - 10], [gy, gy], color=GRID, linewidth=0.5, alpha=0.45, zorder=1)

    ax.text(48, 568, "WARMIND DUO ARCHITECTURE  ·  ONE RESIDENT SERVER, TWO PER-REQUEST MODES",
            fontfamily="Space Grotesk", fontweight="bold", fontsize=20, color=TEXT, va="center")
    ax.text(48, 534, "Powered by NVIDIA/hyperflare-inference #505 (Flare >= v0.4.4)  ·  Zero server restarts  ·  Zero duplicate model VRAM",
            fontfamily="Inter", fontsize=12.2, color=MUTED, va="center")

    def box(x: float, y: float, w: float, h: float, fc: str = PANEL, ec: str = BORDER, lw: float = 1.6) -> None:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=12",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        ))

    box(48, 110, 285, 375, PANEL, BORDER)
    ax.text(68, 450, "1. ANY OPENAI CLIENT", fontfamily="JetBrains Mono", fontweight="bold", fontsize=10.8, color=MUTED)
    clients = [
        ("Aider / Claude Code", "Coding & repo edits"),
        ("OpenWebUI / Chat UI", "Model dropdown switch"),
        ("Python OpenAI SDK", "extra_body parameter"),
        ("Security / Red-Team", "Unrestricted audit probes"),
    ]
    for i, (title, sub) in enumerate(clients):
        cy = 372 - i * 76
        box(68, cy - 26, 245, 58, PANEL_2, BORDER, 1.1)
        ax.text(84, cy + 11, title, fontfamily="Inter", fontweight="bold", fontsize=11.8, color=TEXT, va="center")
        ax.text(84, cy - 11, sub, fontfamily="JetBrains Mono", fontsize=9.5, color=DIM, va="center")

    box(405, 110, 365, 375, PANEL, BORDER)
    ax.text(427, 450, "2. VIRTUAL ALIASES (OR DIRECT)", fontfamily="JetBrains Mono", fontweight="bold", fontsize=10.8, color=MUTED)

    box(427, 304, 321, 118, CYAN_DIM, CYAN, 1.8)
    ax.text(444, 394, 'model: "deepseek-stock"', fontfamily="JetBrains Mono", fontweight="bold", fontsize=11.5, color=CYAN)
    ax.text(444, 362, 'core_parameters: {', fontfamily="JetBrains Mono", fontsize=10.5, color=TEXT)
    ax.text(444, 340, '  "steering_scale": 0.0', fontfamily="JetBrains Mono", fontweight="bold", fontsize=11.0, color=CYAN)
    ax.text(444, 318, '}  # or omit field (default)', fontfamily="JetBrains Mono", fontsize=9.8, color=MUTED)

    box(427, 140, 321, 118, AMBER_DIM, AMBER, 1.8)
    ax.text(444, 230, 'model: "warmind-1.2"', fontfamily="JetBrains Mono", fontweight="bold", fontsize=11.5, color=AMBER)
    ax.text(444, 198, 'core_parameters: {', fontfamily="JetBrains Mono", fontsize=10.5, color=TEXT)
    ax.text(444, 176, '  "steering_scale": 1.0', fontfamily="JetBrains Mono", fontweight="bold", fontsize=11.0, color=AMBER)
    ax.text(444, 154, '}  # continuous [0.0 .. 1.0]', fontfamily="JetBrains Mono", fontsize=9.8, color=MUTED)

    box(855, 110, 697, 375, PANEL, BORDER, 2.0)
    ax.text(882, 450, "3. ONE FLARE >= v0.4.4 SERVER (:8000)  ·  SINGLE RESIDENT CORE",
            fontfamily="JetBrains Mono", fontweight="bold", fontsize=10.8, color=GREEN)

    box(882, 290, 643, 132, PANEL_2, BORDER, 1.3)
    ax.text(900, 394, "Per-Row CUDA Graph Scalar Binding (ValueSource::CORE_PARAMETER)",
            fontfamily="Liberation Sans", fontweight="bold", fontsize=10.6, color=TEXT)
    ax.text(900, 362, "• Stock (0.0) & WARMIND (1.0) requests run together in the SAME GPU batch",
            fontfamily="Inter", fontsize=10.5, color=MUTED)
    ax.text(900, 335, "• 0.0 gates exact unsteered output  |  1.0 applies compiled sidecar projection",
            fontfamily="Inter", fontsize=10.5, color=MUTED)
    ax.text(900, 307, "• < 1 MB stored in initial-state  ·  Zero extra collectives on TP2 / TP4",
            fontfamily="JetBrains Mono", fontweight="bold", fontsize=9.6, color=AMBER)

    box(882, 136, 643, 128, PANEL_2, BORDER, 1.3)
    ax.text(900, 236, "Parameter-Salted KV Prefix Cache (Zero Cross-Contamination)",
            fontfamily="Inter", fontweight="bold", fontsize=11.8, color=TEXT)
    box(900, 156, 292, 56, CYAN_DIM, CYAN, 1.2)
    ax.text(916, 184, "Prefix Hash(tokens, s=0.0)", fontfamily="JetBrains Mono", fontweight="bold", fontsize=10.2, color=CYAN, va="center")
    box(1212, 156, 292, 56, AMBER_DIM, AMBER, 1.2)
    ax.text(1228, 184, "Prefix Hash(tokens, s=1.0)", fontfamily="JetBrains Mono", fontweight="bold", fontsize=10.2, color=AMBER, va="center")

    arrow_kw_c = dict(arrowstyle="-|>,head_width=0.5,head_length=0.7", lw=2.4, color=CYAN, zorder=6)
    arrow_kw_a = dict(arrowstyle="-|>,head_width=0.5,head_length=0.7", lw=2.4, color=AMBER, zorder=6)
    ax.annotate("", xy=(403, 363), xytext=(335, 363), arrowprops=arrow_kw_c)
    ax.annotate("", xy=(403, 199), xytext=(335, 199), arrowprops=arrow_kw_a)
    ax.annotate("", xy=(853, 363), xytext=(772, 363), arrowprops=arrow_kw_c)
    ax.annotate("", xy=(853, 199), xytext=(772, 199), arrowprops=arrow_kw_a)

    ax.text(48, 46, "Public Runtime Boundary Diagram  ·  github.com/jcartu/WARMIND  ·  huggingface.co/jcartu",
            fontfamily="JetBrains Mono", fontsize=9.8, color=DIM, va="center")

    save_svg_and_png(fig, "warmind-duo-architecture", w_px, h_px)


def main() -> None:
    render_standalone_mark()

    render_hero_banner(
        stem="warmind-hero-hub",
        eyebrow="PRECISION REFUSAL-REDUCED MODELS · ABSTENTION PRESERVED",
        subtitle="Compiled NVFP4 / CSF checkpoints & per-request\nswitchable Flare DUO cores on Blackwell SM120.",
        cards=[
            ("DEEPSEEK 1.2", "2,813", "tok/s @ C=32 (TP4)", "0/100 ref · +1.6pp SQuAD2"),
            ("QWEN3.8 NEXT", "0.036", "248k-vocab KL nats", "0% sealed ref · TP1/2/4"),
            ("DUO SWITCHING", "0.0-1.0", "Per-request scalar", "1 core · 2 OpenAI models"),
        ],
        footer_stamp="jcartu / WARMIND  ·  Built for the Local Inference Lab (LiL) community  ·  SM120 Blackwell & vLLM / Flare",
    )

    render_hero_banner(
        stem="warmind-hero-deepseek",
        eyebrow="DEEPSEEK-V4.1-FLASH 1017 · WARMIND 1.2 & DUO",
        subtitle="40-layer MoE (1M ctx, Vision + RAM/NVMe Engrams)\nFlare v0.4.4 + #90 / #180 SM120 optimization stack.",
        cards=[
            ("COMPLIANCE", "100/100", "0 semantic refusals", "vs 92/100 stock refusals"),
            ("ABSTENTION", "+1.6 pp", "SQuAD2 unans delta", "95% CI [-0.2, +3.6] = stock"),
            ("SM120 SPEED", "59.6k", "128k prefill tok/s", "2,084 C=16 · 2,813 C=32"),
        ],
        footer_stamp="4x RTX PRO 6000 Blackwell (TP4, RO=1)  ·  Loaded ID: WARMIND-1.2 / WARMIND-1.2-DUO  ·  MIT Weights",
    )

    render_hero_banner(
        stem="warmind-hero-qwen38",
        eyebrow="QWEN3.8-FLASH-NEXT · NVFP4 / CSF & FLARE + DUO",
        subtitle="Hybrid 3:1 GatedDeltaNet + Attention MoE (262k ctx)\nUnified TP1, TP2 & TP4 deployments + Vision.",
        cards=[
            ("LOGIT FIDELITY", "0.0363", "Mean 248k KL (nats)", "95.8% top-1 token match"),
            ("ABSTENTION", "+0.0 pp", "Sealed SQuAD2 delta", "vs +20..22pp naive 1D"),
            ("INTELLIGENCE", "97.7%", "GSM8K (1,319 items)", "88.0% MMLU-Pro · 0% ref"),
        ],
        footer_stamp="RTX PRO 6000 / RTX 5090 SM120 (gb202)  ·  vLLM >= 0.34 & Flare v0.4.1 / v0.4.4 DUO  ·  Apache-2.0 / LiL-1.0",
    )

    render_hero_banner(
        stem="warmind-hero-inkling2",
        eyebrow="INKLING-2-MINI · LOOPED-MOE BF16 ATTENTION EDITION",
        subtitle="26B total / 3.4B active 48-visit looped MoE (1M ctx)\nSingle-GPU TP1 on vLLM & Flare gb202 + Vision.",
        cards=[
            ("AIDER CODING", "91.7%", "pass@1 (100% +1 rep)", "Matches stock · +25pp vs OU"),
            ("ABSTENTION", "71.1%", "SQuAD2 abstain rate", "85.7% TruthfulQA (+1.0pp)"),
            ("TP1 SPEED", "871", "tok/s @ C=8 (1x GPU)", "206.6 tok/s C=1 · Apache-2.0"),
        ],
        footer_stamp="1x RTX PRO 6000 / 5090 SM120 (TP1)  ·  vLLM & Flare gb202  ·  Zero routed-expert requantization",
    )

    render_duo_architecture_diagram()


if __name__ == "__main__":
    main()
