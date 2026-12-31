"""Render Scheme A explanatory method figures (Fig. 1 & Fig. 2) in vector PDF + 300 DPI PNG."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures" / "method"
TRACE_PATH = ROOT / "data" / "m5_ablation" / "method_figure_traceability.json"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.edgecolor": "#CBD5E1",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#F8FAFC", ec="#334155", lw=1.4,
             title_color="#0F172A", sub_color="#334155", fontsize=9.2, subsize=7.9):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=subsize, color=sub_color, zorder=4, linespacing=1.28)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.5, style="-|>", rad=0.0, ls="-", zorder=2):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        mutation_scale=11,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def render_fig1() -> list[Path]:
    fig, ax = plt.subplots(figsize=(13.6, 5.6), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.955, "Fig. 1  End-to-End Causal Framework for Direction-Conditioned Heterogeneous Trajectory Prediction",
            ha="center", va="center", fontsize=11.4, fontweight="bold", color="#0F172A")
    ax.text(0.5, 0.910, r"Strict keyframe continuity (5 history $\rightarrow$ 12 future steps), first-frame causal origin, and non-circular synchronous interaction",
            ha="center", va="center", fontsize=8.4, color="#475569")

    # Column 1: Input & Causal Features
    draw_box(ax, 0.02, 0.58, 0.165, 0.24, "History & Real dt",
             r"$p_t^i\ (t=0..4),\ \Delta t_{1..4}$" + "\n" + r"Mask $M_i,\ c_i \in \{1,2,3\}$",
             fc="#EFF6FF", ec="#2563EB")
    draw_box(ax, 0.02, 0.20, 0.165, 0.25, r"Causal State $s_t^i$ (9D)",
             r"$\tilde{p}_t = p_t - p_0$ (no $t_0$ leak)" + "\n" + r"$v_t,\ a_t,\ |\Delta v|,\ \Delta\theta\ (v \geq 0.3)$",
             fc="#F8FAFC", ec="#475569")
    draw_arrow(ax, 0.1025, 0.572, 0.1025, 0.460, color="#2563EB")

    # Column 2: Class-Specific Encoder & Split
    draw_box(ax, 0.225, 0.58, 0.18, 0.24, "Class-Specific Encoder",
             r"3 disjoint banks $\phi_{c_i}$" + "\nVehicle / Ped / 2-Wheeler",
             fc="#FEF3C7", ec="#D97706")
    draw_box(ax, 0.225, 0.20, 0.18, 0.25, "Split Representations",
             r"Self motion $m_t^i$ (8D)" + "\n" + r"Sync source $e_t^i$ (8D)",
             fc="#FFFBEB", ec="#D97706")
    draw_arrow(ax, 0.193, 0.36, 0.217, 0.68, color="#475569", rad=-0.10, zorder=5)
    draw_arrow(ax, 0.315, 0.572, 0.315, 0.460, color="#D97706")

    # Column 3: Direction Interaction (top) & Base Input (bottom)
    draw_box(ax, 0.45, 0.56, 0.205, 0.26, "Direction Interaction\n(Radius R = 20 m)",
             r"Geom $g_t^{j\rightarrow i}$ ($\Delta p, \Delta v, d$) 5D" + "\n" + r"Pair $w_{q_{ji}}\ (q \in 0..8)$" + "\n" + r"Decay norm $\rightarrow z_t^i$ (8D)",
             fc="#ECFDF5", ec="#059669", fontsize=8.8, subsize=7.6)
    draw_box(ax, 0.45, 0.20, 0.205, 0.22, r"Base Input $x_t^i$ (4D)",
             r"First-frame rel pos $\tilde{p}_t^i$ + vel $v_t^i$" + "\n(concat route adds $m_t, z_t$)",
             fc="#F1F5F9", ec="#475569")

    # Clean unobstructed routing arrows from Col 1/2 to Col 3
    draw_arrow(ax, 0.413, 0.38, 0.442, 0.66, color="#059669", rad=-0.06, zorder=5)
    # Route x_t^i cleanly below Split Representations box so it never goes behind it
    draw_arrow(ax, 0.1025, 0.192, 0.552, 0.192, color="#475569", rad=0.14, zorder=5)

    # Column 4: Controlled Gated LSTMCell
    draw_box(ax, 0.70, 0.22, 0.145, 0.56, "Controlled\nGated LSTM\n(H = 60..64)\n\nRoutes:\n• InputConcat\n• ForgetGate\n• OutputGate\n• Decoupled\n• BothGates",
             "", fc="#FEF2F2", ec="#DC2626", fontsize=8.8)
    draw_arrow(ax, 0.663, 0.68, 0.692, 0.64, color="#059669", zorder=5)
    # Route m_t^i cleanly along upper-middle channel above Base Input (y > 0.44)
    draw_arrow(ax, 0.413, 0.40, 0.692, 0.49, color="#D97706", rad=-0.14, zorder=5)
    draw_arrow(ax, 0.663, 0.31, 0.692, 0.31, color="#475569", zorder=5)

    # Column 5: MLP Decoder
    draw_box(ax, 0.88, 0.33, 0.10, 0.34, "MLP\nDecoder\n\n" + r"$h_4^i \rightarrow$" + "\n12x2\n" + r"$t_0$-rel" + "\noffsets",
             "", fc="#F3E8FF", ec="#7C3AED", fontsize=8.8)
    draw_arrow(ax, 0.853, 0.50, 0.872, 0.50, color="#7C3AED", zorder=5)

    ax.text(0.5, 0.055,
            r"Causal Step Order at $t$: (1) compute $s_t^i, m_t^i, e_t^i$ for all agents $\rightarrow$ (2) aggregate $z_t^i$ without $h_t^j$ self-loop $\rightarrow$ (3) update LSTMCell $\rightarrow$ (4) decode at $t=4$.",
            ha="center", va="center", fontsize=8.2, color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F5F9", edgecolor="#CBD5E1"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "fig1_architecture_overview.png"
    pdf_path = OUT_DIR / "fig1_architecture_overview.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return [png_path, pdf_path]


def draw_gate_panel(ax, title, subtitle, mode):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    panel = FancyBboxPatch((0.02, 0.02), 0.96, 0.95, boxstyle="round,pad=0.01,rounding_size=0.02",
                           facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.2, zorder=1)
    ax.add_patch(panel)
    ax.text(0.5, 0.925, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0F172A")
    ax.text(0.5, 0.865, subtitle, ha="center", va="center", fontsize=7.9, color="#475569")

    # Inputs row
    draw_box(ax, 0.07, 0.64, 0.22, 0.14, r"Base $x_t^i$", "4D (p, v)", fc="#F1F5F9", ec="#475569", fontsize=8.5, subsize=7.3)
    draw_box(ax, 0.39, 0.64, 0.22, 0.14, r"Self Motion $m_t^i$", "8D", fc="#FEF3C7", ec="#D97706", fontsize=8.5, subsize=7.3)
    draw_box(ax, 0.71, 0.64, 0.22, 0.14, r"Interaction $z_t^i$", "8D", fc="#ECFDF5", ec="#059669", fontsize=8.5, subsize=7.3)

    # Four gates bar
    gate_specs = [
        (r"$i_t$", 0.08, "#E2E8F0", "#475569"),
        (r"$f_t$ (Forget)", 0.30, "#FEE2E2" if mode in ("forget", "decoupled") else "#E2E8F0",
         "#DC2626" if mode in ("forget", "decoupled") else "#475569"),
        (r"$g_t$", 0.54, "#E2E8F0", "#475569"),
        (r"$o_t$ (Output)", 0.73, "#DBEAFE" if mode in ("output", "decoupled") else "#E2E8F0",
         "#2563EB" if mode in ("output", "decoupled") else "#475569"),
    ]
    gw = 0.18
    for gname, gx, gfc, gec in gate_specs:
        draw_box(ax, gx, 0.32, gw, 0.13, gname, "", fc=gfc, ec=gec, fontsize=8.1, lw=1.6 if gec != "#475569" else 1.1)

    if mode == "concat":
        # Draw concatenation junction badge cleanly between rows
        draw_box(ax, 0.13, 0.51, 0.74, 0.075, r"Concat $[x_t^i, m_t^i, z_t^i] \in \mathbb{R}^{20} \rightarrow$ shared $x_{\mathrm{gate}}$",
                 "", fc="#F8FAFC", ec="#94A3B8", fontsize=7.6, lw=1.0)
        draw_arrow(ax, 0.18, 0.635, 0.22, 0.59, color="#475569", lw=1.4, zorder=5)
        draw_arrow(ax, 0.50, 0.635, 0.50, 0.59, color="#D97706", lw=1.5, zorder=5)
        draw_arrow(ax, 0.82, 0.635, 0.78, 0.59, color="#059669", lw=1.5, zorder=5)
        for _, gx, _, _ in gate_specs:
            draw_arrow(ax, gx + gw / 2, 0.505, gx + gw / 2, 0.458, color="#64748B", lw=1.1, zorder=4)
    else:
        for _, gx, _, _ in gate_specs:
            draw_arrow(ax, 0.18, 0.632, gx + gw / 2, 0.458, color="#94A3B8", lw=1.05, zorder=2)

    pill = dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.92)

    if mode == "forget":
        draw_arrow(ax, 0.50, 0.632, 0.39, 0.460, color="#DC2626", lw=2.0, zorder=4)
        draw_arrow(ax, 0.82, 0.632, 0.39, 0.460, color="#DC2626", lw=2.0, zorder=4)
        ax.text(0.67, 0.555, r"$W_{\mathrm{mod}}[m_t, z_t]$ (16$\rightarrow$64)", ha="center", va="center",
                fontsize=7.6, color="#991B1B", bbox=pill, zorder=6)
    elif mode == "output":
        draw_arrow(ax, 0.50, 0.632, 0.82, 0.460, color="#2563EB", lw=2.0, zorder=4)
        draw_arrow(ax, 0.82, 0.632, 0.82, 0.460, color="#2563EB", lw=2.0, zorder=4)
        ax.text(0.67, 0.555, r"$W_{\mathrm{mod}}[m_t, z_t]$ (16$\rightarrow$64)", ha="center", va="center",
                fontsize=7.6, color="#1E40AF", bbox=pill, zorder=6)
    elif mode == "decoupled":
        draw_arrow(ax, 0.50, 0.632, 0.39, 0.460, color="#D97706", lw=2.1, zorder=4)
        draw_arrow(ax, 0.82, 0.632, 0.82, 0.460, color="#059669", lw=2.1, zorder=4)
        ax.text(0.45, 0.555, r"$W_{mf} m_t$ (8$\rightarrow$64)", ha="center", va="center",
                fontsize=7.5, color="#B45309", bbox=pill, zorder=6)
        ax.text(0.82, 0.555, r"$W_{zo} z_t$ (8$\rightarrow$64)", ha="center", va="center",
                fontsize=7.5, color="#047857", bbox=pill, zorder=6)

    # Wide cell & hidden output box (no text overflow)
    draw_box(ax, 0.11, 0.10, 0.78, 0.13,
             r"$C_t^i = f_t \odot C_{t-1}^i + i_t \odot \tanh(g_t)$   |   $h_t^i = o_t \odot \tanh(C_t^i)$",
             "", fc="#F8FAFC", ec="#334155", fontsize=7.9)
    draw_arrow(ax, 0.39, 0.312, 0.42, 0.238, color="#475569", lw=1.1)
    draw_arrow(ax, 0.82, 0.312, 0.62, 0.238, color="#475569", lw=1.1)


def render_fig2() -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8), dpi=300)
    fig.suptitle("Fig. 2  Controlled Gating Placement Variants Under Matched ~25.3k Parameter Budget",
                 fontsize=11.8, fontweight="bold", color="#0F172A", y=0.97)

    draw_gate_panel(axes[0, 0], "(a) LSTM_InputConcat (H=60, 25,404 params)",
                    r"Injects $[m_t, z_t]$ into $x_{\mathrm{gate}}$ input; gates stay standard", "concat")
    draw_gate_panel(axes[0, 1], "(b) HAD_LSTM / ForgetGate (H=64, 25,264 params)",
                    r"Routes $[m_t, z_t]$ exclusively to forget pre-activation $f_t$", "forget")
    draw_gate_panel(axes[1, 0], "(c) LSTM_OutputGate (H=64, 25,264 params)",
                    r"Routes $[m_t, z_t]$ exclusively to output pre-activation $o_t$", "output")
    draw_gate_panel(axes[1, 1], "(d) Decoupled_DualGate (H=64, 25,264 params)",
                    r"$m_t \rightarrow f_t$ (motion reset) and directional $z_t \rightarrow o_t$ (output scaling)", "decoupled")

    fig.text(0.5, 0.015,
             r"Note: Modulation projections omit bias terms. BothGates ($H=63$, 25,572 params) combines (b)+(c) via a 16$\rightarrow$126 split; Sym variants share one $w_q$ vector.",
             ha="center", va="center", fontsize=8.3, color="#475569")
    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.94])

    png_path = OUT_DIR / "fig2_gating_comparison.png"
    pdf_path = OUT_DIR / "fig2_gating_comparison.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return [png_path, pdf_path]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    files_1 = render_fig1()
    files_2 = render_fig2()
    trace = {
        "category": "EXPLANATORY",
        "scheme": "Scheme A (2 method figures)",
        "user_rendering_approval": True,
        "source": str(Path(__file__).resolve()),
        "source_sha256": sha256(Path(__file__).resolve()),
        "figures": {
            "fig1_architecture_overview": {
                "location": "Section III-A",
                "outputs": {str(p.relative_to(ROOT)): sha256(p) for p in files_1},
            },
            "fig2_gating_comparison": {
                "location": "Section III-C",
                "outputs": {str(p.relative_to(ROOT)): sha256(p) for p in files_2},
            },
        },
    }
    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRACE_PATH.write_text(json.dumps(trace, indent=2), encoding="utf-8")
    for p in files_1 + files_2:
        print("Rendered:", p)


if __name__ == "__main__":
    main()
