#!/usr/bin/env python3
"""
Build a single slide-ready figure comparing obfuscation levels L0 (original
kernel) -> L3 for every search tool, on the three headline metrics:
accuracy, mean total tokens/question, and mean latency/question.

Each level has 3 ladder rungs (codebase sizes); we average across the rungs so
the x-axis isolates the OBFUSCATION level. Same model (Qwen3) across all levels.

Output: logs/obf_level_comparison.png  (+ .pdf)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = {
    "L0": "logs/ladder_fixed_3rd_attempt",   # original, un-obfuscated kernel
    "L1": "logs/obf/L1",
    "L2": "logs/obf/L2",
    "L3": "logs/obf/L3",
}
LEVEL_ORDER = ["L0", "L1", "L2", "L3"]
LEVEL_LABELS = {
    "L0": "L0\n(original)",
    "L1": "L1",
    "L2": "L2",
    "L3": "L3",
}
RUNGS = ["ladder_1", "ladder_2", "ladder_3"]
TOOLS = ["grep_tool", "rg_index_tool", "lsp_tool", "rag_tool"]
TOOL_LABEL = {
    "grep_tool": "grep",
    "rg_index_tool": "ripgrep",
    "lsp_tool": "LSP (clangd)",
    "rag_tool": "RAG (embeddings)",
}
TOOL_COLOR = {
    "grep_tool": "#1f77b4",
    "rg_index_tool": "#2ca02c",
    "lsp_tool": "#ff7f0e",
    "rag_tool": "#d62728",
}
TOOL_MARKER = {
    "grep_tool": "o",
    "rg_index_tool": "s",
    "lsp_tool": "^",
    "rag_tool": "D",
}


def summary(path):
    s = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("type") == "summary":
                s = r
    return s


def collect():
    """metric[tool][level] = mean across available rungs (np.nan if none)."""
    acc, tok, tt = {}, {}, {}
    for tool in TOOLS:
        acc[tool], tok[tool], tt[tool] = {}, {}, {}
        for lvl in LEVEL_ORDER:
            d = LEVELS[lvl]
            a, k, t = [], [], []
            for rung in RUNGS:
                p = os.path.join(d, f"{rung}__{tool}.jsonl")
                if not os.path.exists(p):
                    continue
                s = summary(p)
                if not s:
                    continue
                td = s["tools"].get(tool)
                if not td:
                    continue
                a.append(td["accuracy"])
                k.append(td["mean_total_tokens"])
                # local search-tool execution time per question (excludes the
                # LLM round-trip): this is the search cost itself.
                t.append(td["mean_tool_time_s"])
            acc[tool][lvl] = np.mean(a) if a else np.nan
            tok[tool][lvl] = np.mean(k) if k else np.nan
            tt[tool][lvl] = np.mean(t) if t else np.nan
    return acc, tok, tt


def series(metric, tool):
    return [metric[tool][lvl] for lvl in LEVEL_ORDER]


# ---- per-rung collection (keeps the ladder dimension) ----
RUNG_LABEL = {
    "ladder_1": "L1 rung · 145k LOC",
    "ladder_2": "L2 rung · 1.0M LOC",
    "ladder_3": "L3 rung · 4.0M LOC",
}
RUNG_STYLE = {"ladder_1": ":", "ladder_2": "--", "ladder_3": "-"}


def collect_by_rung():
    """m[metric][tool][rung][level] -> value (np.nan if missing)."""
    out = {k: {t: {r: {} for r in RUNGS} for t in TOOLS}
           for k in ("acc", "tok", "tt")}
    for tool in TOOLS:
        for rung in RUNGS:
            for lvl in LEVEL_ORDER:
                p = os.path.join(LEVELS[lvl], f"{rung}__{tool}.jsonl")
                a = k = t = np.nan
                if os.path.exists(p):
                    s = summary(p)
                    td = s["tools"].get(tool) if s else None
                    if td:
                        a = td["accuracy"]
                        k = td["mean_total_tokens"]
                        t = td["mean_tool_time_s"]
                out["acc"][tool][rung][lvl] = a
                out["tok"][tool][rung][lvl] = k
                out["tt"][tool][rung][lvl] = t
    return out


def _metric_limits():
    """Global y-limits per metric across ALL tools+rungs+levels, so the two
    split figures share identical scales and are directly comparable."""
    m = collect_by_rung()
    lims = {}
    for key in ("acc", "tok", "tt"):
        vals = [m[key][t][r][l]
                for t in TOOLS for r in RUNGS for l in LEVEL_ORDER
                if not np.isnan(m[key][t][r][l])]
        lo, hi = min(vals), max(vals)
        lims[key] = (lo, hi)
    return lims


def _render_breakdown(tools, out, suptitle, limits):
    """Render a breakdown grid (one row per tool, 3 metric columns, one line
    per ladder rung) for the given subset of tools, with its own full legend.
    `limits` gives shared (lo, hi) per metric so both figures use one scale."""
    m = collect_by_rung()
    x = np.arange(len(LEVEL_ORDER))
    plt.rcParams.update({"font.size": 11, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.axisbelow": True})
    fig, axes = plt.subplots(len(tools), 3, figsize=(15, 4.0 * len(tools)),
                             sharex=True, squeeze=False)
    col_meta = [
        ("acc", "Accuracy", "accuracy", False),
        ("tok", "Tokens / question", "tokens", True),
        ("tt", "Search-tool time / q", "seconds", True),
    ]
    for ri, tool in enumerate(tools):
        for ci, (key, ctitle, ylab, logy) in enumerate(col_meta):
            ax = axes[ri, ci]
            drew = False
            for rung in RUNGS:
                ys = [m[key][tool][rung][lvl] for lvl in LEVEL_ORDER]
                xs = [xi for xi, y in zip(x, ys) if not np.isnan(y)]
                yv = [y for y in ys if not np.isnan(y)]
                if not yv:
                    continue
                drew = True
                ax.plot(xs, yv, RUNG_STYLE[rung], marker=TOOL_MARKER[tool],
                        color=TOOL_COLOR[tool], markersize=6, linewidth=2,
                        label=RUNG_LABEL[rung])
            if logy:
                ax.set_yscale("log")
            # shared limits per metric across both figures
            lo, hi = limits[key]
            if key == "acc":
                ax.set_ylim(0.45, 1.0)
                ax.axhline(0.5, color="grey", ls=":", lw=0.8)
            else:
                pad = (hi / lo) ** 0.06  # 6% padding in log space
                ax.set_ylim(lo / pad, hi * pad)
            if ri == 0:
                ax.set_title(ctitle, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(f"{TOOL_LABEL[tool]}\n\n{ylab}", fontweight="bold")
            else:
                ax.set_ylabel(ylab)
            if ri == len(tools) - 1:
                ax.set_xlabel("obfuscation level")
            ax.set_xticks(x)
            ax.set_xticklabels([LEVEL_LABELS[l] for l in LEVEL_ORDER])
            if not drew:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, color="grey")

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color="grey", ls=RUNG_STYLE[r], marker="o",
                      markerfacecolor="grey", label=RUNG_LABEL[r]) for r in RUNGS]
    fig.legend(handles, [RUNG_LABEL[r] for r in RUNGS], loc="upper center",
               ncol=3, bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=11)
    fig.suptitle(suptitle, y=1.05, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    print("wrote", out, "and .pdf")


def make_ladder_breakdown():
    """Two figures: lexical tools (grep/ripgrep) and semantic tools (LSP/RAG),
    each with its own full rung legend. Shared y-scales per metric across both
    figures so tools are directly comparable. Same L0->L3 x-axis."""
    limits = _metric_limits()
    _render_breakdown(
        ["grep_tool", "rg_index_tool"],
        "logs/obf_ladder_breakdown_lexical.png",
        "Lexical tools \u2014 ladder breakdown: metrics vs obfuscation "
        "(L0\u2192L3), one line per codebase size  (Qwen3, n=100)",
        limits,
    )
    _render_breakdown(
        ["lsp_tool", "rag_tool"],
        "logs/obf_ladder_breakdown_semantic.png",
        "Semantic tools \u2014 ladder breakdown: metrics vs obfuscation "
        "(L0\u2192L3), one line per codebase size  (Qwen3, n=100)",
        limits,
    )


def main():
    acc, tok, tt = collect()
    x = np.arange(len(LEVEL_ORDER))

    plt.rcParams.update({"font.size": 12, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.axisbelow": True})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))

    panels = [
        (axes[0], acc, "Accuracy", "accuracy (mean over rungs)", False, "{:.2f}"),
        (axes[1], tok, "Mean tokens / question", "tokens", True, None),
        (axes[2], tt, "Mean search-tool time / question", "seconds (local tool exec)", True, None),
    ]

    for ax, metric, title, ylab, logy, fmt in panels:
        for tool in TOOLS:
            ys = series(metric, tool)
            xs = [xi for xi, y in zip(x, ys) if not np.isnan(y)]
            yv = [y for y in ys if not np.isnan(y)]
            if not yv:
                continue
            ax.plot(xs, yv, marker=TOOL_MARKER[tool], color=TOOL_COLOR[tool],
                    label=TOOL_LABEL[tool], linewidth=2, markersize=8)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylab)
        ax.set_xlabel("obfuscation level")
        ax.set_xticks(x)
        ax.set_xticklabels([LEVEL_LABELS[l] for l in LEVEL_ORDER])
        if logy:
            ax.set_yscale("log")
        if title.startswith("Accuracy"):
            ax.set_ylim(0.45, 1.0)
            ax.axhline(0.5, color="grey", ls=":", lw=1)
            ax.text(0, 0.505, "chance", fontsize=9, color="grey")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=12)
    fig.suptitle(
        "Search-tool robustness to source obfuscation  (L0 original kernel \u2192 L3; "
        "Qwen3, mean over 3 ladder rungs, n=100 each)",
        y=1.07, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    out = "logs/obf_level_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    print("wrote", out, "and .pdf")

    # also dump the exact numbers behind the chart
    print("\nlevel means (across rungs):")
    print(f"{'tool':16} {'metric':10} " + " ".join(f"{l:>8}" for l in LEVEL_ORDER))
    for name, m in (("accuracy", acc), ("tokens", tok), ("tool_time_s", tt)):
        for tool in TOOLS:
            vals = series(m, tool)
            cells = " ".join(("     nan" if np.isnan(v) else f"{v:8.2f}") for v in vals)
            print(f"{TOOL_LABEL[tool]:16} {name:10} {cells}")


if __name__ == "__main__":
    main()
    make_ladder_breakdown()
