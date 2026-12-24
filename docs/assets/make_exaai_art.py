"""
Render the ExaAI README artwork (number cards, pipeline, performance chart) in a light and a dark variant.
    python docs/assets/make_exaai_art.py
Uses the Bhaskera look from _theme.py. Numbers come from the benchmarks page (PARAM Rudra, A100 80 GB).
"""
from __future__ import annotations
from html import escape
from pathlib import Path
from _theme import PAL, FONT, card_frame, dot_bg, css

HERE = Path(__file__).parent


def _t(x, y, s, size=12, fill="#000", weight="400", anchor="start", extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}" {extra}>{escape(s)}</text>')


def _svg(p, w, h, title, body, uid):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}" role="img" aria-label="{escape(title)}"><title>{escape(title)}</title>'
            + css(p) + f'<defs><linearGradient id="g{uid}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{p["skyd"]}"/>'
            f'<stop offset="1" stop-color="{p["gold"]}"/></linearGradient></defs>' + body + "</svg>")


STATS = [("39%", "MFU at 128 nodes", "Mistral-Large-123B QLoRA", "256 × A100 80 GB"),
         ("128", "nodes in one job", "under 2.5 points of MFU lost", "from 8 to 128 nodes"),
         ("3.6×", "faster MoE training", "Qwen3-30B-A3B under DDP", "with transformers 5"),
         ("24", "tested recipes", "Qwen3-14B to Qwen3-235B-A22B", "each with its throughput")]


def stats(mode):
    p = PAL[mode]
    w, h, cw, gap = 1200, 188, 286, 18
    parts = []
    for i, (big, what, l1, l2) in enumerate(STATS):
        x = 4 + i * (cw + gap)
        parts.append(f'<rect x="{x}" y="2" width="{cw}" height="184" rx="18" fill="{p["card"]}" stroke="{p["sky"]}" stroke-opacity=".6" stroke-width="1.6"/>'
                     f'<rect x="{x}" y="2" width="5" height="184" rx="2.5" fill="url(#gs)"/>')
        parts.append(_t(x + 26, 78, big, 46, "url(#gs)", "700"))
        parts.append(_t(x + 26, 108, what, 16, p["ink"], "600"))
        parts.append(_t(x + 26, 136, l1, 13, p["muted"]))
        parts.append(_t(x + 26, 156, l2, 13, p["muted"]))
    return _svg(p, w, h, "ExaAI in four numbers: " + "; ".join(f"{a} {b}" for a, b, _, _ in STATS), "".join(parts), "s")


def hero(mode):
    p = PAL[mode]
    w, h, uid = 900, 250, "h"
    stages = [("Recipe", "YAML · recommend"), ("Check", "login-node preflight"), ("Train", "DDP · FSDP2 · Pipeline"),
              ("Serve", "vLLM · Ray")]
    bw, bh, y = 160, 62, 120
    xs = [60 + i * 205 for i in range(4)]
    parts = [card_frame(w, h, p, uid), dot_bg(w, h, p, "dt" + uid, opacity=".14" if mode == "light" else ".22"),
             _t(w / 2, 62, "ExaAI", 40, f"url(#g{uid})", "700", "middle", 'letter-spacing="6"'),
             _t(w / 2, 90, "Fine-tuning on Slurm GPU clusters · built on Bhaskera", 13, p["muted"], "400", "middle")]
    for a, b in zip(xs, xs[1:]):
        parts.append(f'<line class="flow" x1="{a + bw}" y1="{y + bh / 2}" x2="{b}" y2="{y + bh / 2}" stroke="{p["line"]}" stroke-width="2"/>')
    ry = y + bh + 26
    back = f"M{xs[2] + bw / 2},{y + bh} V{ry} H{xs[1] + bw / 2} V{y + bh}"
    parts.append(f'<path d="{back}" fill="none" stroke="{p["skyd"]}" stroke-opacity="0.6" stroke-width="1.5" stroke-dasharray="4 4"/>')
    parts.append(_t((xs[1] + xs[2] + bw) / 2, ry + 16, "a node fault requeues the job without that node and resumes", 11, p["muted"], "400", "middle"))
    for (name, sub), x in zip(stages, xs):
        accent, label = (p["gold"], p["goldd"]) if name != "Serve" else (p["sky"], p["skyd"])
        parts.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="10" fill="{p["card"]}" stroke="{accent}" stroke-width="1.6"/>')
        parts.append(_t(x + bw / 2, y + 27, name, 16, label, "600", "middle"))
        parts.append(_t(x + bw / 2, y + 47, sub, 11, p["muted"], "400", "middle"))
    return _svg(p, w, h, "Recipe → Check → Train → Serve; faulty nodes are excluded and the job resumes", "".join(parts), uid)


# (model, strategy, (MFU %, tok/s) on the small job, (MFU %, tok/s) on 128 nodes)
PERF = [("Qwen3-14B", "QLoRA + DDP", (36.0, 27866), (35.6, 440525)),
        ("Qwen3-30B-A3B", "DDP", (16.5, 51602), (15.9, 798978)),
        ("Llama-3.3-70B", "QLoRA + DDP", (38.4, 6396), (36.0, 96050)),
        ("Mistral-Large-123B", "QLoRA + DDP", (39.3, 3782), (39.0, 59982)),
        ("Qwen3-235B-A22B", "Pipeline", (9.3, 18744), (10.1, 82065))]


def _tok(n):
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M tok/s"
    return f"{n / 1000:.1f}k tok/s" if n < 100_000 else f"{n / 1000:.0f}k tok/s"


def _small_and_large(mode, uid, data, top, tick, title, sub, small, note, label):
    """MFU bars of each model on 8 nodes and on 128 nodes, with the job's tokens per second. ``top`` is the MFU at the right edge."""
    p = PAL[mode]
    w = 900
    x0, bw, rh = 250, 560, 22
    h = 110 + len(data) * 62
    sc = bw / top
    parts = [card_frame(w, h, p, uid), dot_bg(w, h, p, "dt" + uid, opacity=".10"),
             _t(32, 42, title, 16, p["ink"], "600"),
             _t(32, 64, sub, 12, p["muted"]),
             f'<rect x="{w - 250}" y="30" width="14" height="14" rx="3" fill="{p["sky"]}"/>', _t(w - 230, 42, small, 12, p["ink2"]),
             f'<rect x="{w - 250}" y="52" width="14" height="14" rx="3" fill="{p["gold"]}"/>', _t(w - 230, 64, "128 nodes (256 GPUs)", 12, p["ink2"])]
    for t in range(0, top + 1, tick):
        gx = x0 + t * sc
        parts.append(f'<line x1="{gx}" y1="84" x2="{gx}" y2="{h - 30}" stroke="{p["grid"]}" stroke-width="1"/>')
        parts.append(_t(gx, h - 12, f"{t}%", 11, p["muted"], "400", "middle"))
    for i, (m, s, a, b) in enumerate(data):
        y = 92 + i * 62
        parts.append(_t(32, y + 18, m, 14, p["ink"], "600"))
        parts.append(_t(32, y + 36, s, 12, p["muted"]))
        for j, (v, c) in enumerate(((a, p["sky"]), (b, p["gold"]))):
            yy = y + j * (rh + 4)
            if v is None:
                parts.append(_t(x0 + 8, yy + 16, "not measured", 12, p["muted"]))
                continue
            mfu, tok = v
            parts.append(f'<rect x="{x0}" y="{yy}" width="{mfu * sc:.1f}" height="{rh}" rx="4" fill="{c}"/>')
            parts.append(_t(x0 + mfu * sc + 8, yy + 16, f"{mfu:.1f}%  ·  {_tok(tok)}", 12, p["ink2"]))
    if note:
        parts.append(_t(32, h - 12, note, 11, p["muted"]))
    return _svg(p, w, h, label, "".join(parts), uid)


def perf(mode):
    return _small_and_large(mode, "c", PERF, 45, 10, "MFU per GPU and throughput: small job vs large job",
                            "LoRA at 4,096 tokens on PARAM Rudra (A100 80 GB). Tokens per second for the whole job.",
                            "8 nodes (16 GPUs)*", "* 32 nodes for Qwen3-235B-A22B",
                            "MFU per GPU and tokens per second at 8 and 128 nodes for the best strategy of each model")


# 8 nodes and 128 nodes: (model, strategy, (MFU %, tok/s of the job) on 8, the same on 128 or None)
INDIC_SCALE = [("Sarvam-1 2B", "DDP", (23.6, 101_000), (22.3, 1_562_000)),
               ("Sarvam-M 24B", "FSDP", (7.7, 3_850), (6.2, 49_800)),
               ("Param2-17B-A2.4B (MoE)", "FSDP", (1.1, 5_050), (0.2, 13_400)),
               ("Sarvam-30B (MoE)", "FSDP", (2.0, 4_870), (0.4, 15_100)),
               ("Sarvam-105B (MoE)", "QLoRA + DDP, 2,048 tokens", (5.9, 4_310), (5.6, 58_600))]


def indic_scale(mode):
    return _small_and_large(mode, "n", INDIC_SCALE, 30, 10, "Indian models: 8 nodes vs 128 nodes",
                            "MFU per GPU, and tokens per second for the whole job. LoRA at 4,096 tokens on PARAM Rudra.",
                            "8 nodes (16 GPUs)", "",
                            "MFU per GPU and tokens per second at 8 and 128 nodes for Sarvam and BharatGen Param models")


# 1 node (2 x A100 80 GB): (model, strategy, (s/step, tok/s, MFU %) with stacked experts or plain, same with the
# model's own expert loop or None). Sarvam-105B runs at 2,048 tokens, the others at 4,096.
INDIC = [("Sarvam-1 2B", "DDP", (0.72, 11000, 20.0), None),
         ("Sarvam-M 24B", "FSDP", (7.8, 1050, 16.8), None),
         ("Param2-17B-A2.4B (MoE)", "FSDP", (5.9, 1380, 2.5), (6.3, 1280, 2.3)),
         ("Sarvam-30B (MoE)", "FSDP", (10.5, 780, 2.5), (39.7, 206, 0.7)),
         ("Sarvam-105B (MoE)", "QLoRA + DDP, 2,048 tokens", (7.2, 950, 9.4), None)]


def perf_indic(mode):
    p = PAL[mode]
    w, uid = 900, "i"
    x0, bw, rh = 250, 400, 22
    rows = [(m, s, a, b) for m, s, a, b in INDIC]
    h = 120 + sum(62 if b else 50 for *_, b in rows)
    sc = bw / 40
    parts = [card_frame(w, h, p, uid), dot_bg(w, h, p, "dt" + uid, opacity=".10"),
             _t(32, 42, "Indian models on 1 node: seconds per step", 16, p["ink"], "600"),
             _t(32, 64, "LoRA on PARAM Rudra (2 × A100 80 GB). Shorter is faster.", 12, p["muted"]),
             f'<rect x="{w - 290}" y="30" width="14" height="14" rx="3" fill="{p["sky"]}"/>', _t(w - 270, 42, "ExaAI", 12, p["ink2"]),
             f'<rect x="{w - 290}" y="52" width="14" height="14" rx="3" fill="{p["gold"]}"/>', _t(w - 270, 64, "MoE: the model's own expert loop", 12, p["ink2"])]
    for t in range(0, 41, 10):
        gx = x0 + t * sc
        parts.append(f'<line x1="{gx}" y1="84" x2="{gx}" y2="{h - 30}" stroke="{p["grid"]}" stroke-width="1"/>')
        parts.append(_t(gx, h - 12, f"{t} s", 11, p["muted"], "400", "middle"))
    y = 92
    for m, s, a, b in rows:
        parts.append(_t(32, y + 18, m, 14, p["ink"], "600"))
        parts.append(_t(32, y + 36, s, 12, p["muted"]))
        for j, (v, c) in enumerate(((a, p["sky"]), (b, p["gold"]))):
            if v is None:
                continue
            sec, tok, mfu = v
            yy = y + j * (rh + 4)
            parts.append(f'<rect x="{x0}" y="{yy}" width="{max(sec * sc, 2):.1f}" height="{rh}" rx="4" fill="{c}"/>')
            parts.append(_t(x0 + sec * sc + 8, yy + 16, f"{sec:g} s  ·  {tok:,} tok/s  ·  {mfu:g}% MFU", 12, p["ink2"]))
        y += 62 if b else 50
    return _svg(p, w, h, "Seconds per step on 1 node for Sarvam and BharatGen Param models, with and without stacked experts",
                "".join(parts), uid)


def main():
    for mode in ("light", "dark"):
        for name, fn in (("stats-exaai", stats), ("hero-exaai", hero), ("chart-mfu", perf), ("chart-indic", perf_indic),
                         ("chart-indic-scale", indic_scale)):
            (HERE / f"{name}-{mode}.svg").write_text(fn(mode))


if __name__ == "__main__":
    main()
