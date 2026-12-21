"""Run B's Fourier / circuit analysis on a ModAdd checkpoint.

Produces (default paths):
- results/{run_id}/key_frequencies.json        (contract section 2.1)
- results/{run_id}/circuit_hypotheses.json     (contract section 2.2)
- results/{run_id}/fourier_spectrum.csv
- results/{run_id}/head_fourier.csv
- results/{run_id}/neuron_frequency.csv
- figures/{run_id}/fourier_spectrum.png
- figures/{run_id}/neuron_frequency.png
- figures/{run_id}/attention_patterns.png
- figures/{run_id}/circuit_diagram.png

Example:
    python scripts/run_fourier.py \
      --checkpoint checkpoints/modadd_p113_seed0/step_040000.pt \
      --run-id modadd_p113_seed0
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from analysis.fourier import (  # noqa: E402
    SOURCES,
    analyze_heads,
    analyze_neurons,
    detect_key_frequencies,
    select_head_candidates,
    select_neuron_candidates,
)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def display_path(path: Path, root: Path = ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _import_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_fourier_spectrum(
    path: Path,
    run_id: str,
    scores: dict[str, Any],
    key_frequencies: list[int],
) -> None:
    plt = _import_plt()
    freqs = np.asarray(scores["frequencies"])
    panels = [
        ("embedding", "Token embedding"),
        ("unembedding", "Unembedding"),
        ("neuron_logit", "Neuron-logit map (W_U W_out)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharex=True)
    key_set = set(key_frequencies)
    for ax, (source, title) in zip(axes, panels):
        values = np.asarray(scores[source], dtype=np.float64)
        colors = ["#d62728" if int(k) in key_set else "#4c72b0" for k in freqs]
        ax.bar(freqs, values, color=colors, width=1.0)
        ax.set_title(title)
        ax.set_xlabel("frequency k")
        ax.set_ylabel("Fourier power")
        ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("Fourier power")
    fig.suptitle(
        f"{run_id}: Fourier spectra (red = key frequencies {key_frequencies})",
        y=1.02,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_neuron_frequency(
    path: Path,
    run_id: str,
    neuron_analysis: dict[str, Any],
    key_frequencies: list[int],
) -> None:
    plt = _import_plt()
    neurons = neuron_analysis["neurons"]
    wl_freqs = np.asarray([n["wl_frequency"] for n in neurons])
    act_freqs = np.asarray([n["act_frequency"] for n in neurons])
    key_set = set(key_frequencies)
    max_freq = max(int(wl_freqs.max()), int(act_freqs.max()), max(key_frequencies, default=1))
    bins = np.arange(0.5, max_freq + 1.5, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, values, title in (
        (axes[0], wl_freqs, "Neuron-logit (W_L) assigned frequency"),
        (axes[1], act_freqs, "MLP activation assigned frequency"),
    ):
        counts, edges = np.histogram(values, bins=bins)
        centers = edges[:-1] + 0.5
        colors = ["#d62728" if int(k) in key_set else "#4c72b0" for k in centers]
        ax.bar(centers, counts, color=colors, width=0.8)
        ax.set_title(title)
        ax.set_xlabel("frequency k")
        ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("number of neurons")
    fig.suptitle(
        f"{run_id}: MLP neuron frequency assignment (red = key frequencies; "
        f"{neuron_analysis['n_neurons_wl_in_key_frequencies']}/{neuron_analysis['n_neurons']} "
        f"neurons on key frequencies by W_L)",
        y=1.02,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_attention_patterns(
    path: Path,
    run_id: str,
    head_analysis: list[dict[str, Any]],
    key_frequencies: list[int],
) -> None:
    plt = _import_plt()
    n_heads = len(head_analysis)
    fig, axes = plt.subplots(1, n_heads, figsize=(3.2 * n_heads, 3.2), squeeze=False)
    axes = axes[0]
    labels = ["key a", "key b", "key ="]  # columns (attended token)
    for ax, head in zip(axes, head_analysis):
        matrix = np.asarray(head["mean_attention"], dtype=np.float64)
        image = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["← a", "← b", "← ="])
        ax.set_yticks(range(3))
        ax.set_yticklabels(["query a", "query b", "query ="])
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white" if matrix[i, j] < 0.5 else "black", fontsize=8)
        ax.set_title(
            f"head {head['head']}: key-freq share {head['key_frequency_fraction']:.2f}\n"
            f"top diag freq {head['top_frequency']}"
        )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        f"{run_id}: mean causal attention weights (all {len(key_frequencies)} key frequencies {key_frequencies})",
        y=1.05,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_circuit_diagram(
    path: Path,
    run_id: str,
    p: int,
    key_frequencies: list[int],
    head_candidates: list[dict[str, Any]],
    neuron_analysis: dict[str, Any],
) -> None:
    plt = _import_plt()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x, y, w, h, text, color="#e8f0fe", edge="#4c72b0"):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            linewidth=1.5, facecolor=color, edgecolor=edge,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
        return (x, y, w, h)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=14, linewidth=1.4, color="#333333"))

    top_heads = ", ".join(f"head {h['head']}" for h in head_candidates[:2])
    key_neurons = neuron_analysis["n_neurons_wl_in_key_frequencies"]
    sig_key_neurons = neuron_analysis["n_neurons_significant_amplitude_in_key_frequencies"]
    key_counts = neuron_analysis["key_frequency_neuron_counts"]
    count_items = [f"k={k}: {v}" for k, v in key_counts.items()]
    if count_items:
        half = (len(count_items) + 1) // 2
        counts_text = ", ".join(count_items[:half]) + "\n" + ", ".join(count_items[half:])
    else:
        counts_text = ""

    input_box = box(0.2, 2.7, 1.7, 1.8, f"input tokens\na, b, =  (p={p})\npositions 0,1,2")
    emb_box = box(2.3, 2.7, 1.8, 1.8, "embedding\nW_tok + W_pos\n(learned)", color="#fef3e2", edge="#dd8452")
    attn_box = box(4.5, 2.7, 2.5, 2.4, f"attention\n4 heads (d_head=32)\n\ncandidate heads:\n{top_heads or 'n/a'}\n(key-freq logit share)", color="#e7f6e7", edge="#55a868")
    mlp_box = box(7.4, 2.7, 2.5, 2.4, f"MLP\n{neuron_analysis['n_neurons']} ReLU neurons\n\n{key_neurons} argmax on key freqs\n{sig_key_neurons} of them amp >= 10% max\n{counts_text}", color="#f3e8f7", edge="#8172b3")
    unembed_box = box(10.3, 2.7, 1.5, 1.8, "unembed\nW_U\n→ logits", color="#fdeaea", edge="#c44e52")

    arrow((input_box[0] + input_box[2], 3.6), (emb_box[0], 3.6))
    arrow((emb_box[0] + emb_box[2], 3.6), (attn_box[0], 3.6))
    arrow((attn_box[0] + attn_box[2], 3.6), (mlp_box[0], 3.6))
    arrow((mlp_box[0] + mlp_box[2], 3.6), (unembed_box[0], 3.6))

    # Residual stream arrow along the bottom (tokens = pos 2)
    ax.add_patch(FancyArrowPatch((2.3, 2.6), (10.3, 2.6), arrowstyle="->", mutation_scale=14, linewidth=1.2, linestyle="--", color="#666666"))
    ax.text(6.2, 2.2, "residual stream (x0 + attn_out + mlp_out)", ha="center", fontsize=8, color="#555555")

    ax.text(
        6.0,
        6.1,
        f"{run_id}: candidate modular-addition circuit (Fourier hypothesis)",
        ha="center", fontsize=12, weight="bold",
    )
    ax.text(
        6.0,
        5.55,
        f"Key frequencies: {key_frequencies}",
        ha="center", fontsize=10,
    )
    ax.text(
        6.0,
        0.9,
        "Hypothesis only (weight-level Fourier evidence). Causal verification is C's task: head/neuron ablations,\n"
        "activation patching and Fourier-space restricted/excluded ablation. See circuit_hypotheses.json for evidence.",
        ha="center", fontsize=8.5, color="#444444",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--model-module", default="src.model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--source", default="neuron_logit", choices=list(SOURCES))
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--threshold-ratio", type=float, default=0.05)
    parser.add_argument("--max-frequencies", type=int, default=8)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--figures-dir", default=None)
    parser.add_argument("--neuron-top-n", type=int, default=12)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    checkpoint_path = Path(args.checkpoint)
    run_id = args.run_id or checkpoint_path.parent.name
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "results" / run_id
    figures_dir = Path(args.figures_dir) if args.figures_dir else ROOT / "figures" / run_id

    module = importlib.import_module(args.model_module)
    model, checkpoint = module.load_model_from_checkpoint(checkpoint_path, device=args.device)
    p = int(checkpoint.get("p", model.config.p))

    selection = detect_key_frequencies(
        model,
        p,
        top_k=args.top_k,
        source=args.source,
        threshold_ratio=args.threshold_ratio,
        max_frequencies=args.max_frequencies,
    )
    key_frequencies: list[int] = selection["key_frequencies"]
    scores: dict[str, Any] = selection["scores"]
    checkpoint_label = display_path(checkpoint_path)
    n_freqs = len(scores["frequencies"])
    sparse = selection["gini"] >= 0.5 and len(key_frequencies) < n_freqs

    key_payload: dict[str, Any] = {
        "p": p,
        "run_id": run_id,
        "checkpoint": checkpoint_label,
        "key_frequencies": key_frequencies,
        "method": selection["method"],
        "source": selection["source"],
        "gini": float(selection["gini"]),
        "n_key_frequencies": len(key_frequencies),
        "spectrum": [
            {
                "frequency": int(k),
                "embedding": float(e),
                "unembedding": float(u),
                "combined": float(c),
                "neuron_logit": float(w),
            }
            for k, e, u, c, w in zip(
                scores["frequencies"],
                scores["embedding"],
                scores["unembedding"],
                scores["combined"],
                scores["neuron_logit"],
            )
        ],
        "notes": (
            f"Selected from the {selection['source']} Fourier power spectrum "
            + (
                f"(threshold_ratio={selection['threshold_ratio']:g}, max_frequencies={selection['max_frequencies']}, "
                "ascending, 1..(p-1)//2)"
                if selection["top_k"] is None
                else f"(top_k={selection['top_k']}, ascending, 1..(p-1)//2)"
            )
            + (
                "."
                if sparse
                else " Spectrum is not sparse (low Gini or hit the frequency cap); interpret key frequencies with caution."
            )
        ),
    }
    if selection["top_k"] is not None:
        key_payload["top_k"] = int(selection["top_k"])
    key_path = output_dir / "key_frequencies.json"
    write_json(key_path, key_payload)

    spectrum_rows = []
    key_set = set(key_frequencies)
    for k, e, u, c, w in zip(
        scores["frequencies"],
        scores["embedding"],
        scores["unembedding"],
        scores["combined"],
        scores["neuron_logit"],
    ):
        spectrum_rows.append(
            {
                "frequency": int(k),
                "embedding_power": float(e),
                "unembedding_power": float(u),
                "combined_power": float(c),
                "neuron_logit_power": float(w),
                "is_key_frequency": int(k) in key_set,
            }
        )
    write_csv(
        output_dir / "fourier_spectrum.csv",
        spectrum_rows,
        [
            "frequency",
            "embedding_power",
            "unembedding_power",
            "combined_power",
            "neuron_logit_power",
            "is_key_frequency",
        ],
    )

    head_analysis = analyze_heads(model, p, key_frequencies, device=args.device)
    head_candidates = select_head_candidates(head_analysis)
    head_rows = []
    for head in head_analysis:
        attn_last = head["attn_query_last"]
        mean_attn = head["mean_attention"]
        head_rows.append(
            {
                "head": head["head"],
                "attn_pos1_to_0": mean_attn[1][0],
                "attn_pos1_to_1": mean_attn[1][1],
                "attn_pos2_to_0": attn_last[0],
                "attn_pos2_to_1": attn_last[1],
                "attn_pos2_to_2": attn_last[2],
                "logit_contribution_rms": head["logit_contribution_rms"],
                "key_frequency_rms": head["key_frequency_rms"],
                "key_frequency_fraction": head["key_frequency_fraction"],
                "diagonal_fraction": head["diagonal_fraction"],
                "top_frequency": head["top_frequency"],
                "top_frequencies": ";".join(
                    f"{entry['frequency']}:{entry['power']:.4g}"
                    for entry in head["top_frequencies"]
                ),
            }
        )
    write_csv(
        output_dir / "head_fourier.csv",
        head_rows,
        [
            "head",
            "attn_pos1_to_0",
            "attn_pos1_to_1",
            "attn_pos2_to_0",
            "attn_pos2_to_1",
            "attn_pos2_to_2",
            "logit_contribution_rms",
            "key_frequency_rms",
            "key_frequency_fraction",
            "diagonal_fraction",
            "top_frequency",
            "top_frequencies",
        ],
    )

    neuron_analysis = analyze_neurons(model, p, key_frequencies, device=args.device)
    neuron_candidates = select_neuron_candidates(
        neuron_analysis, key_frequencies, top_n=args.neuron_top_n
    )
    key_set = set(key_frequencies)
    neuron_rows = []
    for neuron in neuron_analysis["neurons"]:
        neuron_rows.append(
            {
                **neuron,
                "wl_is_key_frequency": neuron["wl_frequency"] in key_set,
                "act_is_key_frequency": neuron["act_frequency"] in key_set,
            }
        )
    write_csv(
        output_dir / "neuron_frequency.csv",
        neuron_rows,
        [
            "index",
            "wl_frequency",
            "wl_amplitude",
            "wl_concentration",
            "act_frequency",
            "act_concentration",
            "act_diagonal_fraction",
            "mean_activation",
            "active_fraction",
            "max_activation",
            "wl_is_key_frequency",
            "act_is_key_frequency",
        ],
    )

    hypotheses = {
        "run_id": run_id,
        "checkpoint": checkpoint_label,
        "p": p,
        "key_frequencies": key_frequencies,
        "key_frequencies_file": display_path(key_path),
        "head_candidates": head_candidates,
        "neuron_candidates": neuron_candidates,
        "summary": {
            "n_heads": int(model.config.n_heads),
            "n_neurons": neuron_analysis["n_neurons"],
            "n_key_frequency_neurons_wl": neuron_analysis["n_neurons_wl_in_key_frequencies"],
            "n_key_frequency_neurons_act": neuron_analysis["n_neurons_act_in_key_frequencies"],
            "n_neurons_significant_amplitude": neuron_analysis["n_neurons_significant_amplitude"],
            "n_neurons_significant_amplitude_in_key_frequencies": neuron_analysis[
                "n_neurons_significant_amplitude_in_key_frequencies"
            ],
            "max_wl_amplitude": neuron_analysis["max_wl_amplitude"],
            "amplitude_significance_cutoff": neuron_analysis["amplitude_significance_cutoff"],
            "key_frequency_neuron_counts_wl": neuron_analysis["key_frequency_neuron_counts"],
            "key_frequency_neuron_counts_act": neuron_analysis["activation_key_frequency_neuron_counts"],
            "activation_wl_frequency_agreement": neuron_analysis["activation_frequency_agreement"],
            "spectrum_gini": float(selection["gini"]),
        },
        "notes": (
            "Candidate circuit hypothesis from weight-level Fourier analysis (not a causal claim). "
            "Head candidates are ranked by the share of their attention logit contribution in key "
            "diagonal modes; neuron candidates are ranked by neuron-logit amplitude at key frequencies. "
            "C should verify with head/neuron ablation, activation patching and Fourier-space ablation."
        ),
    }
    hypotheses_path = output_dir / "circuit_hypotheses.json"
    write_json(hypotheses_path, hypotheses)

    figures_written: list[str] = []
    if not args.no_figures:
        figures_dir.mkdir(parents=True, exist_ok=True)
        spectrum_fig = figures_dir / "fourier_spectrum.png"
        plot_fourier_spectrum(spectrum_fig, run_id, scores, key_frequencies)
        figures_written.append(str(spectrum_fig))
        neuron_fig = figures_dir / "neuron_frequency.png"
        plot_neuron_frequency(neuron_fig, run_id, neuron_analysis, key_frequencies)
        figures_written.append(str(neuron_fig))
        attn_fig = figures_dir / "attention_patterns.png"
        plot_attention_patterns(attn_fig, run_id, head_analysis, key_frequencies)
        figures_written.append(str(attn_fig))
        circuit_fig = figures_dir / "circuit_diagram.png"
        plot_circuit_diagram(
            circuit_fig, run_id, p, key_frequencies, head_candidates, neuron_analysis
        )
        figures_written.append(str(circuit_fig))

    print(
        f"[fourier] run_id={run_id} p={p} key_frequencies={key_frequencies} "
        f"method={selection['method']} gini={selection['gini']:.3f}"
    )
    print(
        f"[fourier] key-freq neurons (W_L)={neuron_analysis['n_neurons_wl_in_key_frequencies']} "
        f"top heads={[h['head'] for h in head_candidates[:2]]}"
    )
    print(f"[fourier] saved {key_path} and {hypotheses_path}")
    for fig in figures_written:
        print(f"[fourier] figure {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
