"""Render the submitted figure from raw benchmark summaries (no GPU required)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("assets"))
    args = parser.parse_args()
    cases = json.loads((args.results / "benchmark.json").read_text(encoding="utf-8"))["cases"]
    args.output.mkdir(parents=True, exist_ok=True)
    labels = [f"{c['precision']} · {c['image_size']}\n" +
              ("Conv+BN fusion" if c["fused"] else "исходная") for c in cases]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = list(range(len(cases)))
    axes[0].bar([i-.17 for i in x], [c["wall_p50_ms"] for c in cases], width=.34, label="p50", color="#245B82")
    axes[0].bar([i+.17 for i in x], [c["wall_p95_ms"] for c in cases], width=.34, label="p95", color="#E89942")
    axes[0].set(ylabel="Задержка, мс", title="Синхронный forward: задержка")
    axes[0].legend(frameon=False)
    axes[1].bar(x, [c["peak_allocated_mib"] for c in cases], color=["#245B82", "#3F8A8C", "#68A691", "#A8C686"][:len(cases)])
    axes[1].set(ylabel="Пик allocated, МиБ", title="Выделения тензоров PyTorch на GPU")
    for i,c in enumerate(cases):
        axes[1].text(i,c["peak_allocated_mib"]+2,f"{c['peak_allocated_mib']:.1f}",ha="center")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("YOLO11s, 10 классов · RTX 4060 Ti · batch=1", fontsize=14, fontweight="bold")
    fig.text(.5,.01,"Случайная инициализация; без I/O, preprocessing и NMS. Число повторов — в benchmark.json.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.93))
    fig.savefig(args.output/"latency_memory.png",dpi=170)
    fig.savefig(args.output/"latency_memory.svg")
    plt.close(fig)
    print("Saved figures to",args.output)


if __name__ == "__main__":
    main()
