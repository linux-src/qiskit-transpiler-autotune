"""Plot the structured synthesis experiment and summarize gate ratios."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    table = pd.read_csv(args.data / "line_sparse/comparison.csv")
    transfer = pd.read_csv(args.data / "line_transfer/runs.csv")
    extra = []
    for cid, group in transfer.groupby("circuit"):
        family, size = cid.rsplit("_", 1)
        plain = group.query("strategy == 'o3'")
        line = group.query("strategy == 'line'").iloc[0]
        extra.append(dict(device=line.device, family=family, qubits=int(size), circuit=cid,
                          n_2q=line.n_2q, o3=plain.n_2q.min(), time_s=line.time_s, budget=plain.time_s.sum(),
                          depth=line.depth, o3_depth=plain.depth.min(), log_esp=line.log_esp,
                          o3_best_log_esp=plain.log_esp.max()))
    full = pd.concat([table, pd.DataFrame(extra)], ignore_index=True)
    full["ratio"] = full.n_2q / full.o3
    full.to_csv(args.out / "all.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, family, title in zip(axes, ["vqe_two_local", "qft", "qftentangled"],
                                 ["VQE · TwoLocal", "Фурье", "Фурье после GHZ"]):
        group = full[full.family == family].sort_values("qubits")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=.2)
        for device, marker, color in zip(["torino", "sherbrooke", "fez"], ["o", "s", "^"],
                                         ["#006a75", "#7956af", "#c34912"]):
            sub = group[group.device == device]
            ax.plot(sub.qubits, 100 * (1 - sub.ratio), marker=marker, color=color, label=device.title(),
                    markerfacecolor="white", markersize=5, linewidth=1.4)
        ax.set_xticks([6, 16, 24, 32, 40, 48])
        ax.set_xlabel("Кубиты")
        ax.spines[["right", "top"]].set_visible(False)
        subset = group[group.device != "fez"]
        print(family, len(subset), np.exp(np.log(subset.ratio).mean()))
    axes[0].set_ylabel("Снижение числа двухкубитных вентилей, %")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Один запуск синтеза против лучшего из 20 запусков O3", fontsize=15)
    for ext in ["pdf", "png"]:
        fig.savefig(args.out / f"line.{ext}", dpi=200)


if __name__ == "__main__":
    main()
