"""Generate a compact comparison of gate counts, scheduled GHZ layers and energy error."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = args.data
    tables = [pd.read_csv(data / name / "summary.csv") for name in
              ("selector_main", "selector_fourier", "selector_amp", "selector_wide", "selector_full")]
    table = pd.concat(tables, ignore_index=True)
    if table.duplicated(["circuit", "device"]).any():
        raise ValueError("Duplicate comparison")
    table.to_csv(args.out / "selector.csv", index=False)
    fourier = table.query("family == 'qft' and device == 'fez'").sort_values("size_qubits")
    ghz = pd.read_csv(data / "ghz_control/control.csv").pivot(index="n", columns="mode", values="depth_2q")
    energy = pd.read_csv(data / "ising_fresh/energy.csv").groupby("mode")[["error", "corrected_error"]].mean()
    energy = energy.loc[["o3", "special", "selected"]]
    colors = ["#516581", "#c26620", "#00796b"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    ax = axes[0]
    for key, label, color in zip(("o3", "special", "selected"), ("O3", "Qiskit QFT", "QTA"), colors):
        ax.plot(fourier.size_qubits, fourier[key], color=color, label=label, marker="o", markersize=4)
    ax.set(title="Фурье на Fez", xlabel="Кубиты", ylabel="Двухкубитные вентили", xticks=[6, 16, 24, 40])
    ax = axes[1]
    x = np.arange(len(ghz))
    for offset, key, label, color in zip([-.26, 0., .26], ("fifo", "longest", "relaxed"),
                                         ("Обход в ширину", "Длинные ветви первыми", "Запас 25 %"), colors):
        ax.bar(x + offset, ghz[key], width=.25, label=label, color=color)
    ax.set_xticks(x, ghz.index)
    ax.set(title="Подготовка GHZ на Fez", xlabel="Кубиты", ylabel="Двухкубитные слои", ylim=(0, 29))
    ax = axes[2]
    x = np.arange(3)
    ax.bar(x - .19, energy.error, .38, color=colors[0], label="Без коррекции")
    ax.bar(x + .19, energy.corrected_error, .38, color=colors[-1], label="С коррекцией")
    ax.set_xticks(x, ["O3", "Синтез Qiskit", "QTA"])
    ax.set(title="Энергия Изинга в Aer", ylabel="Средняя абсолютная ошибка на узел")
    ax.set_ylim(0, 1.4 * energy.to_numpy().max())
    for axis in axes:
        axis.legend(frameon=False, loc="upper left", fontsize=8)
        axis.grid(axis="y", alpha=.15)
        axis.spines[["right", "top"]].set_visible(False)
    for ext in ["pdf", "png"]:
        fig.savefig(args.out / f"results.{ext}", dpi=190)


if __name__ == "__main__":
    main()
