#!/usr/bin/env python3
"""为有监督实验生成可复现的 SVG 图（只读已有 CSV，不重新训练）。

输出：
    reports/figures/lr_train_loss.svg
    reports/figures/lr_test_loss.svg
    reports/figures/lr_grid_heatmap.svg
    reports/figures/knn_k_curve.svg
    reports/figures/tree_depth_curve.svg
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Sequence

from svg_plot import heatmap, line_chart

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUPERVISED_DIR = PROJECT_ROOT / "reports" / "experiments" / "supervised"
CURVE_CSV = PROJECT_ROOT / "reports" / "experiments" / "logreg_curves.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def lr_curves() -> list[dict[str, str]]:
    return read_csv(CURVE_CSV)


def plot_lr_losses(rows: list[dict[str, str]], out_dir: Path) -> None:
    configs: list[str] = []
    for row in rows:
        if row["config_id"] not in configs:
            configs.append(row["config_id"])
    train_series = []
    test_series = []
    for config in configs:
        points = [row for row in rows if row["config_id"] == config]
        x = [int(row["epoch"]) for row in points]
        train_series.append(
            {
                "name": config,
                "x": x,
                "y": [float(row["train_loss"]) for row in points],
            }
        )
        test_series.append(
            {
                "name": config,
                "x": x,
                "y": [float(row["test_loss"]) for row in points],
            }
        )
    line_chart(
        out_dir / "lr_train_loss.svg",
        train_series,
        "LR 训练损失（logreg_curves，seed=7，200 epoch，4 个配置）",
        "epoch",
        "训练损失（平均交叉熵 + 0.5·l2·||w||²）",
        xticks=[0, 50, 100, 150, 200],
        y_format=".2f",
        show_points=False,
    )
    line_chart(
        out_dir / "lr_test_loss.svg",
        test_series,
        "LR 测试损失（logreg_curves，seed=7，200 epoch，4 个配置）",
        "epoch",
        "测试损失（平均交叉熵）",
        xticks=[0, 50, 100, 150, 200],
        y_format=".2f",
        show_points=False,
    )


def plot_lr_heatmap(rows: list[dict[str, str]], out_dir: Path) -> None:
    lrs = sorted({float(row["lr"]) for row in rows})
    l2s = sorted({float(row["l2"]) for row in rows})
    lookup = {(float(row["lr"]), float(row["l2"])): float(row["mean_macro_f1"]) for row in rows}
    values = [[lookup[(lr, l2)] for l2 in l2s] for lr in lrs]
    heatmap(
        out_dir / "lr_grid_heatmap.svg",
        [f"lr={lr:g}" for lr in lrs],
        [f"l2={l2:g}" for l2 in l2s],
        values,
        "LR 5 折验证 mean Macro-F1（holdout seed=2026，CV seed=42）",
        "l2",
        "lr",
        value_format=".3f",
    )


def plot_model_curve(
    rows: list[dict[str, str]], model: str, x_field: str,
    out_dir: Path, output_name: str, title: str, xlabel: str,
) -> None:
    selected = [row for row in rows if row["model"] == model]
    selected.sort(key=lambda row: float(row[x_field]))
    line_chart(
        out_dir / output_name,
        [
            {
                "name": f"{model}（{x_field}）",
                "x": [float(row[x_field]) for row in selected],
                "y": [float(row["mean_macro_f1"]) for row in selected],
            }
        ],
        title,
        xlabel,
        "5 折验证 mean Macro-F1",
        xticks=[float(row[x_field]) for row in selected],
        y_format=".3f",
        show_points=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成有监督实验 SVG 图")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "reports" / "figures"))
    args = parser.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    curves = lr_curves()
    if not curves:
        raise SystemExit("logreg_curves.csv 为空")
    plot_lr_losses(curves, out_dir)

    lr_rows = read_csv(SUPERVISED_DIR / "lr_search_summary.csv")
    plot_lr_heatmap(lr_rows, out_dir)

    model_rows = read_csv(SUPERVISED_DIR / "models_search_summary.csv")
    plot_model_curve(
        model_rows,
        "KNN",
        "k",
        out_dir,
        "knn_k_curve.svg",
        "KNN k 与 5 折验证 mean Macro-F1（holdout seed=2026，CV seed=42）",
        "k",
    )
    plot_model_curve(
        model_rows,
        "DecisionTree",
        "max_depth",
        out_dir,
        "tree_depth_curve.svg",
        "决策树 max_depth 与 5 折验证 mean Macro-F1（holdout seed=2026，CV seed=42）",
        "max_depth",
    )

    print(f"figures: {out_dir}")
    for name in (
        "lr_train_loss.svg",
        "lr_test_loss.svg",
        "lr_grid_heatmap.svg",
        "knn_k_curve.svg",
        "tree_depth_curve.svg",
    ):
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
