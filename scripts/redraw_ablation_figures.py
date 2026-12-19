# -*- coding: utf-8 -*-
"""
单档消融实验图表只读轻量重绘脚本 (scripts/redraw_ablation_figures.py)

在不重新训练任何模型、不改动任何核心评估/仿真计算逻辑的前提下，
只读加载 `data/ablation_desync{0,2,6,10}.npz`、`runs/ablation_desync{0,2,6,10}/metrics.json`
及各档 `cnn/history.csv`、`mlp/history.csv`，修正三类视觉排版细节并重绘 300 DPI 单档图表:
  1. `snr_and_trace.png`  : 将淡红抖动区图例精确表述为 `主 PoI 抖动窗口 (±d)`，避免与三点脉冲全包络混淆；
  2. `sr_comparison.png`  : 将图例移至绘图框外底部居中多列排布，彻底消除右下角图例对 CPA 上升曲线的遮挡；
  3. `training_curve.png` : 将横轴 Epoch 刻度固定为纯整数刻度（如 2, 4, ..., 20），消除 2.5/7.5 等小数刻度。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import load_raw_sca_data
from evaluate import PALETTE, compute_snr_curve, configure_chinese_matplotlib


def redraw_snr_and_trace(
    X_profiling: np.ndarray,
    snr_curve: np.ndarray,
    poi_main: Optional[int],
    desync_max: int,
    out_path: Path,
) -> None:
    """重绘示例功耗轨迹与 SNR 峰值定位图（精确标注 `主 PoI 抖动窗口 (±d)`）。"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.0), sharex=True, constrained_layout=True)
    t = np.arange(X_profiling.shape[1])

    sample_colors = ["#7FA8C9", "#9BB89F", "#C9A581"]
    for idx in range(min(3, X_profiling.shape[0])):
        ax1.plot(t, X_profiling[idx], color=sample_colors[idx], alpha=0.65, linewidth=0.9, label=f"示例轨迹 #{idx+1}")
    ax1.plot(t, np.mean(X_profiling[:300], axis=0), color="#1F2D3D", linewidth=1.6, label="局部均值包络")
    if poi_main is not None:
        ax1.axvline(poi_main, color=PALETTE["poi"], linestyle="--", linewidth=1.2, label=f"预设真实 PoI (t={poi_main})")
        if desync_max > 0:
            ax1.axvspan(
                max(0, poi_main - desync_max),
                min(X_profiling.shape[1] - 1, poi_main + desync_max),
                color=PALETTE["poi"],
                alpha=0.10,
                label=f"主 PoI 抖动窗口 (±{desync_max})",
            )
    ax1.set_ylabel("归一化前功耗幅值 (a.u.)")
    ax1.set_title("AES-128 首轮 SubBytes 功耗轨迹波形与信噪比 (SNR) 泄露定位", fontsize=12, fontweight="bold")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.5, ncol=2, framealpha=0.92)

    peak_t = int(np.argmax(snr_curve))
    peak_val = float(snr_curve[peak_t])
    ax2.plot(t, snr_curve, color=PALETTE["SCACNN1D"], linewidth=1.7, label="实测 SNR(t) 曲线")
    ax2.fill_between(t, 0, snr_curve, color=PALETTE["SCACNN1D"], alpha=0.14)
    ax2.scatter([peak_t], [peak_val], color=PALETTE["poi"], zorder=5, s=42)
    ax2.annotate(
        f"SNR 实测峰值: t={peak_t}\n(SNR={peak_val:.3f})",
        xy=(peak_t, peak_val),
        xytext=(min(X_profiling.shape[1] * 0.68, peak_t + 8), peak_val * 0.78),
        arrowprops={"arrowstyle": "->", "color": PALETTE["poi"], "lw": 1.1},
        fontsize=9,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF8F6", "ec": PALETTE["poi"], "alpha": 0.92},
    )
    if poi_main is not None:
        ax2.axvline(poi_main, color=PALETTE["poi"], linestyle="--", linewidth=1.2, label=f"预设真实 PoI (t={poi_main})")

    ax2.set_xlabel("采样时间点索引 (Time Sample)")
    ax2.set_ylabel("信噪比 (SNR)")
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=9, framealpha=0.92)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def redraw_sr_comparison(
    methods_data: Sequence[Dict[str, Any]],
    num_experiments: int,
    out_path: Path,
) -> None:
    """
    重绘 Success Rate (SR) 对比图：
    将图例置于坐标框外底部居中横向双列排布，确保 1..500 全区间曲线（尤其是强抖动下 350~485 条处上升的 CPA 绿线）零遮挡。
    """
    fig, ax = plt.subplots(figsize=(8.2, 5.25), constrained_layout=True)
    m_traces = len(methods_data[0]["sr_curve"])
    x = np.arange(1, m_traces + 1)

    ax.axhline(90.0, color=PALETTE["muted"], linestyle="--", linewidth=1.1, label="90% 成功率参考线")

    for res in methods_data:
        name = res["name"]
        color = PALETTE.get(name, "#333333")
        sr_pct = np.asarray(res["sr_curve"], dtype=np.float64) * 100.0
        ax.plot(x, sr_pct, color=color, linewidth=2.0, label=f"{name} (最终 SR={sr_pct[-1]:.1f}%)")

    ax.set_title(f"一阶密钥恢复成功率 (Success Rate) 对比曲线 ({num_experiments} 次随机洗牌)", fontsize=12, fontweight="bold")
    ax.set_xlabel("攻击轨迹数量 (Number of Attack Traces)")
    ax.set_ylabel("首位密钥命中成功率 SR (%)")
    ax.set_xlim(1, m_traces)
    ax.set_ylim(-2.0, 104.0)
    ax.grid(True)

    # 图框外底部居中双列图例，彻底杜绝遮挡任何曲线区域
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=9.0,
        framealpha=0.95,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def redraw_training_curves(
    exp_dir: Path,
    methods_data: Sequence[Dict[str, Any]],
    out_path: Path,
) -> bool:
    """重绘训练收敛曲线：固定横轴为纯整数轮次刻度（如 2, 4, ..., 20），消除 2.5/7.5 等小数刻度。"""
    valid_histories = []
    max_ep = 0

    for res in methods_data:
        if res.get("model_type") == "cpa":
            continue
        csv_rel = res.get("history_csv_path")
        csv_path = (PROJECT_ROOT / csv_rel) if csv_rel else (exp_dir / res["model_type"] / "history.csv")
        if not csv_path.is_file():
            continue

        epochs, tr_loss, va_loss, tr_acc, va_acc = [], [], [], [], []
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                epochs.append(int(row["epoch"]))
                tr_loss.append(float(row["train_loss"]))
                va_loss.append(float(row["val_loss"]))
                tr_acc.append(float(row["train_acc"]) * 100.0)
                va_acc.append(float(row["val_acc"]) * 100.0)

        if epochs:
            max_ep = max(max_ep, max(epochs))
            valid_histories.append(
                {
                    "name": res["name"],
                    "best_epoch": int(res["best_epoch"]),
                    "epochs": epochs,
                    "train_loss": tr_loss,
                    "val_loss": va_loss,
                    "train_acc": tr_acc,
                    "val_acc": va_acc,
                }
            )

    if not valid_histories:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)

    for item in valid_histories:
        name = item["name"]
        color = PALETTE.get(name, "#333333")
        ep = item["epochs"]
        ax1.plot(ep, item["train_loss"], color=color, linestyle="--", alpha=0.65, linewidth=1.3, label=f"{name} 训练损失")
        ax1.plot(ep, item["val_loss"], color=color, linestyle="-", linewidth=1.9, label=f"{name} 验证损失")

        ax2.plot(ep, item["train_acc"], color=color, linestyle="--", alpha=0.65, linewidth=1.3, label=f"{name} 训练准确率")
        ax2.plot(ep, item["val_acc"], color=color, linestyle="-", linewidth=1.9, label=f"{name} 验证准确率")

        if item["best_epoch"] in ep:
            idx = ep.index(item["best_epoch"])
            ax1.scatter([item["best_epoch"]], [item["val_loss"][idx]], color=color, s=36, zorder=5)
            ax2.scatter([item["best_epoch"]], [item["val_acc"][idx]], color=color, s=36, zorder=5)

    if max_ep >= 16 and max_ep % 2 == 0:
        int_ticks = list(range(2, max_ep + 1, 2))
    elif max_ep >= 10:
        int_ticks = [1] + list(range(3, max_ep + 1, 2))
    else:
        int_ticks = list(range(1, max_ep + 1))

    for ax in (ax1, ax2):
        ax.set_xlim(0.6, max_ep + 0.4)
        ax.set_xticks(int_ticks)

    ax1.set_title("训练与验证交叉熵损失收敛曲线", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("训练轮次 (Epoch)")
    ax1.set_ylabel("交叉熵损失 (Cross-Entropy Loss)")
    ax1.grid(True)
    ax1.legend(fontsize=8.5, framealpha=0.92)

    ax2.set_title("单条轨迹中间值分类准确率曲线", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("训练轮次 (Epoch)")
    ax2.set_ylabel("分类准确率 (%)")
    ax2.grid(True)
    ax2.legend(fontsize=8.5, framealpha=0.92)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def process_one_level(desync_level: int) -> None:
    exp_dir = PROJECT_ROOT / "runs" / f"ablation_desync{desync_level}"
    metrics_path = exp_dir / "metrics.json"
    fig_dir = exp_dir / "figures"

    mdata = json.loads(metrics_path.read_text(encoding="utf-8"))
    npz_path = PROJECT_ROOT / mdata["dataset"]["source_path"]
    target_byte = int(mdata["dataset"]["byte_index"])

    raw = load_raw_sca_data(npz_path, leakage="hw", byte_index=target_byte)
    snr_curve = compute_snr_curve(raw["X_profiling"], raw["Y_profiling"])

    redraw_snr_and_trace(
        X_profiling=raw["X_profiling"],
        snr_curve=snr_curve,
        poi_main=raw.get("poi_main"),
        desync_max=int(desync_level),
        out_path=fig_dir / "snr_and_trace.png",
    )
    redraw_sr_comparison(
        methods_data=mdata["methods"],
        num_experiments=int(mdata["num_experiments"]),
        out_path=fig_dir / "sr_comparison.png",
    )
    redraw_training_curves(
        exp_dir=exp_dir,
        methods_data=mdata["methods"],
        out_path=fig_dir / "training_curve.png",
    )
    print(f"[OK] 已完成 desync_max={desync_level} 单档图表只读重绘: {fig_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="只读重绘消融实验单档图表（修正图例遮挡与整数轮次刻度）")
    parser.add_argument("--desync-levels", type=int, nargs="+", default=[0, 2, 6, 10], help="需重绘的抖动档位")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    font_name = configure_chinese_matplotlib()
    print(f"[启动只读重绘] 字体={font_name} | 档位={args.desync_levels}")
    for d in args.desync_levels:
        process_one_level(int(d))


if __name__ == "__main__":
    main()
