# -*- coding: utf-8 -*-
"""
多档时钟抖动 (Desynchronization) 消融实验汇总与可视化脚本 (scripts/summarize_desync_ablation.py)

读取 `runs/ablation_desync{0,2,6,10}/metrics.json` 及各档 `cnn/history.json`、`mlp/history.json`（与 `history.csv`），
自动汇总生成:
  1. `runs/ablation_desync_summary.json` : 结构化消融总表数据
  2. `runs/ablation_desync_summary.md`   : 中文学术对比报告
  3. `runs/ablation_desync_summary.png`  : 300 DPI 多子图汇总对比大图（左侧 2x2 四档 GE 收敛曲线 + 右侧抗抖动退化曲线）
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import load_raw_sca_data
from evaluate import PALETTE, compute_snr_curve, configure_chinese_matplotlib


PRIOR_ENTROPY_NATS = -sum((math.comb(8, c) / 256.0) * math.log(math.comb(8, c) / 256.0) for c in range(9))


def fmt_rhu(val: float, decimals: int = 4) -> str:
    """按十进制标准 ROUND_HALF_UP 四舍五入格式化浮点数。"""
    q = Decimal("1") if decimals <= 0 else Decimal("0." + "0" * (decimals - 1) + "1")
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


METHOD_ORDER = ["SCACNN1D", "SCAMLP", "CPA"]
METHOD_LABELS = {
    "SCACNN1D": "SCACNN1D (1D-CNN)",
    "SCAMLP": "SCAMLP (MLP 基线)",
    "CPA": "CPA (皮尔逊相关基线)",
}
METHOD_MARKERS = {
    "SCACNN1D": "o",
    "SCAMLP": "s",
    "CPA": "^",
}


def load_history_best_stats(run_subdir: Path) -> Dict[str, Any]:
    """
    从模型训练目录只读提取最优 val_loss 及其对应轮次。
    优先读取 `best_model.pt` 中保存的未舍入原始双精度浮点值避免二次舍入误差，若权重文件不存在则回退读取 `history.csv`。
    """
    csv_path = run_subdir / "history.csv"
    json_path = run_subdir / "history.json"
    ckpt_path = run_subdir / "best_model.pt"

    best_epoch: Optional[int] = None
    best_val_loss: Optional[float] = None
    best_val_acc: Optional[float] = None
    total_epochs = 0
    total_time_sec: Optional[float] = None

    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            total_epochs = len(reader)
            elapsed_sum = 0.0
            for row in reader:
                v_loss = float(row["val_loss"])
                v_acc = float(row["val_acc"])
                ep = int(row["epoch"])
                elapsed_sum += float(row.get("elapsed_sec", 0.0))
                if best_val_loss is None or v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_val_acc = v_acc
                    best_epoch = ep
            total_time_sec = round(elapsed_sum, 3)

    if json_path.is_file():
        with json_path.open("r", encoding="utf-8") as f_j:
            jdata = json.load(f_j)
            total_time_sec = jdata.get("total_train_time_sec", total_time_sec)

    best_val_loss_raw = best_val_loss
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if "best_val_loss" in ckpt:
            best_val_loss_raw = float(ckpt["best_val_loss"])
        if "best_val_acc" in ckpt:
            best_val_acc = float(ckpt["best_val_acc"])
        if "best_epoch" in ckpt:
            best_epoch = int(ckpt["best_epoch"])

    mi_raw = (PRIOR_ENTROPY_NATS - best_val_loss_raw) if best_val_loss_raw is not None else None

    return {
        "history_csv": str(csv_path) if csv_path.is_file() else None,
        "total_epochs": total_epochs,
        "best_epoch": best_epoch,
        "best_val_loss_raw": best_val_loss_raw,
        "best_val_loss": float(fmt_rhu(best_val_loss_raw, 6)) if best_val_loss_raw is not None else None,
        "best_val_loss_4dp": fmt_rhu(best_val_loss_raw, 4) if best_val_loss_raw is not None else None,
        "perceived_mi_raw": mi_raw,
        "perceived_mi_4dp": fmt_rhu(mi_raw, 4) if mi_raw is not None else None,
        "best_val_acc": round(best_val_acc, 6) if best_val_acc is not None else None,
        "train_time_sec": total_time_sec,
    }


def collect_ablation_records(
    runs_root: Path,
    desync_levels: Sequence[int],
) -> List[Dict[str, Any]]:
    """收集全部抖动档位的评估指标与训练收敛元数据。"""
    records: List[Dict[str, Any]] = []
    for d in desync_levels:
        exp_dir = runs_root / f"ablation_desync{d}"
        metrics_file = exp_dir / "metrics.json"
        if not metrics_file.is_file():
            raise FileNotFoundError(f"缺少档位 desync_max={d} 的评估文件: {metrics_file}")

        with metrics_file.open("r", encoding="utf-8") as f:
            mdata = json.load(f)

        cnn_hist = load_history_best_stats(exp_dir / "cnn")
        mlp_hist = load_history_best_stats(exp_dir / "mlp")
        hist_map = {
            "SCACNN1D": cnn_hist,
            "SCAMLP": mlp_hist,
        }

        methods_by_name: Dict[str, Dict[str, Any]] = {}
        for item in mdata["methods"]:
            name = item["name"]
            ge_curve = item["ge_curve"]
            sr_curve = item["sr_curve"]
            idx_100 = min(99, len(ge_curve) - 1)
            enriched = {
                **item,
                "ge_at_100": round(float(ge_curve[idx_100]), 4),
                "sr_at_100": round(float(sr_curve[idx_100]), 4),
            }
            if name in hist_map:
                enriched["train_summary"] = hist_map[name]
            methods_by_name[name] = enriched

        snr_info = dict(mdata["snr"])
        npz_candidate = PROJECT_ROOT / mdata["dataset"]["source_path"]
        if npz_candidate.is_file():
            raw_npz = load_raw_sca_data(npz_candidate, leakage="hw", byte_index=int(mdata["dataset"]["byte_index"]))
            snr_info["peak_value_raw"] = float(np.max(compute_snr_curve(raw_npz["X_profiling"], raw_npz["Y_profiling"])))
        else:
            snr_info["peak_value_raw"] = float(snr_info["peak_value"])

        records.append(
            {
                "desync_max": int(d),
                "exp_dir": str(exp_dir),
                "dataset": mdata["dataset"],
                "num_experiments": mdata["num_experiments"],
                "snr": snr_info,
                "methods": methods_by_name,
            }
        )
    return records


def plot_ablation_summary(
    records: Sequence[Dict[str, Any]],
    out_png: Path,
) -> None:
    """
    绘制 300 DPI 多档时钟抖动消融汇总大图:
      - 左侧 2x2 子图: desync_max = 0, 2, 6, 10 四档下的 Guessing Entropy 收敛曲线对比；
      - 右上子图: 稳定达到 GE < 1 所需攻击轨迹数随 desync_max 的退化趋势（标注 >500 未收敛点）；
      - 右下子图: 固定攻击预算 (100 条中期 vs 500 条全量) 下平均密钥排名 GE 随 desync_max 退化对比。
    """
    fig = plt.figure(figsize=(15.6, 8.4), constrained_layout=True)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.02, 1.02, 1.18])

    max_traces = int(records[0]["dataset"]["evaluated_attack_traces"])
    num_exp = int(records[0]["num_experiments"])

    # 1. 左侧 2x2 子图: 各档 GE 曲线
    panel_titles = {
        0: "(a) 零抖动基准 (desync_max = 0)",
        2: "(b) 轻度时钟抖动 (desync_max = ±2)",
        6: "(c) 中度时钟抖动 (desync_max = ±6)",
        10: "(d) 强时钟抖动 (desync_max = ±10)",
    }

    for idx, rec in enumerate(records[:4]):
        row, col = divmod(idx, 2)
        ax = fig.add_subplot(gs[row, col])
        d = rec["desync_max"]
        snr_peak = rec["snr"]["peak_value"]
        snr_t = rec["snr"]["peak_sample"]

        x = np.arange(1, max_traces + 1)
        ax.axhline(127.5, color=PALETTE["muted"], linestyle=":", linewidth=1.0, label="随机猜测 (127.5)")
        ax.axhline(1.0, color=PALETTE["poi"], linestyle="--", linewidth=1.1, label="收敛阈值 (GE=1)")

        for m_name in METHOD_ORDER:
            if m_name not in rec["methods"]:
                continue
            m_info = rec["methods"][m_name]
            ge = np.asarray(m_info["ge_curve"], dtype=np.float64)
            color = PALETTE.get(m_name, "#333333")
            stable_n = m_info["stable_traces_ge_lt_1"]
            if stable_n is not None:
                lbl = f"{m_name} (稳定GE<1: {stable_n}条)"
            else:
                lbl = f"{m_name} (末尾GE={ge[-1]:.1f})"
            ax.plot(x, ge, color=color, linewidth=1.9, label=lbl)
            if stable_n is not None and 1 <= stable_n <= max_traces:
                ax.scatter([stable_n], [ge[stable_n - 1]], color=color, s=30, zorder=5)

        title_str = panel_titles.get(d, f"desync_max = ±{d}")
        ax.set_title(f"{title_str} | 峰值 SNR={snr_peak:.3f} (t={snr_t})", fontsize=10.8, fontweight="bold")
        ax.set_xlim(1, max_traces)
        ax.set_ylim(-4.0, 142.0)
        if row == 1:
            ax.set_xlabel("攻击轨迹数量 (Attack Traces)")
        if col == 0:
            ax.set_ylabel("平均密钥排名 GE")
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # 2. 右上子图: 稳定达到 GE < 1 所需轨迹数退化对比
    ax_top_r = fig.add_subplot(gs[0, 2])
    desync_vals = [r["desync_max"] for r in records]
    cap_y = max_traces + 42

    ax_top_r.axhline(0, color="#CCCCCC", linewidth=0.75, zorder=1)
    ax_top_r.axhline(
        max_traces,
        color=PALETTE["poi"],
        linestyle="--",
        linewidth=1.15,
        label=f"评估轨迹上限 ({max_traces} 条)",
    )

    for m_name in METHOD_ORDER:
        color = PALETTE.get(m_name, "#333333")
        marker = METHOD_MARKERS.get(m_name, "o")
        y_vals = []
        capped_flags = []
        for r in records:
            st = r["methods"][m_name]["stable_traces_ge_lt_1"]
            if st is None:
                y_vals.append(cap_y)
                capped_flags.append(True)
            else:
                y_vals.append(int(st))
                capped_flags.append(False)

        ax_top_r.plot(
            desync_vals,
            y_vals,
            color=color,
            marker=marker,
            linewidth=2.1,
            markersize=6.5,
            label=METHOD_LABELS[m_name],
        )

        # 逐点标注数值（区分收敛与超出预算）
        for x_d, y_v, is_cap in zip(desync_vals, y_vals, capped_flags):
            if is_cap:
                ax_top_r.scatter([x_d], [y_v], facecolors="white", edgecolors=color, marker=marker, s=65, linewidths=1.8, zorder=6)
                ax_top_r.annotate(
                    f">{max_traces}",
                    xy=(x_d, y_v),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color=color,
                )
            else:
                ha_align = "center"
                if x_d == 0:
                    if m_name == "CPA":
                        xy_off = (-4, 9)
                    elif m_name == "SCACNN1D":
                        xy_off = (9, 5)
                        ha_align = "left"
                    else:
                        xy_off = (0, -14)
                elif x_d == 2:
                    if m_name == "CPA":
                        xy_off = (-3, 8)
                    elif m_name == "SCACNN1D":
                        xy_off = (-5, 8)
                    else:
                        xy_off = (7, -14)
                        ha_align = "left"
                elif x_d == 6:
                    if m_name == "CPA":
                        xy_off = (0, 8)
                    elif m_name == "SCAMLP":
                        xy_off = (-5, 8)
                    else:
                        xy_off = (0, -14)
                else:
                    xy_off = (0, 8) if m_name != "SCAMLP" else (0, -14)

                ax_top_r.annotate(
                    f"{y_v}",
                    xy=(x_d, y_v),
                    xytext=xy_off,
                    textcoords="offset points",
                    ha=ha_align,
                    fontsize=8.3,
                    color=color,
                    fontweight="bold",
                )

    ax_top_r.set_title("(e) 稳定达到 GE < 1 所需攻击轨迹数退化对比", fontsize=11.0, fontweight="bold")
    ax_top_r.set_xlabel("最大随机时钟抖动幅度 desync_max (采样点)")
    ax_top_r.set_ylabel("所需攻击轨迹数 (越少越优)")
    ax_top_r.set_xticks(desync_vals)
    ax_top_r.set_xlim(-0.7, max(desync_vals) + 0.8)
    ax_top_r.set_ylim(-42, cap_y + 52)
    ax_top_r.grid(True)
    ax_top_r.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

    # 3. 右下子图: 固定预算 (100 条中期 vs 500 条全量) 下 GE 随抖动增大退化趋势
    ax_bot_r = fig.add_subplot(gs[1, 2])
    ax_bot_r.axhline(127.5, color=PALETTE["muted"], linestyle=":", linewidth=1.0)
    ax_bot_r.axhline(1.0, color=PALETTE["poi"], linestyle="--", linewidth=1.0, label="GE = 1.0 阈值")

    for m_name in METHOD_ORDER:
        color = PALETTE.get(m_name, "#333333")
        marker = METHOD_MARKERS.get(m_name, "o")
        ge_500 = [r["methods"][m_name]["final_ge"] for r in records]
        ge_100 = [r["methods"][m_name]["ge_at_100"] for r in records]

        ax_bot_r.plot(
            desync_vals,
            ge_500,
            color=color,
            linestyle="-",
            marker=marker,
            linewidth=2.1,
            markersize=6.2,
            label=f"{m_name} @ {max_traces} 条 (最终 GE)",
        )
        ax_bot_r.plot(
            desync_vals,
            ge_100,
            color=color,
            linestyle="--",
            marker=marker,
            markerfacecolor="white",
            alpha=0.72,
            linewidth=1.4,
            markersize=5.2,
            label=f"{m_name} @ 100 条 (中期 GE)",
        )

    ax_bot_r.set_title("(f) 固定轨迹预算下猜测熵 (GE) 抗抖动退化曲线", fontsize=11.0, fontweight="bold")
    ax_bot_r.set_xlabel("最大随机时钟抖动幅度 desync_max (采样点)")
    ax_bot_r.set_ylabel("平均密钥排名 GE (越接近 0 越好)")
    ax_bot_r.set_xticks(desync_vals)
    ax_bot_r.set_xlim(-0.7, max(desync_vals) + 0.8)
    max_ge_r = max(
        max(r["methods"][m]["ge_at_100"] for r in records for m in METHOD_ORDER),
        max(r["methods"][m]["final_ge"] for r in records for m in METHOD_ORDER),
    )
    ax_bot_r.set_ylim(-4.0, max(50.0, min(142.0, max_ge_r + 14.0)))
    ax_bot_r.grid(True)
    ax_bot_r.legend(loc="upper left", fontsize=7.6, ncol=2, framealpha=0.92)

    ds0 = records[0]["dataset"]
    fig.suptitle(
        f"AES-128 侧信道多档时钟抖动消融实验汇总 "
        f"(byte_index={ds0['byte_index']}, 真值密钥={ds0['true_key_hex']}, "
        f"noise_std={ds0['noise_std']}, {num_exp} 次随机洗牌平均)",
        fontsize=13.2,
        fontweight="bold",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_summary_files(
    records: Sequence[Dict[str, Any]],
    out_json: Path,
    out_md: Path,
    out_png: Path,
) -> None:
    """导出结构化 JSON 与中文 Markdown 消融汇总表。"""
    compact_levels = []
    for rec in records:
        methods_clean = {}
        for m_name in METHOD_ORDER:
            if m_name not in rec["methods"]:
                continue
            m = rec["methods"][m_name]
            entry: Dict[str, Any] = {
                "single_trace_acc": m.get("single_trace_acc"),
                "first_traces_ge_lt_1": m["first_traces_ge_lt_1"],
                "stable_traces_ge_lt_1": m["stable_traces_ge_lt_1"],
                "ge_at_100": m["ge_at_100"],
                "sr_at_100": m["sr_at_100"],
                "final_ge": m["final_ge"],
                "final_sr": m["final_sr"],
                "recovered_key_hex": m["recovered_key_hex"],
                "key_recovered_exact": m["key_recovered_exact"],
            }
            if "train_summary" in m:
                entry["best_epoch"] = m["train_summary"]["best_epoch"]
                entry["best_val_loss_raw"] = m["train_summary"]["best_val_loss_raw"]
                entry["best_val_loss"] = m["train_summary"]["best_val_loss"]
                entry["best_val_loss_4dp"] = m["train_summary"]["best_val_loss_4dp"]
                entry["perceived_mi_raw"] = m["train_summary"]["perceived_mi_raw"]
                entry["perceived_mi_4dp"] = m["train_summary"]["perceived_mi_4dp"]
                entry["best_val_acc"] = m["train_summary"]["best_val_acc"]
                entry["train_time_sec"] = m["train_summary"]["train_time_sec"]
            if "cpa_peak_corr" in m:
                entry["cpa_peak_corr"] = m["cpa_peak_corr"]
                entry["cpa_peak_sample"] = m["cpa_peak_sample"]
            methods_clean[m_name] = entry

        compact_levels.append(
            {
                "desync_max": rec["desync_max"],
                "exp_dir": rec["exp_dir"],
                "true_key_hex": rec["dataset"]["true_key_hex"],
                "evaluated_attack_traces": rec["dataset"]["evaluated_attack_traces"],
                "snr_peak_sample": rec["snr"]["peak_sample"],
                "snr_peak_value": rec["snr"]["peak_value"],
                "snr_peak_value_raw": rec["snr"]["peak_value_raw"],
                "snr_poi_offset": rec["snr"]["poi_offset"],
                "methods": methods_clean,
            }
        )

    snr_first_raw = compact_levels[0]["snr_peak_value_raw"]
    snr_last_raw = compact_levels[-1]["snr_peak_value_raw"]
    snr_ratio_raw = snr_first_raw / snr_last_raw

    payload = {
        "experiment": "aes128_sca_desync_ablation",
        "desync_levels": [r["desync_max"] for r in records],
        "num_experiments": records[0]["num_experiments"],
        "byte_index": records[0]["dataset"]["byte_index"],
        "true_key_hex": records[0]["dataset"]["true_key_hex"],
        "noise_std": records[0]["dataset"]["noise_std"],
        "prior_entropy_nats_raw": PRIOR_ENTROPY_NATS,
        "prior_entropy_nats_4dp": fmt_rhu(PRIOR_ENTROPY_NATS, 4),
        "snr_attenuation_ratio_raw": snr_ratio_raw,
        "snr_attenuation_ratio_2dp": fmt_rhu(snr_ratio_raw, 2),
        "snr_attenuation_ratio_1dp": fmt_rhu(snr_ratio_raw, 1),
        "summary_figure": str(out_png),
        "levels": compact_levels,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f_j:
        json.dump(payload, f_j, indent=2, ensure_ascii=False)

    max_atk = records[0]["dataset"]["evaluated_attack_traces"]
    md_lines = [
        "# AES-128 侧信道多档时钟抖动 (`desync_max = 0, 2, 6, 10`) 消融实验汇总报告",
        "",
        "## 1. 统一实验基准配置",
        f"- **攻击目标字节**: `byte_index = {payload['byte_index']}` | **固定真值密钥字节**: `{payload['true_key_hex']}`",
        f"- **噪声与攻击评估**: `noise_std = {payload['noise_std']}` | Attack 轨迹 `{max_atk}` 条 | 随机洗牌 `{payload['num_experiments']}` 次",
        f"- **汇总大图**: `{out_png}`",
        "",
        "## 2. 四档时钟抖动下 SNR 峰值衰减与模型核心指标总表",
        "",
        "| `desync_max` | Profiling 峰值 SNR (`t`) | 方法 | 最优 `val_loss` (Epoch) | 攻击单条准确率 | 首次 `GE<1` | 稳定 `GE<1` | 中期 GE (`100`条) | 最终 GE (`500`条) | 最终 SR (`500`条) | 恢复密钥 |",
        "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for lvl in compact_levels:
        d = lvl["desync_max"]
        snr_str = f"{fmt_rhu(lvl['snr_peak_value_raw'], 4)} (`t={lvl['snr_peak_sample']}`)"
        for idx_m, m_name in enumerate(METHOD_ORDER):
            if m_name not in lvl["methods"]:
                continue
            m = lvl["methods"][m_name]
            d_cell = f"**±{d}**" if d > 0 else "**0**"
            if idx_m > 0:
                d_cell = f"±{d}" if d > 0 else "0"

            if m.get("best_val_loss_4dp") is not None:
                vloss_str = f"{m['best_val_loss_4dp']} (Ep {m['best_epoch']}, Î={m['perceived_mi_4dp']})"
            elif m.get("cpa_peak_corr") is not None:
                vloss_str = f"\\|r\\|={fmt_rhu(m['cpa_peak_corr'], 4)} (`t={m['cpa_peak_sample']}`)"
            else:
                vloss_str = "—"

            acc_str = f"{m['single_trace_acc']*100:.2f}%" if m.get("single_trace_acc") is not None else "—"
            first_str = str(m["first_traces_ge_lt_1"]) if m["first_traces_ge_lt_1"] is not None else f">{max_atk}"
            stable_str = str(m["stable_traces_ge_lt_1"]) if m["stable_traces_ge_lt_1"] is not None else f">{max_atk}"
            hit_str = "OK" if m["key_recovered_exact"] else "MISS"

            md_lines.append(
                f"| {d_cell} | {snr_str} | **{m_name}** | {vloss_str} | {acc_str} | "
                f"{first_str} | {stable_str} | {m['ge_at_100']:.2f} | {m['final_ge']:.4f} | "
                f"{m['final_sr']*100:.1f}% | `{m['recovered_key_hex']}` ({hit_str}) |"
            )

    md_lines.extend(
        [
            "",
            f"> **口径说明**：表中 `best_val_loss`、感知互信息 `Î(X; Y) = H(Y) − best_val_loss`（精确先验熵 `H(Y) = {fmt_rhu(PRIOR_ENTROPY_NATS, 4)} nats`）及 SNR 衰减倍数（`±0 → ±10` 衰减 **`{payload['snr_attenuation_ratio_2dp']}` 倍**，保留 1 位小数为 **`{payload['snr_attenuation_ratio_1dp']}` 倍**）均由未舍入原始双精度浮点值计算后统一按 `ROUND_HALF_UP` 四舍五入。",
        ]
    )

    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总多档时钟抖动消融实验结果并绘制对比大图")
    parser.add_argument("--runs-root", type=str, default="runs", help="实验结果根目录")
    parser.add_argument("--desync-levels", type=int, nargs="+", default=[0, 2, 6, 10], help="参与汇总的抖动档位列表")
    parser.add_argument("--out-json", type=str, default="runs/ablation_desync_summary.json", help="输出汇总 JSON 路径")
    parser.add_argument("--out-md", type=str, default="runs/ablation_desync_summary.md", help="输出汇总 Markdown 路径")
    parser.add_argument("--out-png", type=str, default="runs/ablation_desync_summary.png", help="输出 300 DPI 汇总图路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    font_used = configure_chinese_matplotlib()
    runs_root = Path(args.runs_root)
    records = collect_ablation_records(runs_root, args.desync_levels)

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_png = Path(args.out_png)

    plot_ablation_summary(records, out_png=out_png)
    export_summary_files(records, out_json=out_json, out_md=out_md, out_png=out_png)

    print(
        f"[汇总完成] 字体={font_used}\n"
        f"           JSON : {out_json}\n"
        f"           MD   : {out_md}\n"
        f"           图表 : {out_png}"
    )


if __name__ == "__main__":
    main()
