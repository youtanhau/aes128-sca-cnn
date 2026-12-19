# -*- coding: utf-8 -*-
"""
AES-128 侧信道密钥恢复核心评估与 CPA 基线对比脚本 (evaluate.py)

核心功能:
  1. 攻击集单条轨迹分类准确率（辅助诊断指标）；
  2. 基于模型 `log_softmax` 输出枚举全部 256 个候选密钥字节累加对数似然得分，在多次随机轨迹洗牌实验
     (`--num-experiments`) 下统计随攻击轨迹数增长的 Key Rank、Guessing Entropy (GE) 与 Success Rate (SR)；
  3. 同一攻击集与完全相同洗牌序列下的传统相关性功耗分析 (CPA, HW + 皮尔逊相关系数) 基线公平对比；
  4. 计算 Profiling 集逐时间点信噪比 (SNR) 曲线，核验泄露峰值是否与预设 PoI 对齐；
  5. 导出 `metrics.json`、`summary.md` 以及 300 DPI 中文学术配色图表至 `runs/<exp>/figures/`：
       - `snr_and_trace.png`
       - `training_curve.png`（读取 `history.csv` 绘制）
       - `ge_comparison.png`
       - `sr_comparison.png`
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from aes_utils import compute_leakage_target
from dataset import apply_timewise_standardizer, load_raw_sca_data
from model import build_model


# 学术论文友好色板 (Okabe-Ito 衍生高对比度配色)
PALETTE = {
    "SCACNN1D": "#005A9C",   # 深海蓝
    "SCAMLP": "#D55E00",     # 朱砂橙
    "CPA": "#009E73",        # 松石绿
    "accent": "#CC79A7",     # 紫红点缀
    "poi": "#B22222",        # 绯红标记线
    "muted": "#666666",      # 辅助灰线
}


def configure_chinese_matplotlib() -> str:
    """
    自动扫描当前操作系统已安装中文字体并配置 Matplotlib，避免中文标题/图例出现方块乱码。
    """
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "WenQuanYi Micro Hei",
        "SimSun",
        "KaiTi",
        "Arial Unicode MS",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = "DejaVu Sans"
    for name in candidates:
        if name in installed:
            chosen = name
            break

    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["grid.alpha"] = 0.28
    plt.rcParams["grid.linestyle"] = "--"
    return chosen


def compute_snr_curve(traces: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    计算 Profiling 集逐时间点信噪比:
        SNR(t) = Var_Y( E[X_t | Y] ) / E_Y[ Var(X_t | Y) ]
    """
    classes = np.unique(labels)
    n_total, trace_len = traces.shape
    cond_means = []
    cond_vars = []
    weights = []

    for c in classes:
        mask = labels == c
        cnt = int(np.sum(mask))
        if cnt < 2:
            continue
        sub = traces[mask].astype(np.float64)
        cond_means.append(np.mean(sub, axis=0))
        cond_vars.append(np.var(sub, axis=0, ddof=0))
        weights.append(cnt / float(n_total))

    if len(cond_means) < 2:
        return np.zeros(trace_len, dtype=np.float64)

    means_arr = np.stack(cond_means, axis=0)   # (K, L)
    vars_arr = np.stack(cond_vars, axis=0)     # (K, L)
    w_arr = np.asarray(weights, dtype=np.float64)[:, None]
    w_arr = w_arr / np.sum(w_arr)

    global_mean = np.sum(w_arr * means_arr, axis=0, keepdims=True)
    signal_var = np.sum(w_arr * (means_arr - global_mean) ** 2, axis=0)
    noise_var = np.sum(w_arr * vars_arr, axis=0)
    return signal_var / np.maximum(noise_var, 1e-12)


def _ranks_from_scores(scores_m_by_256: np.ndarray, true_key: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据每个轨迹步 m (1..M) 上的 256 候选密钥得分矩阵 (M, 256) 计算真值密钥排名 (0..255) 与首位命中布尔值。
    对并列得分采用无偏期望排名 `greater + 0.5 * ties`，确保无信息时严格等于 127.5。
    """
    true_scores = scores_m_by_256[:, true_key : true_key + 1]
    strictly_greater = np.sum(scores_m_by_256 > true_scores, axis=1).astype(np.float64)
    ties_excluding_self = (np.sum(scores_m_by_256 == true_scores, axis=1) - 1).astype(np.float64)
    ranks = strictly_greater + 0.5 * ties_excluding_self
    top1_hit = ((strictly_greater == 0) & (ties_excluding_self == 0)).astype(np.float64)
    return ranks, top1_hit


def summarize_trace_threshold(ge_curve: np.ndarray, threshold: float = 1.0) -> Tuple[Optional[int], Optional[int]]:
    """
    统计达到 GE < threshold 所需的攻击轨迹条数:
      - first_reach  : 首次满足 GE < threshold 的轨迹数 (1-based)；若未达到则返回 None；
      - stable_reach : 从该条轨迹起后续全部保持 GE < threshold 的最小轨迹数；若末尾未保持则返回 None。
    """
    below = ge_curve < threshold
    if not np.any(below):
        return None, None

    first_idx = int(np.argmax(below)) + 1
    if not below[-1]:
        return first_idx, None

    # 从末尾向前寻找最后一个不满足 GE < threshold 的位置
    not_below_indices = np.where(~below)[0]
    if len(not_below_indices) == 0:
        stable_idx = 1
    else:
        stable_idx = int(not_below_indices[-1]) + 2
    return first_idx, stable_idx


def evaluate_neural_checkpoint(
    ckpt_path: Path,
    X_attack_raw: np.ndarray,
    P_attack_byte: np.ndarray,
    true_key_byte: int,
    permutations: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """
    评估单个神经网络检查点在攻击集上的单条分类准确率、GE 曲线与 SR 曲线。
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model_type = str(ckpt["model_type"])
    model_class = str(ckpt.get("model_class", model_type.upper()))
    leakage = str(ckpt["leakage"])
    num_classes = int(ckpt["num_classes"])
    trace_len = int(ckpt["trace_len"])
    dropout = float(ckpt.get("dropout", 0.2))

    if X_attack_raw.shape[1] != trace_len:
        raise ValueError(
            f"攻击集轨迹长度 ({X_attack_raw.shape[1]}) 与模型检查点要求长度 ({trace_len}) 不匹配！"
        )

    mean = ckpt["mean"].cpu().numpy()
    std = ckpt["std"].cpu().numpy()
    X_atk_norm = apply_timewise_standardizer(X_attack_raw, mean, std)

    model = build_model(
        model_type=model_type,
        trace_len=trace_len,
        num_classes=num_classes,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 1. 前向推理获取 log_softmax 概率矩阵 (M, C)，彻底避免 log(0) 下溢
    log_probs_list = []
    batch_size = 256
    with torch.no_grad():
        for start in range(0, X_atk_norm.shape[0], batch_size):
            batch_x = torch.as_tensor(X_atk_norm[start : start + batch_size], dtype=torch.float32, device=device)
            logits = model(batch_x)
            log_p = torch.log_softmax(logits, dim=-1)
            log_probs_list.append(log_p.cpu().numpy().astype(np.float64))

    log_probs = np.concatenate(log_probs_list, axis=0)  # (M, C)

    # 2. 攻击集单条轨迹分类准确率（仅作辅助诊断）
    y_true_atk = compute_leakage_target(P_attack_byte, true_key_byte, leakage=leakage)
    preds = np.argmax(log_probs, axis=1)
    single_trace_acc = float(np.mean(preds == y_true_atk))

    # 3. 构造全候选密钥假设矩阵 H[i, k] in 0..C-1, shape (M, 256)
    candidate_keys = np.arange(256, dtype=np.uint8)[None, :]
    hyp_labels = compute_leakage_target(P_attack_byte[:, None], candidate_keys, leakage=leakage)
    row_idx = np.arange(X_attack_raw.shape[0])[:, None]
    per_trace_key_scores = log_probs[row_idx, hyp_labels]  # (M, 256)

    # 全量攻击集累加后的最终恢复密钥
    full_cum_scores = np.sum(per_trace_key_scores, axis=0)
    recovered_key = int(np.argmax(full_cum_scores))

    # 4. 在多次随机轨迹洗牌下统计逐轨迹步 GE 与 SR
    num_exp, m_traces = permutations.shape
    all_ranks = np.zeros((num_exp, m_traces), dtype=np.float64)
    all_hits = np.zeros((num_exp, m_traces), dtype=np.float64)

    for e in range(num_exp):
        perm = permutations[e]
        cum_scores = np.cumsum(per_trace_key_scores[perm], axis=0)  # (M, 256)
        ranks, hits = _ranks_from_scores(cum_scores, true_key_byte)
        all_ranks[e] = ranks
        all_hits[e] = hits

    ge_curve = np.mean(all_ranks, axis=0)
    sr_curve = np.mean(all_hits, axis=0)
    first_lt1, stable_lt1 = summarize_trace_threshold(ge_curve, threshold=1.0)

    history_csv = ckpt_path.parent / "history.csv"
    return {
        "name": model_class,
        "model_type": model_type,
        "leakage": leakage,
        "checkpoint_path": str(ckpt_path),
        "run_dir": str(ckpt_path.parent),
        "history_csv_path": str(history_csv) if history_csv.is_file() else None,
        "history_csv_exists": history_csv.is_file(),
        "param_count": int(ckpt.get("param_count", 0)),
        "best_epoch": int(ckpt.get("best_epoch", 0)),
        "single_trace_acc": round(single_trace_acc, 6),
        "first_traces_ge_lt_1": first_lt1,
        "stable_traces_ge_lt_1": stable_lt1,
        "final_ge": round(float(ge_curve[-1]), 6),
        "final_sr": round(float(sr_curve[-1]), 6),
        "recovered_key_byte": recovered_key,
        "recovered_key_hex": f"0x{recovered_key:02X}",
        "key_recovered_exact": bool(recovered_key == true_key_byte),
        "ge_curve": ge_curve,
        "sr_curve": sr_curve,
    }


def evaluate_cpa_baseline(
    X_attack_raw: np.ndarray,
    P_attack_byte: np.ndarray,
    true_key_byte: int,
    permutations: np.ndarray,
    chunk_size: int = 50,
) -> Dict[str, Any]:
    """
    传统相关性功耗分析 (CPA) 基线：
    采用汉明重量 (HW) 泄露假设与皮尔逊相关系数绝对值最大值 max_t |r(H_k, X_t)| 作为密钥区分器，
    在与神经网络完全一致的随机轨迹排列上分块增量向量化计算逐轨迹步 GE 与 SR 曲线。
    """
    m_traces, trace_len = X_attack_raw.shape
    candidate_keys = np.arange(256, dtype=np.uint8)[None, :]
    hyp_hw = compute_leakage_target(P_attack_byte[:, None], candidate_keys, leakage="hw").astype(np.float64)

    # 预先减去全局常数中心化（皮尔逊相关系数对平移不变，可彻底消除增量平方和灾难性抵消）
    X_centered = X_attack_raw.astype(np.float64) - np.mean(X_attack_raw.astype(np.float64), axis=0, keepdims=True)
    H_centered = hyp_hw - 4.0

    # 全量攻击集上的 CPA 最终结果与相关性峰值采样位置
    h_std = np.std(H_centered, axis=0)
    x_std = np.std(X_centered, axis=0)
    denom_full = np.maximum(np.outer(h_std, x_std) * float(m_traces), 1e-15)
    corr_full = np.abs(H_centered.T @ X_centered) / denom_full  # (256, L)
    full_key_scores = np.max(corr_full, axis=1)
    recovered_key = int(np.argmax(full_key_scores))
    cpa_peak_sample = int(np.argmax(corr_full[true_key_byte]))
    cpa_peak_corr = float(corr_full[true_key_byte, cpa_peak_sample])

    num_exp = permutations.shape[0]
    all_ranks = np.zeros((num_exp, m_traces), dtype=np.float64)
    all_hits = np.zeros((num_exp, m_traces), dtype=np.float64)
    counts_all = np.arange(1, m_traces + 1, dtype=np.float64)

    for e in range(num_exp):
        perm = permutations[e]
        Xp = X_centered[perm]
        Hp = H_centered[perm]

        sum_X = np.cumsum(Xp, axis=0)
        sum_XX = np.cumsum(Xp * Xp, axis=0)
        sum_H = np.cumsum(Hp, axis=0)
        sum_HH = np.cumsum(Hp * Hp, axis=0)

        scores_seq = np.zeros((m_traces, 256), dtype=np.float64)
        running_HX = np.zeros((256, trace_len), dtype=np.float64)

        for start in range(0, m_traces, chunk_size):
            end = min(m_traces, start + chunk_size)
            Xc = Xp[start:end]
            Hc = Hp[start:end]

            # 分块三维增量外积累加: (B, 256, L)，内存占用极小且全向量化
            delta_HX = np.cumsum(Hc[:, :, None] * Xc[:, None, :], axis=0)
            cur_HX = running_HX[None, :, :] + delta_HX
            running_HX = cur_HX[-1]

            n_vec = counts_all[start:end]
            sX = sum_X[start:end]
            sXX = sum_XX[start:end]
            sH = sum_H[start:end]
            sHH = sum_HH[start:end]

            num = n_vec[:, None, None] * cur_HX - sH[:, :, None] * sX[:, None, :]
            var_H = n_vec[:, None] * sHH - sH * sH
            var_X = n_vec[:, None] * sXX - sX * sX

            valid_mask = (var_H[:, :, None] > 1e-12) & (var_X[:, None, :] > 1e-12)
            denom = np.sqrt(np.maximum(var_H[:, :, None] * var_X[:, None, :], 1e-24))
            corr_chunk = np.where(valid_mask, np.abs(num) / denom, 0.0)
            scores_seq[start:end] = np.max(corr_chunk, axis=2)

        # 单条轨迹 (m=1) 方差为 0，无法定义相关系数，保持全 0 得分 -> 无偏排名 127.5
        scores_seq[0, :] = 0.0
        ranks, hits = _ranks_from_scores(scores_seq, true_key_byte)
        all_ranks[e] = ranks
        all_hits[e] = hits

    ge_curve = np.mean(all_ranks, axis=0)
    sr_curve = np.mean(all_hits, axis=0)
    first_lt1, stable_lt1 = summarize_trace_threshold(ge_curve, threshold=1.0)

    return {
        "name": "CPA",
        "model_type": "cpa",
        "leakage": "hw",
        "cpa_peak_sample": cpa_peak_sample,
        "cpa_peak_corr": round(cpa_peak_corr, 6),
        "first_traces_ge_lt_1": first_lt1,
        "stable_traces_ge_lt_1": stable_lt1,
        "final_ge": round(float(ge_curve[-1]), 6),
        "final_sr": round(float(sr_curve[-1]), 6),
        "recovered_key_byte": recovered_key,
        "recovered_key_hex": f"0x{recovered_key:02X}",
        "key_recovered_exact": bool(recovered_key == true_key_byte),
        "ge_curve": ge_curve,
        "sr_curve": sr_curve,
    }


def plot_snr_and_trace(
    X_profiling: np.ndarray,
    snr_curve: np.ndarray,
    poi_main: Optional[int],
    desync_max: Optional[int],
    out_path: Path,
) -> None:
    """绘制示例功耗轨迹与 Profiling 集 SNR 峰值验证图 (300 DPI)。"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.0), sharex=True, constrained_layout=True)
    t = np.arange(X_profiling.shape[1])

    # 上图: 示例单条轨迹 + 均值包络
    sample_colors = ["#7FA8C9", "#9BB89F", "#C9A581"]
    for idx in range(min(3, X_profiling.shape[0])):
        ax1.plot(t, X_profiling[idx], color=sample_colors[idx], alpha=0.65, linewidth=0.9, label=f"示例轨迹 #{idx+1}")
    ax1.plot(t, np.mean(X_profiling[:300], axis=0), color="#1F2D3D", linewidth=1.6, label="局部均值包络")
    if poi_main is not None:
        ax1.axvline(poi_main, color=PALETTE["poi"], linestyle="--", linewidth=1.2, label=f"预设真实 PoI (t={poi_main})")
        if desync_max and desync_max > 0:
            ax1.axvspan(
                max(0, poi_main - desync_max),
                min(X_profiling.shape[1] - 1, poi_main + desync_max),
                color=PALETTE["poi"],
                alpha=0.10,
                label=f"时钟抖动窗口 (±{desync_max})",
            )
    ax1.set_ylabel("归一化前功耗幅值 (a.u.)")
    ax1.set_title("AES-128 首轮 SubBytes 功耗轨迹波形与信噪比 (SNR) 泄露定位", fontsize=12, fontweight="bold")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.5, ncol=2, framealpha=0.9)

    # 下图: SNR 曲线
    peak_t = int(np.argmax(snr_curve))
    peak_val = float(snr_curve[peak_t])
    ax2.plot(t, snr_curve, color=PALETTE["SCACNN1D"], linewidth=1.7, label="实测 SNR(t) 曲线")
    ax2.fill_between(t, 0, snr_curve, color=PALETTE["SCACNN1D"], alpha=0.14)
    ax2.scatter([peak_t], [peak_val], color=PALETTE["poi"], zorder=5, s=42)
    ax2.annotate(
        f"SNR 实测峰值: t={peak_t}\n(SNR={peak_val:.3f})",
        xy=(peak_t, peak_val),
        xytext=(min(X_profiling.shape[1] * 0.68, peak_t + 7), peak_val * 0.78),
        arrowprops={"arrowstyle": "->", "color": PALETTE["poi"], "lw": 1.1},
        fontsize=9,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF8F6", "ec": PALETTE["poi"], "alpha": 0.9},
    )
    if poi_main is not None:
        ax2.axvline(poi_main, color=PALETTE["poi"], linestyle="--", linewidth=1.2, label=f"预设真实 PoI (t={poi_main})")

    ax2.set_xlabel("采样时间点索引 (Time Sample)")
    ax2.set_ylabel("信噪比 (SNR)")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=9, framealpha=0.9)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(nn_results: Sequence[Dict[str, Any]], out_path: Path) -> bool:
    """读取各模型落盘的 `history.csv` 绘制训练/验证损失与分类准确率曲线 (300 DPI)。"""
    valid_histories = []
    for res in nn_results:
        csv_file = res.get("history_csv_path")
        if not csv_file or not Path(csv_file).is_file():
            continue
        epochs, tr_loss, va_loss, tr_acc, va_acc = [], [], [], [], []
        with Path(csv_file).open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                epochs.append(int(row["epoch"]))
                tr_loss.append(float(row["train_loss"]))
                va_loss.append(float(row["val_loss"]))
                tr_acc.append(float(row["train_acc"]) * 100.0)
                va_acc.append(float(row["val_acc"]) * 100.0)
        if epochs:
            valid_histories.append(
                {
                    "name": res["name"],
                    "best_epoch": res["best_epoch"],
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

    ax1.set_title("训练与验证交叉熵损失收敛曲线", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("训练轮次 (Epoch)")
    ax1.set_ylabel("交叉熵损失 (Cross-Entropy Loss)")
    ax1.grid(True)
    ax1.legend(fontsize=8.5, framealpha=0.9)

    ax2.set_title("单条轨迹中间值分类准确率曲线", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("训练轮次 (Epoch)")
    ax2.set_ylabel("分类准确率 (%)")
    ax2.grid(True)
    ax2.legend(fontsize=8.5, framealpha=0.9)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_ge_comparison(all_results: Sequence[Dict[str, Any]], num_experiments: int, out_path: Path) -> None:
    """绘制各方案 Guessing Entropy (GE) 随攻击轨迹数收敛对比图 (300 DPI)。"""
    fig, ax = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
    m_traces = len(all_results[0]["ge_curve"])
    x = np.arange(1, m_traces + 1)

    ax.axhline(127.5, color=PALETTE["muted"], linestyle=":", linewidth=1.1, label="随机猜测期望 (GE = 127.5)")
    ax.axhline(1.0, color=PALETTE["poi"], linestyle="--", linewidth=1.2, label="密钥恢复收敛阈值 (GE = 1.0)")

    for res in all_results:
        name = res["name"]
        color = PALETTE.get(name, "#333333")
        ge = res["ge_curve"]
        n_reach = res["stable_traces_ge_lt_1"] or res["first_traces_ge_lt_1"]
        suffix = f" (GE<1 @ {n_reach} 条)" if n_reach is not None else f" (末尾 GE={ge[-1]:.1f})"
        ax.plot(x, ge, color=color, linewidth=2.0, label=f"{name}{suffix}")
        if n_reach is not None and 1 <= n_reach <= m_traces:
            ax.scatter([n_reach], [ge[n_reach - 1]], color=color, s=38, zorder=5)

    ax.set_title(f"密钥猜测熵 (Guessing Entropy) 对比曲线 ({num_experiments} 次随机洗牌平均)", fontsize=12, fontweight="bold")
    ax.set_xlabel("攻击轨迹数量 (Number of Attack Traces)")
    ax.set_ylabel("平均密钥排名 Guessing Entropy (越接近 0 越好)")
    ax.set_xlim(1, m_traces)
    ax.set_ylim(-4.0, max(138.0, float(max(np.max(r["ge_curve"]) for r in all_results)) + 6.0))
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.92)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sr_comparison(all_results: Sequence[Dict[str, Any]], num_experiments: int, out_path: Path) -> None:
    """绘制各方案首位密钥命中成功率 Success Rate (SR) 对比图 (300 DPI)。"""
    fig, ax = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
    m_traces = len(all_results[0]["sr_curve"])
    x = np.arange(1, m_traces + 1)

    ax.axhline(90.0, color=PALETTE["muted"], linestyle="--", linewidth=1.1, label="90% 成功率参考线")

    for res in all_results:
        name = res["name"]
        color = PALETTE.get(name, "#333333")
        sr_pct = res["sr_curve"] * 100.0
        ax.plot(x, sr_pct, color=color, linewidth=2.0, label=f"{name} (最终 SR={sr_pct[-1]:.1f}%)")

    ax.set_title(f"一阶密钥恢复成功率 (Success Rate) 对比曲线 ({num_experiments} 次随机洗牌)", fontsize=12, fontweight="bold")
    ax.set_xlabel("攻击轨迹数量 (Number of Attack Traces)")
    ax.set_ylabel("首位密钥命中成功率 SR (%)")
    ax.set_xlim(1, m_traces)
    ax.set_ylim(-2.0, 104.0)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def resolve_checkpoint_paths(raw_inputs: Optional[Sequence[str]]) -> List[Path]:
    """支持传入 .pt 文件路径或包含 best_model.pt 的实验目录；未指定时自动扫描 runs/*/best_model.pt。"""
    resolved: List[Path] = []
    if raw_inputs:
        for item in raw_inputs:
            p = Path(item)
            if p.is_dir():
                cand = p / "best_model.pt"
                if not cand.is_file():
                    raise FileNotFoundError(f"目录 {p} 下未找到 `best_model.pt`")
                resolved.append(cand)
            elif p.is_file():
                resolved.append(p)
            else:
                raise FileNotFoundError(f"未找到检查点路径: {p}")
    else:
        runs_root = Path("runs")
        if runs_root.is_dir():
            resolved = sorted(runs_root.glob("*/best_model.pt"))
        if not resolved:
            raise FileNotFoundError("未找到任何模型检查点，请先运行 `train.py` 或通过 `--checkpoints` 指定路径。")
    return resolved


def write_summary_markdown(
    summary_path: Path,
    metrics_payload: Dict[str, Any],
    figure_paths: Dict[str, str],
) -> None:
    """生成清晰直观的中文评估报告 `summary.md`。"""
    ds = metrics_payload["dataset"]
    snr_info = metrics_payload["snr"]
    methods = metrics_payload["methods"]

    lines = [
        "# AES-128 侧信道密钥恢复评估报告",
        "",
        "## 1. 数据集与泄露定位核验",
        f"- **数据源**: `{ds['source_path']}` (攻击目标字节 `byte_index={ds['byte_index']}`，真值密钥 `{ds['true_key_hex']}`)",
        f"- **评估规模**: Attack 轨迹 `{ds['evaluated_attack_traces']}` 条 | 随机洗牌实验次数 `{metrics_payload['num_experiments']}` 次",
        f"- **时钟抖动配置**: `desync_max={ds.get('desync_max', 0)}` | 高斯噪声 `noise_std={ds.get('noise_std', 'N/A')}`",
        f"- **SNR 峰值核验**: 实测峰值位于 `t={snr_info['peak_sample']}` (`SNR={snr_info['peak_value']:.4f}`)，"
        f"预设真实主 PoI 为 `t={snr_info['preset_poi_main']}`（偏差 `{snr_info['poi_offset']}` 个采样点）",
        "",
        "## 2. 神经网络与 CPA 基线核心指标对比",
        "",
        "| 方法 | 泄露模型 | 单条轨迹准确率 | 首次 GE < 1 轨迹数 | 稳定 GE < 1 轨迹数 | 最终 GE | 最终 SR | 全量恢复密钥 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for m in methods:
        acc_str = f"{m['single_trace_acc']*100:.2f}%" if m.get("single_trace_acc") is not None else "—"
        first_str = str(m["first_traces_ge_lt_1"]) if m["first_traces_ge_lt_1"] is not None else f">{ds['evaluated_attack_traces']}"
        stable_str = str(m["stable_traces_ge_lt_1"]) if m["stable_traces_ge_lt_1"] is not None else f">{ds['evaluated_attack_traces']}"
        hit_mark = "OK" if m["key_recovered_exact"] else "MISS"
        lines.append(
            f"| **{m['name']}** | `{m['leakage']}` | {acc_str} | {first_str} | {stable_str} | "
            f"{m['final_ge']:.4f} | {m['final_sr']*100:.1f}% | `{m['recovered_key_hex']}` ({hit_mark}) |"
        )

    lines.extend(["", "## 3. 导出图表清单 (300 DPI)"])
    for key, rel_p in figure_paths.items():
        lines.append(f"- `{key}`: `{rel_p}`")

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AES-128 侧信道模型评估与传统 CPA 对比脚本")
    parser.add_argument("--data", type=str, default="data/sim_traces.npz", help="数据集路径 (.npz 或 .h5)")
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="+",
        default=None,
        help="一个或多个模型检查点 (.pt 文件或包含 best_model.pt 的实验目录)",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="单个模型检查点快捷参数")
    parser.add_argument("--save-dir", "--output-dir", dest="save_dir", type=str, default=None, help="评估结果与图表输出目录")
    parser.add_argument("--num-experiments", type=int, default=50, help="计算 GE/SR 的随机轨迹洗牌次数")
    parser.add_argument("--max-attack-traces", type=int, default=None, help="参与攻击评估的最大轨迹数 (默认全部)")
    parser.add_argument("--no-cpa", action="store_true", help="跳过传统 CPA 基线计算")
    parser.add_argument("--seed", type=int, default=42, help="评估随机洗牌种子")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chosen_font = configure_chinese_matplotlib()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_inputs: List[str] = []
    if args.checkpoints:
        ckpt_inputs.extend(args.checkpoints)
    if args.checkpoint:
        ckpt_inputs.append(args.checkpoint)
    ckpt_paths = resolve_checkpoint_paths(ckpt_inputs if ckpt_inputs else None)

    if args.save_dir:
        out_dir = Path(args.save_dir)
    elif len(ckpt_paths) == 1:
        out_dir = ckpt_paths[0].parent
    else:
        out_dir = Path("runs/eval_comparison")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 读取首个检查点的 byte_index / leakage 加载原始数据
    first_ckpt = torch.load(ckpt_paths[0], map_location="cpu", weights_only=True)
    primary_leakage = str(first_ckpt["leakage"])
    target_byte = int(first_ckpt["byte_index"])

    raw = load_raw_sca_data(data_path=args.data, leakage=primary_leakage, byte_index=target_byte)
    X_prof = raw["X_profiling"]
    Y_prof = raw["Y_profiling"]
    X_atk = raw["X_attack"]
    P_atk_byte = raw["P_attack"][:, target_byte]
    true_key_byte = int(raw["true_key_byte"])

    m_eval = int(X_atk.shape[0]) if args.max_attack_traces is None else min(int(args.max_attack_traces), int(X_atk.shape[0]))
    X_atk = X_atk[:m_eval]
    P_atk_byte = P_atk_byte[:m_eval]

    # 生成所有方法共享的随机洗牌序列，确保 GE / SR 对比绝对公平
    rng = np.random.default_rng(args.seed)
    permutations = np.stack([rng.permutation(m_eval) for _ in range(args.num_experiments)], axis=0)

    print(
        f"[评估启动] 数据={raw['source_path']} | Attack 轨迹={m_eval} 条 | 洗牌实验={args.num_experiments} 次\n"
        f"           目标字节 byte_index={target_byte} | 真值密钥=0x{true_key_byte:02X} | 绘图字体={chosen_font}"
    )

    # 1. Profiling 集 SNR 曲线分析
    snr_curve = compute_snr_curve(X_prof, Y_prof)
    snr_peak_sample = int(np.argmax(snr_curve))
    snr_peak_val = float(snr_curve[snr_peak_sample])
    poi_main = raw.get("poi_main")
    poi_offset = abs(snr_peak_sample - int(poi_main)) if poi_main is not None else None
    print(f"  [SNR] 峰值采样点 t={snr_peak_sample} (SNR={snr_peak_val:.4f}) | 预设 PoI={poi_main}")

    # 2. 评估所有传入的神经网络检查点
    nn_results: List[Dict[str, Any]] = []
    for cp in ckpt_paths:
        res = evaluate_neural_checkpoint(
            ckpt_path=cp,
            X_attack_raw=X_atk,
            P_attack_byte=P_atk_byte,
            true_key_byte=true_key_byte,
            permutations=permutations,
            device=device,
        )
        nn_results.append(res)
        print(
            f"  [{res['name']:8s}] 单条准确率={res['single_trace_acc']*100:5.2f}% | "
            f"首次 GE<1={str(res['first_traces_ge_lt_1']):>4s} 条 | "
            f"稳定 GE<1={str(res['stable_traces_ge_lt_1']):>4s} 条 | "
            f"最终 GE={res['final_ge']:.4f} | 最终 SR={res['final_sr']*100:5.1f}% | "
            f"恢复密钥={res['recovered_key_hex']}"
        )

    all_results: List[Dict[str, Any]] = list(nn_results)

    # 3. 传统 CPA 基线评估
    if not args.no_cpa:
        cpa_res = evaluate_cpa_baseline(
            X_attack_raw=X_atk,
            P_attack_byte=P_atk_byte,
            true_key_byte=true_key_byte,
            permutations=permutations,
        )
        all_results.append(cpa_res)
        print(
            f"  [{'CPA':8s}] 峰值相关系数={cpa_res['cpa_peak_corr']:.4f} (t={cpa_res['cpa_peak_sample']}) | "
            f"首次 GE<1={str(cpa_res['first_traces_ge_lt_1']):>4s} 条 | "
            f"稳定 GE<1={str(cpa_res['stable_traces_ge_lt_1']):>4s} 条 | "
            f"最终 GE={cpa_res['final_ge']:.4f} | 最终 SR={cpa_res['final_sr']*100:5.1f}% | "
            f"恢复密钥={cpa_res['recovered_key_hex']}"
        )

    # 4. 导出 4 张 300 DPI 中文学术配色图
    meta = raw.get("metadata", {})
    desync_max = meta.get("desync_max", 0)

    fig_snr = fig_dir / "snr_and_trace.png"
    plot_snr_and_trace(X_prof, snr_curve, poi_main=poi_main, desync_max=desync_max, out_path=fig_snr)

    fig_train = fig_dir / "training_curve.png"
    has_train_fig = plot_training_curves(nn_results, out_path=fig_train)

    fig_ge = fig_dir / "ge_comparison.png"
    plot_ge_comparison(all_results, num_experiments=args.num_experiments, out_path=fig_ge)

    fig_sr = fig_dir / "sr_comparison.png"
    plot_sr_comparison(all_results, num_experiments=args.num_experiments, out_path=fig_sr)

    figure_paths = {
        "snr_and_trace": str(fig_snr),
        "ge_comparison": str(fig_ge),
        "sr_comparison": str(fig_sr),
    }
    if has_train_fig:
        figure_paths["training_curve"] = str(fig_train)

    # 5. 导出结构化 metrics.json 与 summary.md
    serializable_methods = []
    for r in all_results:
        item = {k: v for k, v in r.items() if k not in ("ge_curve", "sr_curve")}
        item["ge_curve"] = [round(float(x), 4) for x in r["ge_curve"]]
        item["sr_curve"] = [round(float(x), 4) for x in r["sr_curve"]]
        serializable_methods.append(item)

    metrics_payload: Dict[str, Any] = {
        "dataset": {
            "source_path": raw["source_path"],
            "byte_index": target_byte,
            "true_key_byte": true_key_byte,
            "true_key_hex": f"0x{true_key_byte:02X}",
            "evaluated_attack_traces": m_eval,
            "trace_len": int(raw["trace_len"]),
            "noise_std": meta.get("noise_std"),
            "desync_max": desync_max,
        },
        "num_experiments": int(args.num_experiments),
        "matplotlib_font": chosen_font,
        "snr": {
            "peak_sample": snr_peak_sample,
            "peak_value": round(snr_peak_val, 6),
            "preset_poi_main": poi_main,
            "poi_offset": poi_offset,
        },
        "methods": serializable_methods,
        "figures": figure_paths,
    }

    metrics_path = out_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f_m:
        json.dump(metrics_payload, f_m, indent=2, ensure_ascii=False)

    summary_path = out_dir / "summary.md"
    write_summary_markdown(summary_path, metrics_payload, figure_paths)

    print(
        f"[评估完成] 指标已导出: {metrics_path}\n"
        f"           报告已导出: {summary_path}\n"
        f"           图表目录  : {fig_dir}"
    )


if __name__ == "__main__":
    main()
