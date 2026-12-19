# -*- coding: utf-8 -*-
"""
可控 AES-128 侧信道仿真功耗轨迹生成器 (simulator.py)

在不依赖外部大数据集的前提下，一键生成结构完整、物理含义清晰的仿真功耗轨迹 `data/sim_traces.npz`：
  - 严格区分 Profiling 建模集（随机明文 + 随机可变密钥）与 Attack 攻击集（随机明文 + 固定未知目标密钥）；
  - 支持 'hw'（汉明重量，9 类）、'id'（S-Box 恒等输出，256 类）与 'hd'（明文与 S-Box 输出汉明距离，9 类）；
  - 在预设兴趣点（PoI）嵌入真实脉冲泄露分量，并叠加非目标字节与随机掩码背景干扰、可控高斯白噪声
    以及可选的随机时钟抖动/采样点平移错位（--desync-max），用于对比 1D-CNN、MLP 与 CPA 的抗抖动能力。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np

from aes_utils import AES_SBOX, HW_TABLE, compute_leakage_target


def _apply_integer_desync(
    traces: np.ndarray,
    max_shift: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    对每条轨迹独立施加 [-max_shift, +max_shift] 范围内的整数采样点随机平移（模拟时钟抖动）。
    边界处采用首尾采样值平滑延拓，避免零填充暴露平移步长。
    """
    num_traces, trace_len = traces.shape
    if max_shift <= 0:
        return traces, np.zeros(num_traces, dtype=np.int32)

    shifts = rng.integers(-max_shift, max_shift + 1, size=num_traces, dtype=np.int32)
    shifted = np.empty_like(traces)
    for i in range(num_traces):
        s = int(shifts[i])
        if s == 0:
            shifted[i] = traces[i]
        elif s > 0:
            # 向右延迟 s 个采样点
            shifted[i, :s] = traces[i, 0]
            shifted[i, s:] = traces[i, : trace_len - s]
        else:
            # 向左提前 |s| 个采样点
            k = -s
            shifted[i, : trace_len - k] = traces[i, k:]
            shifted[i, trace_len - k :] = traces[i, -1]
    return shifted, shifts


def _synthesize_trace_split(
    plaintexts: np.ndarray,
    keys: np.ndarray,
    trace_len: int,
    byte_index: int,
    poi_index: int,
    leakage: str,
    signal_scale: float,
    noise_std: float,
    desync_max: int,
    bit_weights: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据给定的 16 字节明文与密钥序列合成单组功耗轨迹矩阵 (N, trace_len)。

    轨迹由四部分叠加而成:
      1. 周期性 MCU 时钟包络基线；
      2. 背景随机掩码与相邻非目标字节运算干扰（低幅值平滑过程）；
      3. 目标字节在 PoI 附近的瞬态电流脉冲泄露（含主 HW/HD 峰值与辅助比特权重泄露）；
      4. 时钟随机错位平移 (--desync-max) 与独立高斯测量热噪声 (--noise-std)。
    """
    num_traces = plaintexts.shape[0]
    t = np.arange(trace_len, dtype=np.float32)

    # 1. MCU 确定性时钟纹波包络 (所有轨迹共享基础波形)
    clock_envelope = (
        0.35 * np.sin(2.0 * np.pi * t / 8.0)
        + 0.15 * np.cos(2.0 * np.pi * t / 25.0)
    ).astype(np.float32)
    traces = np.broadcast_to(clock_envelope, (num_traces, trace_len)).copy()

    # 2. 背景随机掩码干扰与非目标字节操作波动
    # 随机掩码 m in 0..255 在背景窗口产生的零均值功率起伏（模拟同芯片并行总线翻转干扰）
    random_mask_a = rng.integers(0, 256, size=(num_traces, 1), dtype=np.uint8)
    random_mask_b = rng.integers(0, 256, size=(num_traces, 1), dtype=np.uint8)
    mask_hw_centered = (HW_TABLE[random_mask_a].astype(np.float32) - 4.0) * 0.22
    mask2_hw_centered = (HW_TABLE[random_mask_b].astype(np.float32) - 4.0) * 0.18

    # 相邻非目标字节在其它时钟周期的真实运算干扰
    prev_byte = (byte_index - 1) % 16
    next_byte = (byte_index + 1) % 16
    sbox_prev = AES_SBOX[np.bitwise_xor(plaintexts[:, prev_byte], keys[:, prev_byte])]
    sbox_next = AES_SBOX[np.bitwise_xor(plaintexts[:, next_byte], keys[:, next_byte])]
    prev_centered = (HW_TABLE[sbox_prev].astype(np.float32) - 4.0)[:, None]
    next_centered = (HW_TABLE[sbox_next].astype(np.float32) - 4.0)[:, None]

    early_center = max(6, poi_index // 3)
    late_center = min(trace_len - 7, poi_index + max(14, (trace_len - poi_index) // 2))
    early_pulse = np.exp(-0.5 * ((t - early_center) / 2.0) ** 2)[None, :]
    late_pulse = np.exp(-0.5 * ((t - late_center) / 2.0) ** 2)[None, :]

    bg_ripple = rng.normal(0.0, 0.25, size=(num_traces, trace_len)).astype(np.float32)
    # 简单三点滑动平均模拟模拟前端带宽低通特性
    bg_smooth = np.copy(bg_ripple)
    bg_smooth[:, 1:-1] = 0.25 * bg_ripple[:, :-2] + 0.50 * bg_ripple[:, 1:-1] + 0.25 * bg_ripple[:, 2:]

    traces += (
        bg_smooth
        + mask_hw_centered * np.sin(2.0 * np.pi * t / 13.0)[None, :]
        + mask2_hw_centered * np.cos(2.0 * np.pi * t / 17.0)[None, :]
        + 0.45 * prev_centered * early_pulse
        + 0.45 * next_centered * late_pulse
    ).astype(np.float32)

    # 3. 目标字节敏感中间值在 PoI 处的真实物理泄露分量
    p_target = plaintexts[:, byte_index]
    k_target = keys[:, byte_index]
    sbox_target = AES_SBOX[np.bitwise_xor(p_target, k_target)]

    mode = leakage.lower().strip()
    if mode == "hd":
        sensitive_byte = np.bitwise_xor(p_target, sbox_target)
    else:
        sensitive_byte = sbox_target

    # 主泄露脉冲: 以 poi_index 为中心的三采样点瞬态电流尖峰 [0.50, 1.00, 0.55]
    hw_signal = (HW_TABLE[sensitive_byte].astype(np.float32) - 4.0) * float(signal_scale)
    if poi_index - 1 >= 0:
        traces[:, poi_index - 1] += 0.50 * hw_signal
    traces[:, poi_index] += 1.00 * hw_signal
    if poi_index + 1 < trace_len:
        traces[:, poi_index + 1] += 0.55 * hw_signal

    # 辅助总线逐比特加权泄露分量（反映 CMOS 各数据线电容差异，使 'id' 256 类模型具备完整可辨识性）
    bits = ((sensitive_byte[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1).astype(np.float32) - 0.5
    if mode == "id":
        # 恒等值模式下总线各比特在相邻周期具备显著区分度，主峰值仍在 poi_index
        traces[:, poi_index] += 0.35 * (bits @ bit_weights) * float(signal_scale)
        bit_start = min(trace_len - 8, poi_index + 3)
        if bit_start >= 0 and bit_start + 8 <= trace_len:
            traces[:, bit_start : bit_start + 8] += (bits * bit_weights[None, :]) * (1.15 * float(signal_scale))
    else:
        # HW / HD 模式下附加微弱比特非对称扰动，贴近真实硬件且不影响主 PoI 峰值
        traces[:, poi_index] += 0.12 * (bits @ bit_weights) * float(signal_scale)

    # 4. 施加随机时钟抖动/采样点平移错位 (--desync-max)，随后叠加观测热噪声 (--noise-std)
    traces, shifts = _apply_integer_desync(traces, max_shift=desync_max, rng=rng)
    if noise_std > 0.0:
        traces += rng.normal(0.0, noise_std, size=traces.shape).astype(np.float32)

    return traces.astype(np.float32), shifts


def generate_simulated_dataset(
    output_path: Path | str = Path("data/sim_traces.npz"),
    num_profiling: int = 4000,
    num_attack: int = 500,
    trace_len: int = 100,
    byte_index: int = 2,
    poi_index: int | None = None,
    leakage: str = "hw",
    signal_scale: float = 1.0,
    noise_std: float = 1.4,
    desync_max: int = 0,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    生成完整的 Profiling + Attack 仿真侧信道数据集并保存为压缩 `.npz` 文件。
    """
    if not (0 <= byte_index < 16):
        raise ValueError(f"byte_index 必须在 0..15 之间，当前为 {byte_index}")
    if trace_len < 24:
        raise ValueError(f"trace_len 建议不少于 24，当前为 {trace_len}")
    if leakage.lower() not in ("hw", "id", "hd"):
        raise ValueError(f"不支持的泄露模型: {leakage}")

    if poi_index is None:
        poi_index = int(round(trace_len * 0.45))
    if not (2 <= poi_index < trace_len - 2):
        raise ValueError(f"poi_index ({poi_index}) 必须位于 [2, {trace_len - 3}] 范围内")

    rng = np.random.default_rng(seed)

    # CMOS 8 条总线固定寄生电容权重差异 (固定由种子决定，建模集与攻击集来自同一芯片)
    bit_weights = np.linspace(0.75, 1.35, 8, dtype=np.float32)

    # Profiling 集: 随机明文 + 随机可变密钥 (避免神经网络死记固定密钥下的明文分布)
    P_profiling = rng.integers(0, 256, size=(num_profiling, 16), dtype=np.uint8)
    K_profiling = rng.integers(0, 256, size=(num_profiling, 16), dtype=np.uint8)

    # Attack 集: 随机明文 + 固定未知目标 16 字节密钥
    P_attack = rng.integers(0, 256, size=(num_attack, 16), dtype=np.uint8)
    K_attack_single = rng.integers(0, 256, size=(16,), dtype=np.uint8)
    # 确保目标攻击字节不是全 0 退化值，便于直观展示十六进制密钥恢复效果
    if int(K_attack_single[byte_index]) == 0:
        K_attack_single[byte_index] = np.uint8(0x5A)
    K_attack_full = np.broadcast_to(K_attack_single, (num_attack, 16)).copy()

    X_profiling, shifts_profiling = _synthesize_trace_split(
        plaintexts=P_profiling,
        keys=K_profiling,
        trace_len=trace_len,
        byte_index=byte_index,
        poi_index=poi_index,
        leakage=leakage,
        signal_scale=signal_scale,
        noise_std=noise_std,
        desync_max=desync_max,
        bit_weights=bit_weights,
        rng=rng,
    )

    X_attack, shifts_attack = _synthesize_trace_split(
        plaintexts=P_attack,
        keys=K_attack_full,
        trace_len=trace_len,
        byte_index=byte_index,
        poi_index=poi_index,
        leakage=leakage,
        signal_scale=signal_scale,
        noise_std=noise_std,
        desync_max=desync_max,
        bit_weights=bit_weights,
        rng=rng,
    )

    # 预计算三种泄露模型标签以便快速检查与多模型复用
    Y_profiling_hw = compute_leakage_target(P_profiling[:, byte_index], K_profiling[:, byte_index], "hw")
    Y_profiling_id = compute_leakage_target(P_profiling[:, byte_index], K_profiling[:, byte_index], "id")
    Y_profiling_hd = compute_leakage_target(P_profiling[:, byte_index], K_profiling[:, byte_index], "hd")

    Y_attack_hw = compute_leakage_target(P_attack[:, byte_index], K_attack_single[byte_index], "hw")
    Y_attack_id = compute_leakage_target(P_attack[:, byte_index], K_attack_single[byte_index], "id")
    Y_attack_hd = compute_leakage_target(P_attack[:, byte_index], K_attack_single[byte_index], "hd")

    poi_indices = np.array([poi_index - 1, poi_index, poi_index + 1], dtype=np.int64)
    if leakage.lower() == "id":
        bit_start = min(trace_len - 8, poi_index + 3)
        poi_indices = np.unique(
            np.concatenate([poi_indices, np.arange(bit_start, bit_start + 8, dtype=np.int64)])
        )

    true_key_byte = int(K_attack_single[byte_index])
    metadata: Dict[str, Any] = {
        "dataset_type": "simulated_aes128_first_round_sbox",
        "num_profiling": int(num_profiling),
        "num_attack": int(num_attack),
        "trace_len": int(trace_len),
        "byte_index": int(byte_index),
        "poi_main": int(poi_index),
        "poi_indices": poi_indices.tolist(),
        "leakage": leakage.lower(),
        "signal_scale": float(signal_scale),
        "noise_std": float(noise_std),
        "desync_max": int(desync_max),
        "seed": int(seed),
        "true_key_byte": true_key_byte,
        "true_key_byte_hex": f"0x{true_key_byte:02X}",
        "target_full_key_hex": "".join(f"{int(b):02X}" for b in K_attack_single),
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        X_profiling=X_profiling,
        P_profiling=P_profiling,
        K_profiling=K_profiling,
        Y_profiling_hw=Y_profiling_hw,
        Y_profiling_id=Y_profiling_id,
        Y_profiling_hd=Y_profiling_hd,
        shifts_profiling=shifts_profiling,
        X_attack=X_attack,
        P_attack=P_attack,
        K_attack=K_attack_single,
        Y_attack_hw=Y_attack_hw,
        Y_attack_id=Y_attack_id,
        Y_attack_hd=Y_attack_hd,
        shifts_attack=shifts_attack,
        byte_index=np.int64(byte_index),
        poi_main=np.int64(poi_index),
        poi_indices=poi_indices,
        metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)),
    )

    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AES-128 侧信道可控仿真功耗轨迹生成器")
    parser.add_argument("--output", type=str, default="data/sim_traces.npz", help="输出 npz 文件相对路径")
    parser.add_argument("--num-profiling", type=int, default=4000, help="Profiling 建模集轨迹条数")
    parser.add_argument("--num-attack", type=int, default=500, help="Attack 攻击集轨迹条数")
    parser.add_argument("--trace-len", type=int, default=100, help="单条功耗轨迹采样点长度")
    parser.add_argument("--byte-index", type=int, default=2, help="攻击目标字节索引 (0~15，默认 2 对齐 ASCAD)")
    parser.add_argument("--poi-index", type=int, default=None, help="主兴趣点 PoI 采样索引 (默认约 0.45*trace_len)")
    parser.add_argument(
        "--leakage",
        type=str,
        default="hw",
        choices=["hw", "id", "hd"],
        help="物理泄露模型: hw (汉明重量 9类), id (恒等值 256类), hd (汉明距离 9类)",
    )
    parser.add_argument("--signal-scale", type=float, default=1.0, help="PoI 真实泄露信号幅值系数")
    parser.add_argument("--noise-std", type=float, default=1.4, help="加性高斯白噪声标准差")
    parser.add_argument("--desync-max", type=int, default=0, help="随机时钟抖动最大整数平移采样点数 (>=0)")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = generate_simulated_dataset(
        output_path=args.output,
        num_profiling=args.num_profiling,
        num_attack=args.num_attack,
        trace_len=args.trace_len,
        byte_index=args.byte_index,
        poi_index=args.poi_index,
        leakage=args.leakage,
        signal_scale=args.signal_scale,
        noise_std=args.noise_std,
        desync_max=args.desync_max,
        seed=args.seed,
    )
    print(f"[OK] 仿真功耗轨迹已生成并保存至: {args.output}")
    print(
        f"     Profiling={meta['num_profiling']} 条 | Attack={meta['num_attack']} 条 | "
        f"trace_len={meta['trace_len']} | byte_index={meta['byte_index']} | "
        f"leakage={meta['leakage']} | PoI={meta['poi_main']} | "
        f"noise_std={meta['noise_std']} | desync_max={meta['desync_max']}"
    )
    print(f"     攻击集固定目标字节真值密钥: K[{meta['byte_index']}] = {meta['true_key_byte_hex']}")


if __name__ == "__main__":
    main()
