# -*- coding: utf-8 -*-
"""
侧信道功耗轨迹数据集加载与预处理模块 (dataset.py)

核心职责:
  1. 加载本地仿真数据 (`data/sim_traces.npz`)，按指定目标字节与泄露模型 (`hw` / `id` / `hd`) 生成标签；
  2. 实现严格无数据泄漏 (leakage-free) 的逐时间点标准化：均值 `mean` 与标准差 `std` **仅在切分后的
     Profiling 训练子集上拟合**，随后变换验证子集与 Attack 攻击集；
  3. 封装 PyTorch `Dataset` 与 `DataLoader`；
  4. 预留面向公开真实侧信道数据集（如 ANSSI ASCAD `.h5` HDF5 结构：`Profiling_traces` / `Attack_traces`）
     的检查与加载适配函数：文件缺失时输出友好提示而不崩溃；文件存在时自动打印内部字段与维度并完成适配。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from aes_utils import compute_leakage_target, get_num_classes


class SCATraceDataset(Dataset):
    """标准一维侧信道功耗轨迹 PyTorch Dataset。"""

    def __init__(self, traces: np.ndarray, labels: np.ndarray) -> None:
        if traces.ndim != 2:
            raise ValueError(f"traces 必须为二维数组 (N, trace_len)，当前形状: {traces.shape}")
        if traces.shape[0] != labels.shape[0]:
            raise ValueError(f"轨迹条数 ({traces.shape[0]}) 与标签数量 ({labels.shape[0]}) 不一致")
        self.traces = torch.as_tensor(np.ascontiguousarray(traces, dtype=np.float32), dtype=torch.float32)
        self.labels = torch.as_tensor(np.ascontiguousarray(labels, dtype=np.int64), dtype=torch.long)

    def __len__(self) -> int:
        return int(self.traces.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.traces[idx], self.labels[idx]


def fit_timewise_standardizer(train_traces: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    """
    仅在 Profiling 训练集上按时间采样点逐列拟合均值与标准差，严防验证集或攻击集统计信息泄漏。
    返回形状均为 (1, trace_len) 的 float32 数组。
    """
    mean = train_traces.mean(axis=0, keepdims=True, dtype=np.float64)
    std = train_traces.std(axis=0, keepdims=True, dtype=np.float64)
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_timewise_standardizer(
    traces: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """使用已拟合的逐时间点 (mean, std) 对任意轨迹集合执行标准化。"""
    mean_2d = np.asarray(mean, dtype=np.float32).reshape(1, -1)
    std_2d = np.asarray(std, dtype=np.float32).reshape(1, -1)
    return ((traces.astype(np.float32) - mean_2d) / std_2d).astype(np.float32)


def load_npz_raw(
    npz_path: Path | str = Path("data/sim_traces.npz"),
    leakage: str = "hw",
    byte_index: Optional[int] = None,
) -> Dict[str, Any]:
    """
    读取本地仿真生成的 `.npz` 数据集，返回统一字典结构。
    """
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"未找到仿真轨迹文件: {path}。请先运行 `python simulator.py` 生成 `data/sim_traces.npz`。"
        )

    with np.load(path, allow_pickle=False) as data:
        X_profiling = data["X_profiling"].astype(np.float32)
        P_profiling = data["P_profiling"].astype(np.uint8)
        K_profiling = data["K_profiling"].astype(np.uint8)

        X_attack = data["X_attack"].astype(np.float32)
        P_attack = data["P_attack"].astype(np.uint8)
        K_attack = data["K_attack"].astype(np.uint8)

        stored_byte_index = int(data["byte_index"]) if "byte_index" in data.files else 2
        target_byte = stored_byte_index if byte_index is None else int(byte_index)

        poi_main = int(data["poi_main"]) if "poi_main" in data.files else None
        poi_indices = data["poi_indices"].astype(np.int64).tolist() if "poi_indices" in data.files else []

        metadata: Dict[str, Any] = {}
        if "metadata_json" in data.files:
            raw_json = str(data["metadata_json"].item())
            metadata = json.loads(raw_json)

    if K_attack.ndim == 2:
        K_attack_single = K_attack[0]
    else:
        K_attack_single = K_attack

    Y_profiling = compute_leakage_target(
        P_profiling[:, target_byte],
        K_profiling[:, target_byte],
        leakage=leakage,
    )
    true_key_byte = int(K_attack_single[target_byte])
    Y_attack = compute_leakage_target(
        P_attack[:, target_byte],
        true_key_byte,
        leakage=leakage,
    )

    return {
        "source_path": str(path),
        "dataset_format": "npz",
        "X_profiling": X_profiling,
        "Y_profiling": np.asarray(Y_profiling, dtype=np.int64),
        "P_profiling": P_profiling,
        "K_profiling": K_profiling,
        "X_attack": X_attack,
        "Y_attack": np.asarray(Y_attack, dtype=np.int64),
        "P_attack": P_attack,
        "K_attack": K_attack_single,
        "byte_index": target_byte,
        "true_key_byte": true_key_byte,
        "leakage": leakage.lower(),
        "num_classes": get_num_classes(leakage),
        "trace_len": int(X_profiling.shape[1]),
        "poi_main": poi_main,
        "poi_indices": poi_indices,
        "metadata": metadata,
    }


def load_ascad_h5(
    h5_path: Path | str = Path("data/ASCAD.h5"),
    leakage: str = "hw",
    byte_index: int = 2,
    inspect_only: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    面向公开真实硬件侧信道数据集（如 ANSSI ASCAD HDF5 格式）的检查与加载适配函数。

    典型 ASCAD HDF5 内部层级结构:
      - Profiling_traces/
          - traces   : shape (N_prof, L), int8 / float32
          - labels   : shape (N_prof,), uint8 (可选预计算标签)
          - metadata : structured array, 含字段 ('plaintext', 'key', 'masks', 'desync')
      - Attack_traces/
          - traces   : shape (N_atk, L), int8 / float32
          - labels   : shape (N_atk,), uint8
          - metadata : structured array, 含字段 ('plaintext', 'key', 'masks', 'desync')

    行为约定:
      - 若本地未提供 `.h5` 文件，输出清晰的中文缺失提示与获取指引，返回 None 而不崩溃；
      - 若未安装 `h5py`，输出安装提示并返回 None；
      - 若文件存在，先自动遍历打印内部全部 Group / Dataset 字段、形状与结构化 metadata 字段名，
        当 `inspect_only=False` 时进一步提取并返回与 `load_npz_raw` 完全兼容的数据字典。
    """
    path = Path(h5_path)
    if not path.is_file():
        print(
            f"[提示] 本地未检测到真实侧信道 HDF5 数据文件: {path}\n"
            f"       如需接入真实硬件轨迹（例如 ANSSI ASCAD），请将 `ASCAD.h5` 放入 `data/` 目录，\n"
            f"       然后运行: python dataset.py --inspect-h5 {path} 或 python train.py --data {path}"
        )
        return None

    try:
        import h5py  # type: ignore
    except ImportError:
        print(
            "[提示] 当前 Python 环境尚未安装 `h5py`，无法读取 `.h5` 文件。\n"
            "       请执行 `pip install h5py` 后重试。"
        )
        return None

    print(f"[HDF5 检查] 正在扫描真实侧信道数据集结构: {path}")
    with h5py.File(path, "r") as f:
        def _print_node(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Group):
                print(f"  [Group]   /{name}")
            elif isinstance(obj, h5py.Dataset):
                if obj.dtype.names is not None:
                    print(f"  [Dataset] /{name} | shape={obj.shape} | structured_fields={obj.dtype.names}")
                else:
                    print(f"  [Dataset] /{name} | shape={obj.shape} | dtype={obj.dtype}")

        f.visititems(_print_node)

        if inspect_only:
            return None

        required_groups = ("Profiling_traces", "Attack_traces")
        for grp in required_groups:
            if grp not in f:
                raise KeyError(
                    f"HDF5 文件缺少标准分组 `{grp}`，请对照上方打印的字段结构在 `dataset.py` 中调整键名映射。"
                )

        prof_grp = f["Profiling_traces"]
        atk_grp = f["Attack_traces"]

        X_profiling = np.asarray(prof_grp["traces"][:], dtype=np.float32)
        X_attack = np.asarray(atk_grp["traces"][:], dtype=np.float32)

        prof_meta = prof_grp["metadata"][:]
        atk_meta = atk_grp["metadata"][:]

        P_profiling = np.asarray(prof_meta["plaintext"], dtype=np.uint8)
        K_profiling = np.asarray(prof_meta["key"], dtype=np.uint8)
        P_attack = np.asarray(atk_meta["plaintext"], dtype=np.uint8)
        K_attack_all = np.asarray(atk_meta["key"], dtype=np.uint8)

    K_attack_single = K_attack_all[0] if K_attack_all.ndim == 2 else K_attack_all
    true_key_byte = int(K_attack_single[byte_index])

    Y_profiling = compute_leakage_target(
        P_profiling[:, byte_index],
        K_profiling[:, byte_index],
        leakage=leakage,
    )
    Y_attack = compute_leakage_target(
        P_attack[:, byte_index],
        true_key_byte,
        leakage=leakage,
    )

    return {
        "source_path": str(path),
        "dataset_format": "hdf5",
        "X_profiling": X_profiling,
        "Y_profiling": np.asarray(Y_profiling, dtype=np.int64),
        "P_profiling": P_profiling,
        "K_profiling": K_profiling,
        "X_attack": X_attack,
        "Y_attack": np.asarray(Y_attack, dtype=np.int64),
        "P_attack": P_attack,
        "K_attack": K_attack_single,
        "byte_index": int(byte_index),
        "true_key_byte": true_key_byte,
        "leakage": leakage.lower(),
        "num_classes": get_num_classes(leakage),
        "trace_len": int(X_profiling.shape[1]),
        "poi_main": None,
        "poi_indices": [],
        "metadata": {
            "dataset_type": "hdf5_real_traces",
            "source_file": path.name,
            "byte_index": int(byte_index),
            "leakage": leakage.lower(),
            "true_key_byte": true_key_byte,
            "true_key_byte_hex": f"0x{true_key_byte:02X}",
        },
    }


def load_raw_sca_data(
    data_path: Path | str = Path("data/sim_traces.npz"),
    leakage: str = "hw",
    byte_index: Optional[int] = None,
) -> Dict[str, Any]:
    """
    统一数据加载路由：根据文件扩展名自动选择 `.npz` 仿真数据或 `.h5`/`.hdf5` 真实硬件数据加载器。
    """
    path = Path(data_path)
    suffix = path.suffix.lower()
    if suffix in (".h5", ".hdf5"):
        target_byte = 2 if byte_index is None else int(byte_index)
        loaded = load_ascad_h5(path, leakage=leakage, byte_index=target_byte, inspect_only=False)
        if loaded is None:
            raise SystemExit(1)
        return loaded
    return load_npz_raw(path, leakage=leakage, byte_index=byte_index)


def build_dataloaders(
    data_path: Path | str = Path("data/sim_traces.npz"),
    leakage: str = "hw",
    byte_index: Optional[int] = None,
    val_ratio: float = 0.2,
    batch_size: int = 64,
    seed: int = 42,
    num_workers: int = 0,
) -> Dict[str, Any]:
    """
    划分 Profiling 训练/验证子集，仅在训练子集上拟合逐时间点标准化器 (mean, std)，
    并构建 train_loader / val_loader / attack_loader。
    """
    if not (0.05 <= val_ratio <= 0.5):
        raise ValueError(f"val_ratio 建议在 [0.05, 0.5] 范围内，当前为 {val_ratio}")

    raw = load_raw_sca_data(data_path=data_path, leakage=leakage, byte_index=byte_index)
    X_prof = raw["X_profiling"]
    Y_prof = raw["Y_profiling"]
    X_atk = raw["X_attack"]
    Y_atk = raw["Y_attack"]

    n_total = X_prof.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)

    n_val = max(1, int(round(n_total * val_ratio)))
    n_train = n_total - n_val
    if n_train < 1:
        raise ValueError("Profiling 样本数过少，无法切分训练集与验证集。")

    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    X_train_raw, Y_train = X_prof[train_idx], Y_prof[train_idx]
    X_val_raw, Y_val = X_prof[val_idx], Y_prof[val_idx]

    # 严格仅使用 X_train_raw 拟合逐时间点均值与标准差
    mean, std = fit_timewise_standardizer(X_train_raw)
    X_train = apply_timewise_standardizer(X_train_raw, mean, std)
    X_val = apply_timewise_standardizer(X_val_raw, mean, std)
    X_attack = apply_timewise_standardizer(X_atk, mean, std)

    train_ds = SCATraceDataset(X_train, Y_train)
    val_ds = SCATraceDataset(X_val, Y_val)
    attack_ds = SCATraceDataset(X_attack, Y_atk)

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    attack_loader = DataLoader(
        attack_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "attack_loader": attack_loader,
        "mean": mean,
        "std": std,
        "n_train": n_train,
        "n_val": n_val,
        "n_attack": int(X_atk.shape[0]),
        "raw": raw,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="侧信道数据集加载与 HDF5 结构检查工具")
    parser.add_argument("--data", type=str, default="data/sim_traces.npz", help="本地 .npz 或 .h5 数据路径")
    parser.add_argument("--leakage", type=str, default="hw", choices=["hw", "id", "hd"], help="泄露模型")
    parser.add_argument("--inspect-h5", type=str, default=None, help="仅检查指定 HDF5 文件内部结构（缺失时友好提示）")
    args = parser.parse_args()

    if args.inspect_h5 is not None:
        load_ascad_h5(args.inspect_h5, leakage=args.leakage, inspect_only=True)
        return

    bundle = build_dataloaders(data_path=args.data, leakage=args.leakage)
    raw = bundle["raw"]
    print(
        f"[OK] 数据集加载与无泄漏标准化完成: {raw['source_path']}\n"
        f"     train={bundle['n_train']} | val={bundle['n_val']} | attack={bundle['n_attack']} | "
        f"trace_len={raw['trace_len']} | num_classes={raw['num_classes']} | "
        f"true_key=0x{raw['true_key_byte']:02X}"
    )


if __name__ == "__main__":
    _cli()
