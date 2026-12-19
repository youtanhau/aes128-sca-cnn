# -*- coding: utf-8 -*-
"""
侧信道攻击神经网络训练脚本 (train.py)

功能特性:
  - 支持 CLI 配置数据集路径 (.npz / .h5)、模型架构 ({cnn, mlp})、泄露模型 ({hw, id, hd})、训练超参数与随机种子；
  - 采用 CrossEntropyLoss + AdamW + CosineAnnealingLR 余弦退火学习率调度，自动检测 CUDA / CPU 回退；
  - 按验证集最优对数似然损失 (val_loss) 保存最优检查点 `best_model.pt`（连同标准化统计量 mean/std、
    泄露模型及完整实验配置元数据，纯 Tensor + 原生类型兼容 PyTorch 安全加载）；
  - 逐轮落盘结构化训练日志 `history.csv` 与 `history.json`，便于后续复现实验与直接重绘收敛曲线。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn

from dataset import build_dataloaders
from model import build_model, count_params


def set_global_seed(seed: int) -> None:
    """固定 Python、NumPy 与 PyTorch 随机种子，保障跨机器可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float]:
    """执行单轮训练（传入 optimizer）或验证（optimizer=None），返回平均损失与分类准确率。"""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for traces, labels in loader:
            traces = traces.to(device)
            labels = labels.to(device)

            if is_train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            logits = model(traces)
            loss = criterion(logits, labels)

            if is_train:
                assert optimizer is not None
                loss.backward()
                optimizer.step()

            batch_sz = int(labels.size(0))
            total_loss += float(loss.item()) * batch_sz
            preds = torch.argmax(logits, dim=-1)
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_sz

    avg_loss = total_loss / max(1, total_samples)
    avg_acc = total_correct / max(1, total_samples)
    return avg_loss, avg_acc


def save_history_files(
    save_dir: Path,
    history_rows: List[Dict[str, Any]],
    summary_meta: Dict[str, Any],
) -> Tuple[Path, Path]:
    """将逐轮训练历史同时导出为 `history.csv` 与 `history.json`。"""
    save_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_dir / "history.csv"
    json_path = save_dir / "history.json"

    fieldnames = [
        "epoch",
        "lr",
        "train_loss",
        "val_loss",
        "train_acc",
        "val_acc",
        "is_best",
        "elapsed_sec",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()
        for row in history_rows:
            writer.writerow(row)

    payload = {
        **summary_meta,
        "history": history_rows,
    }
    with json_path.open("w", encoding="utf-8") as f_json:
        json.dump(payload, f_json, indent=2, ensure_ascii=False)

    return csv_path, json_path


def train_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    """端到端模型训练主流程。"""
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = Path(args.save_dir) if args.save_dir else Path(f"runs/{args.model_type}_{args.leakage}")
    save_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_dataloaders(
        data_path=args.data,
        leakage=args.leakage,
        byte_index=args.byte_index,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    raw = bundle["raw"]
    trace_len = int(raw["trace_len"])
    num_classes = int(raw["num_classes"])
    target_byte = int(raw["byte_index"])

    model = build_model(
        model_type=args.model_type,
        trace_len=trace_len,
        num_classes=num_classes,
        dropout=args.dropout,
    ).to(device)
    param_count = count_params(model)
    model_name = model.__class__.__name__

    print(
        f"[训练启动] 模型={model_name} ({args.model_type}) | 参数量={param_count:,} | 设备={device.type.upper()}\n"
        f"           数据={raw['source_path']} | leakage={args.leakage} ({num_classes} 类) | "
        f"byte_index={target_byte} | train={bundle['n_train']} | val={bundle['n_val']}"
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_min=args.lr * 0.02,
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    ckpt_path = save_dir / "best_model.pt"

    config_dict: Dict[str, Any] = {
        "data": str(args.data),
        "model_type": str(args.model_type),
        "model_class": model_name,
        "leakage": str(args.leakage),
        "num_classes": num_classes,
        "trace_len": trace_len,
        "byte_index": target_byte,
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "dropout": float(args.dropout),
        "val_ratio": float(args.val_ratio),
        "seed": int(args.seed),
        "save_dir": str(save_dir),
        "device": device.type,
        "param_count": param_count,
    }

    history_rows: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        cur_lr = float(optimizer.param_groups[0]["lr"])

        train_loss, train_acc = run_one_epoch(
            model=model,
            loader=bundle["train_loader"],
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )
        val_loss, val_acc = run_one_epoch(
            model=model,
            loader=bundle["val_loader"],
            criterion=criterion,
            device=device,
            optimizer=None,
        )
        scheduler.step()

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch

            # 仅保存 PyTorch Tensor 与原生基础类型，完美兼容 torch.load(..., weights_only=True)
            checkpoint_payload = {
                "model_state_dict": model.state_dict(),
                "model_type": str(args.model_type),
                "model_class": model_name,
                "leakage": str(args.leakage),
                "num_classes": num_classes,
                "trace_len": trace_len,
                "byte_index": target_byte,
                "dropout": float(args.dropout),
                "param_count": param_count,
                "best_epoch": best_epoch,
                "best_val_loss": float(best_val_loss),
                "best_val_acc": float(best_val_acc),
                "mean": torch.as_tensor(bundle["mean"], dtype=torch.float32),
                "std": torch.as_tensor(bundle["std"], dtype=torch.float32),
                "config": config_dict,
            }
            torch.save(checkpoint_payload, ckpt_path)

        ep_elapsed = time.perf_counter() - ep_t0
        row = {
            "epoch": epoch,
            "lr": round(cur_lr, 8),
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_acc": round(val_acc, 6),
            "is_best": int(is_best),
            "elapsed_sec": round(ep_elapsed, 4),
        }
        history_rows.append(row)

        mark = " *BEST*" if is_best else ""
        print(
            f"  Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"lr={cur_lr:.6f} | train_loss={train_loss:.4f} acc={train_acc*100:5.2f}% | "
            f"val_loss={val_loss:.4f} acc={val_acc*100:5.2f}% ({ep_elapsed:.2f}s){mark}"
        )

    total_time = time.perf_counter() - t_start
    summary_meta = {
        "config": config_dict,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_acc": round(best_val_acc, 6),
        "total_train_time_sec": round(total_time, 3),
        "checkpoint_path": str(ckpt_path),
    }
    csv_path, json_path = save_history_files(save_dir, history_rows, summary_meta)

    print(
        f"[训练完成] 耗时 {total_time:.2f}s | 最优轮次 Epoch {best_epoch} "
        f"(val_loss={best_val_loss:.4f}, val_acc={best_val_acc*100:.2f}%)\n"
        f"           权重已保存: {ckpt_path}\n"
        f"           日志已落盘: {csv_path} & {json_path}"
    )
    return summary_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AES-128 侧信道神经网络建模训练脚本")
    parser.add_argument("--data", type=str, default="data/sim_traces.npz", help="数据集相对路径 (.npz 或 .h5)")
    parser.add_argument("--model-type", type=str, default="cnn", choices=["cnn", "mlp"], help="模型类型: cnn 或 mlp")
    parser.add_argument("--leakage", type=str, default="hw", choices=["hw", "id", "hd"], help="目标泄露模型")
    parser.add_argument("--byte-index", type=int, default=None, help="攻击目标字节索引 (默认读取数据集配置)")
    parser.add_argument("--epochs", type=int, default=15, help="训练总轮数")
    parser.add_argument("--batch-size", type=int, default=64, help="训练批大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 权重衰减系数")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout 比例")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Profiling 验证集划分比例")
    parser.add_argument("--seed", type=int, default=42, help="全局随机种子")
    parser.add_argument("--save-dir", type=str, default=None, help="输出实验目录 (例如 runs/smoke_cnn)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_pipeline(args)


if __name__ == "__main__":
    main()
