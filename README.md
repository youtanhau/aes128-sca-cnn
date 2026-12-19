# AES-128 功耗侧信道密钥恢复实验 (`aes128_sca_cnn`)

基于一维卷积神经网络（`SCACNN1D`）、多层感知机（`SCAMLP`）与传统相关性功耗分析（`CPA`）的 **AES-128 第一轮 SubBytes 功耗侧信道攻击（Profiled & Non-Profiled SCA）** 独立实验工程。

---

## 1. 项目目录结构

```text
aes128_sca_cnn/
├── .gitignore          # Git 忽略规则（排除 .venv、大体积轨迹与模型权重）
├── requirements.txt    # Python 依赖清单（含可选 HDF5 真实数据集接口说明）
├── README.md           # 项目说明与实验复现指南
├── aes_utils.py        # 标准 FIPS-197 AES S-Box、HW/HD 泄露函数与 GF(2^8) 代数自检
├── simulator.py        # 可控仿真功耗轨迹生成器（支持高斯噪声与随机时钟抖动错位）
├── dataset.py          # 无数据泄漏逐时间点标准化 DataLoader 及 ASCAD HDF5 适配接口
├── model.py            # 轻量级 SCAMLP 基线与抗抖动 SCACNN1D 模型定义
├── train.py            # 训练脚本（自动保存 best_model.pt 及逐轮 history.csv / history.json）
└── evaluate.py         # 核心侧信道评估（Key Rank / GE / SR / SNR）、CPA 对比与 300 DPI 出图
```

---

## 2. 环境配置

在项目根目录下创建并激活独立虚拟环境 `.venv`：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

运行密码学工具模块自检与全项目语法检查：

```powershell
.\.venv\Scripts\python.exe -m py_compile aes_utils.py simulator.py dataset.py model.py train.py evaluate.py
.\.venv\Scripts\python.exe aes_utils.py
```

---

## 3. 一键仿真与最小端到端烟雾测试

以下命令在不依赖任何外部大文件的前提下，生成含小幅随机时钟抖动（`--desync-max 2`）的仿真功耗数据，分别训练 `SCACNN1D` 与 `SCAMLP`，并在同一攻击集上与传统 `CPA` 基线对比密钥猜测熵（GE）和成功率（SR）：

```powershell
# 1) 生成可控仿真功耗轨迹 (Profiling 4000 条 + Attack 500 条, 目标字节 byte_index=2, HW 泄露, 时钟抖动 ±2)
.\.venv\Scripts\python.exe simulator.py --output data/sim_traces.npz --num-profiling 4000 --num-attack 500 --trace-len 100 --byte-index 2 --leakage hw --noise-std 1.35 --desync-max 2 --seed 2026

# 2) 训练 1D-CNN 模型 (自动落盘 best_model.pt、history.csv、history.json)
.\.venv\Scripts\python.exe train.py --data data/sim_traces.npz --model-type cnn --leakage hw --epochs 15 --batch-size 64 --lr 1e-3 --seed 42 --save-dir runs/smoke_cnn

# 3) 训练 MLP 基线模型
.\.venv\Scripts\python.exe train.py --data data/sim_traces.npz --model-type mlp --leakage hw --epochs 15 --batch-size 64 --lr 1e-3 --seed 42 --save-dir runs/smoke_mlp

# 4) 联合评估 SCACNN1D、SCAMLP 与传统 CPA 基线，输出 300 DPI 中文学术图表与报告
.\.venv\Scripts\python.exe evaluate.py --data data/sim_traces.npz --checkpoints runs/smoke_cnn runs/smoke_mlp --save-dir runs/smoke_eval --num-experiments 50 --seed 42
```

评估完成后，结果将导出至 `runs/smoke_eval/`：
- `metrics.json`：完整结构化指标（SNR 峰值、各方法首次/稳定达到 `GE < 1` 所需轨迹数、最终 GE/SR、恢复密钥字节）
- `summary.md`：中文评估摘要表
- `figures/snr_and_trace.png`：示例轨迹波形与 Profiling 集 SNR 峰值定位图
- `figures/training_curve.png`：基于 `history.csv` 绘制的训练/验证收敛曲线
- `figures/ge_comparison.png`：`SCACNN1D` / `SCAMLP` / `CPA` 的 Guessing Entropy 收敛对比曲线
- `figures/sr_comparison.png`：一阶密钥恢复 Success Rate 对比曲线

---

## 4. 接入真实硬件轨迹（如 ASCAD HDF5）与抗抖动消融扩展

### 4.1 接入 ASCAD 等真实 HDF5 轨迹
`dataset.py` 已内置面向 `Profiling_traces` / `Attack_traces` 标准分组结构的 `load_ascad_h5()` 适配函数：

1. 将下载好的 `ASCAD.h5`（或 `ASCAD_desync50.h5`）放入 `data/` 目录；
2. 先检查内部字段与维度（若文件缺失会给出友好提示而不会崩溃）：
   ```powershell
   .\.venv\Scripts\python.exe dataset.py --inspect-h5 data/ASCAD.h5
   ```
3. 直接将 `--data` 指向 `.h5` 文件即可复用整套训练与评估流水线（支持切换 `--leakage id` 256 类或 `--leakage hw` 9 类）：
   ```powershell
   .\.venv\Scripts\python.exe train.py --data data/ASCAD.h5 --model-type cnn --leakage hw --byte-index 2 --epochs 50 --save-dir runs/ascad_cnn
   .\.venv\Scripts\python.exe evaluate.py --data data/ASCAD.h5 --checkpoints runs/ascad_cnn --save-dir runs/ascad_eval
   ```

### 4.2 开展时钟抖动（Desynchronization）消融实验
只需调整 `simulator.py` 的 `--desync-max`（例如 `0`、`4`、`8`）生成不同失步程度的数据集，固定其余参数重新运行 `train.py` 与 `evaluate.py`，即可定量对比 `SCACNN1D`（平移鲁棒卷积池化）、`SCAMLP`（逐点全连接）与 `CPA`（逐时间点线性相关）在不同时钟抖动强度下的 `GE < 1` 所需轨迹数退化曲线。
