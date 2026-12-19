# AES-128 侧信道密钥恢复评估报告

## 1. 数据集与泄露定位核验
- **数据源**: `data\ablation_desync10.npz` (攻击目标字节 `byte_index=2`，真值密钥 `0xF6`)
- **评估规模**: Attack 轨迹 `500` 条 | 随机洗牌实验次数 `50` 次
- **时钟抖动配置**: `desync_max=10` | 高斯噪声 `noise_std=1.35`
- **SNR 峰值核验**: 实测峰值位于 `t=41` (`SNR=0.0183`)，预设真实主 PoI 为 `t=45`（偏差 `4` 个采样点）

## 2. 神经网络与 CPA 基线核心指标对比

| 方法 | 泄露模型 | 单条轨迹准确率 | 首次 GE < 1 轨迹数 | 稳定 GE < 1 轨迹数 | 最终 GE | 最终 SR | 全量恢复密钥 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCACNN1D** | `hw` | 32.40% | 79 | 92 | 0.0000 | 100.0% | `0xF6` (OK) |
| **SCAMLP** | `hw` | 27.00% | 293 | 293 | 0.0000 | 100.0% | `0xF6` (OK) |
| **CPA** | `hw` | — | 459 | 459 | 0.0000 | 100.0% | `0xF6` (OK) |

## 3. 导出图表清单 (300 DPI)
- `snr_and_trace`: `runs\ablation_desync10\figures\snr_and_trace.png`
- `ge_comparison`: `runs\ablation_desync10\figures\ge_comparison.png`
- `sr_comparison`: `runs\ablation_desync10\figures\sr_comparison.png`
- `training_curve`: `runs\ablation_desync10\figures\training_curve.png`
