# AES-128 侧信道密钥恢复评估报告

## 1. 数据集与泄露定位核验
- **数据源**: `data\ablation_desync2.npz` (攻击目标字节 `byte_index=2`，真值密钥 `0xF6`)
- **评估规模**: Attack 轨迹 `500` 条 | 随机洗牌实验次数 `50` 次
- **时钟抖动配置**: `desync_max=2` | 高斯噪声 `noise_std=1.35`
- **SNR 峰值核验**: 实测峰值位于 `t=44` (`SNR=0.1796`)，预设真实主 PoI 为 `t=45`（偏差 `1` 个采样点）

## 2. 神经网络与 CPA 基线核心指标对比

| 方法 | 泄露模型 | 单条轨迹准确率 | 首次 GE < 1 轨迹数 | 稳定 GE < 1 轨迹数 | 最终 GE | 最终 SR | 全量恢复密钥 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCACNN1D** | `hw` | 36.00% | 25 | 25 | 0.0000 | 100.0% | `0xF6` (OK) |
| **SCAMLP** | `hw` | 35.00% | 30 | 30 | 0.0000 | 100.0% | `0xF6` (OK) |
| **CPA** | `hw` | — | 111 | 111 | 0.0000 | 100.0% | `0xF6` (OK) |

## 3. 导出图表清单 (300 DPI)
- `snr_and_trace`: `runs\ablation_desync2\figures\snr_and_trace.png`
- `ge_comparison`: `runs\ablation_desync2\figures\ge_comparison.png`
- `sr_comparison`: `runs\ablation_desync2\figures\sr_comparison.png`
- `training_curve`: `runs\ablation_desync2\figures\training_curve.png`
