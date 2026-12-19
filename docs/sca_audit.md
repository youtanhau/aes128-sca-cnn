# AES-128 侧信道密钥恢复工程代码自审报告 (`docs/sca_audit.md`)

- **审查基准版本**：`main` 分支初始提交 `90f7c87`（当前工作分支：`exp/desync-ablation`）
- **审查范围**：`aes_utils.py`、`simulator.py`、`dataset.py`、`model.py`、`train.py`、`evaluate.py`
- **总体结论**：**未发现任何导致数据泄漏、标签错位或扭曲实验结论的严重缺陷（P0/P1 = 0）**。识别出 4 项属于架构容量对等性、极端边界仿真与小样本统计方差的**可改进/说明项（P2/P3）**，不影响多档时钟抖动消融实验结论的科学性与公平性。

---

## 一、 分级核查问题清单总览

| 编号 | 级别 | 所属模块 | 核查项摘要 | 对实验结论影响 |
| :---: | :---: | :---: | :--- | :--- |
| **A-01** | `PASS` | `dataset.py` / `evaluate.py` | `mean`/`std` 严格仅在 Profiling 训练子集 (`X_train_raw`) 拟合，Val/Attack 仅做前向变换 | 无泄漏 |
| **A-02** | `PASS` | `simulator.py` / `evaluate.py` | Profiling 随机可变密钥与 Attack 固定密钥完全隔离；候选密钥打分全程未接触真值密钥 | 无泄漏 |
| **A-03** | `P2` (可改进) | `model.py` | `SCACNN1D` (`108,889` 参数) 与 `SCAMLP` (`60,681` 参数) 存在 `1.79×` 参数量差距（91.7% 集中于 CNN 全连接头） | 可通过 `desync=0` 基线对照剥离容量因素 |
| **A-04** | `P2` (可改进) | `simulator.py` | `_apply_integer_desync` 采用首尾值复制延拓后叠加高斯热噪声；无 `np.roll` 回卷或零填充突变，但超低噪声极限下不如超长采样裁剪自然 | 在 `noise_std=1.35`、`PoI=45`、`desync<=10` 下无失真 |
| **A-05** | `P3` (说明项) | `evaluate.py` | `HW` 非均匀二项先验下直接累加 `log_softmax` 后验对数概率（遵循 ASCAD 标准协议，未额外减去 $\log P(Y=c)$ 先验项） | 渐近一致（Jeffreys 散度严格为正），仅在极少轨迹 $m<10$ 时方差略高 |
| **A-06** | `P3` (说明项) | `simulator.py` | `desync_max=0` 时 `_apply_integer_desync` 提前返回少消耗一次 `rng.integers`，导致 `desync=0` 与 `desync>0` 的 `X_attack` 热噪声抽样相位偏移一次（明文与目标密钥仍 100% 相同） | 独立同分布高斯噪声，50 次洗牌统计无偏 |

---

## 二、 四大专项逐行审查详情

### 1. 无泄漏与密钥隔离审查（`dataset.py`、`train.py`、`evaluate.py`）

1. **逐时间点标准化严格无泄漏**：
   - 在 `dataset.py`（第 `305–324` 行）中，`X_profiling` 先按固定随机种子随机切分为 `train_idx`（80%）与 `val_idx`（20%），随后 `fit_timewise_standardizer(X_train_raw)` **仅在训练子集 `X_train_raw` 上计算均值与标准差**。
   - `train.py`（第 `237–238` 行）将该训练子集统计量 `(mean, std)` 写入 `best_model.pt`；`evaluate.py`（第 `175–177` 行）推理攻击集时直接读取检查点内的 `(mean, std)`，绝不在验证集或攻击集上重新拟合统计量。
2. **CPA 增量中心化的代数无泄漏证明**：
   - `evaluate.py` 第 `272` 行预先计算了 `X_centered = X_attack_raw - np.mean(X_attack_raw, axis=0)` 以防止增量平方和 $\sum X^2 - (\sum X)^2/n$ 的浮点灾难性抵消。
   - **代数核验**：对任意时间点常数平移 $x'_i = x_i - c$，前 $n$ 条轨迹的皮尔逊相关系数分子与分母方差项满足：
     $$n\sum_{i=1}^n h'_i(x_i - c) - \left(\sum_{i=1}^n h'_i\right)\left(\sum_{i=1}^n x_i - nc\right) \equiv n\sum_{i=1}^n h'_i x_i - \left(\sum_{i=1}^n h'_i\right)\left(\sum_{i=1}^n x_i\right)$$
     $$n\sum_{i=1}^n (x_i - c)^2 - \left(\sum_{i=1}^n (x_i - c)\right)^2 \equiv n\sum_{i=1}^n x_i^2 - \left(\sum_{i=1}^n x_i\right)^2$$
     常数 $c$ 在任意前缀步 $n \in \{1,\dots,M\}$ 上**恒等精确抵消为 0**，因此前缀 $1..n$ 的 CPA 得分完全不依赖第 $n+1..M$ 条攻击轨迹，不存在未来轨迹信息泄漏。
3. **Profiling / Attack 密钥隔离与跨档位真值一致性**：
   - `simulator.py`（第 `192–201` 行）中，Profiling 集每条轨迹独立随机抽取 16 字节密钥 `K_profiling`（形状 `(N_prof, 16)`），彻底阻断模型通过记忆固定密钥下的明文字节来作弊的路径；Attack 集使用独立生成的单一固定密钥 `K_attack_single`。
   - 由于 `P_profiling`、`K_profiling`、`P_attack`、`K_attack_single` 均在调用 `_synthesize_trace_split()` 之前生成，在固定 `--num-profiling`、`--num-attack`、`--byte-index` 与 `--seed` 时，`desync_max = 0, 2, 6, 10` 四档实验的**攻击集明文序列与目标真值密钥字节完全一致**。
4. **评估阶段真值密钥零参与打分**：
   - `evaluate.py` 中神经网络（第 `206–213` 行）与 CPA（第 `268–281` 行）均在仅给定 `(X_attack, P_attack_byte)` 的条件下盲枚举全部 `k = 0..255` 计算得分矩阵 `(M, 256)` 并由 `argmax` 给出恢复密钥；CPA 对每个候选密钥独立在全时间窗 `0..L-1` 取 `max_t |r|`（未使用真实 PoI 裁剪）。`true_key_byte` 仅在打分完成后用于统计该字节在 256 个候选值中的排名（GE / SR）与单条轨迹辅助诊断准确率。

---

### 2. 仿真器边界细节与物理干扰建模（`simulator.py`）

1. **`--desync-max` 平移边界处理（第 `23–51`、`151–153` 行）**：
   - **无回卷与零填充伪影**：未使用 `np.roll`（避免尾部信号回卷至头部）或 `0` 填充（避免产生明显阶跃边界让网络直接识别位移量 `s`）。
   - **首尾延拓 + 后置热噪声**：向右平移 $s>0$ 时以 `traces[i, 0]` 填充前 $s$ 点，向左平移 $k=-s>0$ 时以 `traces[i, -1]` 填充末 $k$ 点，**随后**在第 `153` 行对全轨迹独立叠加 $\mathcal{N}(0, \sigma_{\text{noise}}^2)$ 测量热噪声。在 `noise_std = 1.35`（方差 `1.82`）远大于基线边值（幅值 `~0.4`）的设定下，两端不会暴露平坦常量段；且 `trace_len = 100`（索引 `0..99`）时，主兴趣点 `poi_index = 45` 距左端 `t=0` 为 `45` 个采样点、距右端 `t=99` 为 `54` 个采样点（三点主脉冲 `[44, 45, 46]` 距左右两端分别为 `44` 与 `53` 点），即使在 `desync_max = 10`（脉冲落于 `[34..56]`）时左右仍留有 `34` / `43` 点安全裕度，绝无有效泄露截断。
   - *改进建议 (`P2`)*：若未来测试 `noise_std < 0.1` 或超大抖动场景，可改为先合成长度 `L + 2 * desync_max` 的连续背景轨迹再滑动截取中心 `L` 窗口。
2. **PoI 脉冲与“随机掩码干扰”物理定位（第 `88–149` 行）**：
   - 主泄露在 `[poi-1, poi, poi+1]` 注入 `[0.50, 1.00, 0.55] * (HW(SBox[p ^ k]) - 4.0)` 三点瞬态电流尖峰，并在 `t=15` 与 `t=72` 注入相邻非目标字节（`byte_index ± 1`）的真实 SubBytes 算法噪声。
   - 代码中的 `random_mask_a` / `random_mask_b` 为**同芯片并行总线随机翻转引起的加性背景干扰**，而非针对目标字节的**布尔秘密共享掩码防护**（`SBox[p ^ k] ^ m`）。这一设计符合本实验将一阶 `CPA` 作为核心基线的目标（若引入布尔一阶掩码，一阶 SNR 与一阶 CPA 理论上恒为 0，需改用二阶 centered-product CPA）。

---

### 3. 训练收敛动力学与模型参数公平性（`model.py`、`train.py`）

1. **为什么烟雾测试中 CNN 与 MLP 均在 Epoch 4 达到最优 `val_loss`？**
   - **高噪声下的贝叶斯交叉熵理论下界**：9 类汉明重量满足二项分布 $\mathrm{Binomial}(8, 0.5)$，即 $P(Y=c)=\binom{8}{c}/256$，精确先验熵为 $H(Y) = -\sum_{c=0}^{8} P(c)\ln P(c) \approx 1.7635\text{ nats}$（约 `2.5442 bits`）。在烟雾测试 `noise_std = 1.35` + 背景干扰 + `desync_max = 2`（单点峰值 `SNR ≈ 0.202`）下，模型验证损失触及 `1.5435`（CNN）/ `1.5854`（MLP），对应感知互信息 $\hat{I}(X; Y) = H(Y) - \text{val\_loss} \approx 0.18\sim 0.22\text{ nats}$（在 `Profiling = 8,000` 扩样后 CNN 可进一步提升至 `0.279 nats`，`val_loss = 1.4845`），可见在 `desync_max = 2` 下真实条件互信息 $I(X; Y)$ 约 `0.22~0.28 nats`，理论最优条件交叉熵下界 $H(Y \mid X) = H(Y) - I(X; Y)$ 约 `1.48~1.54 nats`。
   - **小样本高维噪声过拟合动力学**：烟雾测试训练集仅 `3,200` 条轨迹（每轮 `50` 个 batch，`lr = 1e-3`），模型在前 `4` 轮（约 `200` 步梯度更新）即可学完 PoI 附近的低维有效映射并触达 `val_loss ≈ 1.54~1.58` 的贝叶斯下界；第 `5` 轮起，过参数化网络在较温和正则化（`dropout = 0.2`、`weight_decay = 1e-4`）下开始拟合其余 ~95 个非 PoI 采样点上的伪相关热噪声，导致 `train_loss` 继续降至 `0.74~0.81` 而 `val_loss` 缓慢回升。
   - **早停保护有效性**：`train.py` 严格依据最小 `val_loss`（等价于最大化验证集感知互信息 Perceived Information）保存 `best_model.pt`，有效避免了后期过拟合造成的概率校准退化。当阶段二将 Profiling 规模扩大至 `8,000` 条（训练集 `6,400` 条）时，噪声伪相关被进一步抑制，验证损失下界更稳健。
2. **`SCACNN1D` 与 `SCAMLP` 参数量逐层拆解（`trace_len = 100`, `num_classes = 9`）**：
   - **`SCACNN1D`（共 `108,889` 可训练参数）**：
     - 卷积特征提取器 `features`：`Conv1d(1→16, k=7)` (`112`) + `BN(16)` (`32`) + `Conv1d(16→32, k=5)` (`2,560`) + `BN(32)` (`64`) + `Conv1d(32→64, k=3)` (`6,144`) + `BN(64)` (`128`) = **`9,040` 参数（仅占 8.3%）**；
     - 分类全连接头 `classifier`：经 3 次 `AvgPool1d(2)` 后展平维度 `64 × 12 = 768`，`Linear(768→128)` (`98,432`) + `BN(128)` (`256`) + `Linear(128→9)` (`1,161`) = **`99,849` 参数（占 91.7%）**。
   - **`SCAMLP`（共 `60,681` 可训练参数）**：
     - `Linear(100→256)` (`25,856`) + `BN(256)` (`512`) + `Linear(256→128)` (`32,896`) + `BN(128)` (`256`) + `Linear(128→9)` (`1,161`) = **`60,681` 参数**。
   - **公平性评估 (`P2`)**：尽管 `SCACNN1D` 总参数量约为 `SCAMLP` 的 `1.79×`，但在阶段二 `desync_max = 0`（零时钟抖动对齐基线）下可直接对照二者表现——若零抖动下 MLP 与 CNN 性能接近，而随 `desync_max` 增至 `2, 6, 10` 时 MLP 急剧退化、CNN 保持稳健，即可严格证明增益源于**局部卷积+平均池化的平移不变归纳偏置**而非参数规模。后续若需严格等参数消融，仅需将 `SCACNN1D` 的 `fc_dim` 由 `128` 调至 `72`（总参数约 `65,049`）或增加 `1×1` 瓶颈卷积即可。

---

### 4. CPA、对数似然与 Key Rank 并列打分核查（`evaluate.py`）

1. **`log_softmax` 数值稳定性**：
   - 第 `195–196` 行使用 `torch.log_softmax(logits, dim=-1)`（内部通过减去最大值 $\max_j z_j$ 实现 Log-Sum-Exp 稳定化）并立即转为 `np.float64` 进行跨轨迹累加，彻底杜绝了 `softmax` 概率下溢导致 `log(0) = -inf` 的风险。
2. **Key Rank 并列打分策略（第 `115–125` 行）**：
   - **GE 采用无偏期望（平均）排名**：`rank = strictly_greater + 0.5 * ties_excluding_self`。当所有候选密钥得分完全并列（如 CPA 在仅 `m=1` 条轨迹方差为 0 时得分全为 `0.0`）时，`strictly_greater = 0`、`ties_excluding_self = 255`，计算得出排名严格为 **`127.5`**（完全无信息随机猜测理论均值），避免了乐观排名误报 `0` 或保守排名误报 `255`。当 $m \ge 2$ 且得分为连续浮点数时，并列概率趋于 0，平均/保守/乐观三种排名完全重合。
   - **SR 采用严格保守唯一首位命中**：`top1_hit = (strictly_greater == 0) & (ties_excluding_self == 0)`，仅当真值密钥得分严格高于其余全部 255 个候选密钥时才计为恢复成功。
3. **CPA 基线公平性**：
   - 与神经网络共享同一攻击集 `X_attack`、同一明文 `P_attack` 及**完全相同的 50 组随机洗牌索引矩阵 `permutations`**，采用标准一阶汉明重量模型 `HW(SBox[P ^ k])` 与全轨迹最大绝对皮尔逊相关系数 $\max_t |r_{k,t}|$，对照完全公平。
