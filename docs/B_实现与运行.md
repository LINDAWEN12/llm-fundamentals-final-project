# B 的实现与运行说明（Fourier 分析、progress measures、电路假设）

> 日期：2026-12-20（2026-12-21 补充成员信息与核查）  
> 成员 B：朱俊亦（241250042）  
> 分支：`feat/circuit-analysis`  
> 相关文档：[接口契约](接口契约.md) · [三人分工与任务清单](三人分工与任务清单.md) · [A 的实现与运行说明](A_实现与运行.md) · [C 的实现与运行说明](C_实现与运行.md) · [README](../README.md)

## 1. 已实现内容

### 1.1 Fourier / 电路分析（`analysis/fourier.py`）

- 实数正交 Fourier 基：`real_fourier_basis(p)`，频率 `1..(p-1)//2`，`sqrt(2/p) cos(2πkx/p)` 与 `sqrt(2/p) sin(2πkx/p)`；`fourier_power_spectrum(M, p)` 对矩阵前 `p` 行做投影，满足 Parseval（`Σ_k power_k + power_zero = ||M||_F²`）；
- 权重谱：
  - token embedding（`tok_emb.weight[:p]`）；
  - unembedding（`unembed.weight`）；
  - `embedding + unembedding` 合并谱；
  - neuron-logit map `W_L = unembed.weight @ mlp_out.weight`，形状 `(p, d_mlp)`（接口契约 §1.1）；
- key frequency 检测（`detect_key_frequencies`）：默认按 neuron-logit 谱主频选取；支持固定 `top_k` 与阈值两种模式（默认阈值 `0.05 × max`，上限 8 个，升序、去重、取值在 `1..(p-1)//2`）；
- Fourier 空间 restricted / excluded logits（`apply_fourier_logit_mask`）：对 logits 的输入网格 `(a, b)` 做 2D FFT，保留/去掉 key 频率的对角模式 `(k, k)` 与 `(-k, -k)`，并保留输入均值；与 C 的 `analysis/patching.py::apply_fourier_mask` 约定一致（测试覆盖二者数值一致）；
- progress measures（`evaluate_fourier_metrics`）：在 train / test split 上计算总 logits、restricted logits、excluded logits 的 loss / accuracy，以及 key 模式占 logits 方差的比例 `key_mode_variance_fraction`；
- attention head 频率结构（`analyze_heads`）：每个 head 的 logits 贡献为
  `head_outputs[:, 2, h, :] @ (W_U @ W_O[:, slice_h])^T`；统计平均因果注意力（3×3）、贡献 RMS、key 对角频率功率占比、全部对角频率功率占比、前 3 个对角频率；
- MLP neuron 频率结构（`analyze_neurons`）：每个 neuron 的 `W_L` 谱主频 / 振幅 / 集中度，以及激活的 2D 对角谱主频、激活率、平均激活、`wl_frequency` 与 `act_frequency` 一致率；
- 候选电路假设（`select_head_candidates` / `select_neuron_candidates`）：head 按 key 模式贡献 RMS 排序；neuron 按 key 频率上的 `W_L` 振幅 × 集中度排序。

### 1.2 脚本

- `scripts/run_fourier.py`：对单个 checkpoint 产出
  - `results/{run_id}/key_frequencies.json`（契约 §2.1）；
  - `results/{run_id}/circuit_hypotheses.json`（契约 §2.2）；
  - `results/{run_id}/fourier_spectrum.csv`、`head_fourier.csv`、`neuron_frequency.csv`；
  - `figures/{run_id}/fourier_spectrum.png`、`neuron_frequency.png`、`attention_patterns.png`、`circuit_diagram.png`。
- `scripts/run_progress.py`：遍历 `checkpoints/{run_id}/step_*.pt`，产出
  - `results/{run_id}/progress_measures.csv`（每 checkpoint 一行）；
  - `results/{run_id}/progress_summary.json`（key frequencies 来源、grokking epoch、最终 checkpoint 指标）；
  - `figures/{run_id}/progress_measures.png`（loss / accuracy / key-mode 方差比例三联图，带 grokking epoch 竖线）。
- 两个脚本都支持 `--model-module`（默认 `src.model`，测试用 `tests.contract_mock`）、`--device`、显式 `--split` / `--key-frequencies` / `--output-dir` / `--figure` 等参数，不硬编码 run_id。

## 2. 方法约定与定义

### 2.1 key frequency 选择

对 `W_L ∈ R^{p×d_mlp}` 的每一列（neuron 的 logit 权重）用正交 Fourier 基投影，频率 `k` 的 power 为该频率 cos/sin 两个系数在所有 neuron 上平方和。默认选取 `power ≥ 0.05 × max_k power` 的频率，上限 8 个，升序输出。

- 训练好的 baseline / 正结果 run 的谱呈明显双峰：3–4 个主频相对功率 0.3–1.0，其余频率 ≤ 0.03；阈值 0.05 能干净分开信号与噪声底；
- 负结果（`df20`、`shuffled`）谱接近平坦，阈值会选到上限 8 个；此时 `gini` 明显偏低（0.31 / 0.11），JSON 的 `notes` 会注明 "Spectrum is not sparse"；
- JSON 中额外保存 `gini`、完整 56 频 `spectrum` 与 `n_key_frequencies`；`top_k` 只在固定 top-k 模式出现（阈值模式省略，符合契约“可选”）。C 只强依赖 `key_frequencies` 字段。

### 2.2 restricted / excluded 定义（与 C 对齐）

- `restricted`：保留输入 `(a, b)` 均值 + 对角模式 `(k, k), (-k, -k)`（`k` 为 key frequencies）；
- `excluded`：去掉这些对角模式，保留均值和其他所有模式；
- `key_mode_variance_fraction = ||restricted − mean||² / ||total − mean||²`（全 `p²` 网格）；
- 与 `analysis/patching.py::apply_fourier_mask` 的 mask 约定相同，见 `tests/test_fourier.py` 中的数值比对。

### 2.3 电路假设的证据口径

- **head**：`key_frequency_fraction` = head logits 贡献中 key 对角模式功率 / 贡献的总去均值功率；`key_frequency_rms = logit_contribution_rms × sqrt(key_frequency_fraction)`；`diagonal_fraction` = 所有对角模式功率 / 总功率。若 `key_frequency_fraction ≈ diagonal_fraction`，说明该 head 的全部对角（加法）内容都落在 key 频率上；
- **neuron**：`wl_frequency` = `W_L` 列谱的 argmax 频率；`wl_amplitude` = 该频率的傅里叶系数范数；`act_frequency` = MLP 末位置激活（全 `p²` 输入）2D FFT 对角模式 argmax；显著 neuron 阈值 = `wl_amplitude ≥ 0.1 × max`；
- 这些都是**权重/激活层面的 Fourier 证据，不是因果结论**；因果验证由 C 用消融与 patching 完成。

## 3. 运行命令

```powershell
# B 测试（不依赖 transformers；含 6 个新测试）
python -m pytest -q tests/test_fourier.py

# 对单个 run 做 Fourier / key frequencies / 电路假设（默认读 step_040000.pt）
python scripts/run_fourier.py `
  --checkpoint checkpoints/modadd_p113_seed0/step_040000.pt `
  --run-id modadd_p113_seed0 --device cpu

# 对单个 run 做 progress measures（先有 key_frequencies.json；缺失时会从最终 checkpoint 自动检测并写出）
python scripts/run_progress.py --run-id modadd_p113_seed0 --device cpu

# 可选：固定 top-k 或调整阈值
python scripts/run_fourier.py --checkpoint ... --top-k 5
python scripts/run_fourier.py --checkpoint ... --threshold-ratio 0.05 --max-frequencies 8
```

本次实验环境：Python 3.10.11 + torch 2.14.1+cpu（无 GPU），全部 run 的 Fourier 分析约 15 s/run，progress measures 约 20 s/run（41 个 checkpoint）。

## 4. 结果

### 4.1 key frequencies（各 run 最终 checkpoint）

| 实验 | run_id | p | key_frequencies | gini | 备注 |
| --- | --- | --- | --- | --- | --- |
| baseline | `modadd_p113_seed0` | 113 | `[1, 30, 36, 56]` | 0.920 | 4 个主频 |
| baseline | `modadd_p113_seed1` | 113 | `[44, 54, 56]` | 0.931 | 3 个主频 |
| baseline | `modadd_p113_seed2` | 113 | `[38, 53, 56]` | 0.922 | 3 个主频 |
| 数据比例 0.5 | `modadd_p113_df50_seed0` | 113 | `[8, 16, 30, 56]` | 0.917 | 4 个主频 |
| wd=5 | `modadd_p113_wd5_seed0` | 113 | `[1, 30, 53]` | 0.957 | 3 个主频 |
| wd=0.1 | `modadd_p113_wd0p1_seed0` | 113 | `[1, 8, 19, 30, 36, 56]` | 0.808 | 6 个频率，多频竞争，40k 未完全收敛 |
| 数据比例 0.2 | `modadd_p113_df20_seed0` | 113 | `[1, 8, 10, 19, 23, 26, 30, 42]` | 0.313 | 40k 未泛化；谱平坦，触达上限 8 |
| 打乱标签 | `modadd_p113_shuffled_seed0` | 113 | `[2, 17, 24, 34, 39, 41, 49, 55]` | 0.112 | 无算法结构；谱平坦，触达上限 8 |
| 降级验证 | `modadd_p53_wd5_seed0` | 53 | `[1, 9, 15]` | 0.896 | 3 个主频 |
| smoke | `modadd_p31_smoke` | 31 | `[1, 2, 4, 7, 10, 12]` | 0.684 | 仅代码路径/部分电路，不作主结果 |

**观察**：不同 seed 学到的 key frequencies 并不相同（seed0/1/2 分别为 `{1,30,36,56}`、`{44,54,56}`、`{38,53,56}`），说明模加法存在多组等价频率电路；但每个收敛 run 都是稀疏的 3–4 个频率（gini ≥ 0.89），且该 run 的 embedding、unembedding、neuron-logit 三种谱的主频一致。负结果（df20、shuffled）gini 明显偏低，作为“无稀疏算法电路”的对照。

![seed0 Fourier spectra](../figures/modadd_p113_seed0/fourier_spectrum.png)

### 4.2 progress measures（对比 train/test 曲线与 Grokking）

| run_id | grokking epoch | 最终 total test loss | restricted test loss | excluded test loss | restricted test acc | excluded test acc | key-mode 方差占比 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `modadd_p113_seed0` | 3900 | 1.46e-4 | 6.31e-5 | 9.628 | 1.000 | 0.015 | 0.981 |
| `modadd_p113_seed1` | 3100 | 1.58e-4 | 5.86e-5 | 13.55 | 1.000 | 0.009 | 0.989 |
| `modadd_p113_seed2` | 8300 | 3.56e-3 | 1.87e-3 | 15.58 | 1.000 | 0.010 | 0.976 |
| `modadd_p113_df50_seed0` | 800 | 1.35e-4 | 6.90e-5 | 15.47 | 1.000 | 0.009 | 0.984 |
| `modadd_p113_wd5_seed0` | 700 | 5.14e-2 | 7.94e-2 | 25.63 | 1.000 | 0.005 | 0.964 |
| `modadd_p113_wd0p1_seed0` | 37800 | 0.166 | 0.0183 | 11.86 | 0.991 | 0.008 | 0.461 |
| `modadd_p113_df20_seed0` | —（40k 未泛化） | 32.09 | 5.443 | 40.01 | 0.113 | 0.003 | 0.119 |
| `modadd_p113_shuffled_seed0` | — | 32.77 | 8.807 | 32.77 | 0.009 | 0.010 | 0.001 |
| `modadd_p53_wd5_seed0` | 1400 | 5.08e-5 | 6.18e-7 | 6.538 | 1.000 | 0.026 | 0.986 |
| `modadd_p31_smoke`（仅 smoke） | — | 1.995 | 1.34e-3 | 12.06 | 1.000 | 0.015 | 0.648 |

> 定义：`excluded` 去掉 key 对角模式；最终值取 `step_040000.pt`（smoke 为 `step_003000.pt`）。`grokking epoch` 与 A 的 `experiment_summary` 一致（metrics.csv 每 100 epoch 记录，第一个 `train_acc≥0.9 且 test_acc≥0.9`）。

**seed0 训练动态（checkpoint 每 1k）**：

| epoch | total test loss | restricted test loss | excluded test loss | total test acc | restricted test acc | excluded test acc | key-mode 方差占比 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 4.74 | 4.74 | 4.74 | 0.009 | 0.009 | 0.009 | 0.000 |
| 1000 | 11.90 | 2.75 | 15.31 | 0.063 | 0.315 | 0.015 | 0.153 |
| 2000 | 8.60 | 1.33 | 15.49 | 0.149 | 0.634 | 0.015 | 0.512 |
| 3000 | 3.50 | 0.424 | 15.00 | 0.412 | 0.924 | 0.017 | 0.762 |
| 4000 | 0.163 | 0.0029 | 10.95 | 0.949 | 1.000 | 0.030 | 0.836 |
| 5000 | 0.0006 | 0.0002 | 6.96 | 1.000 | 1.000 | 0.022 | 0.954 |
| 40000 | 1.46e-4 | 6.31e-5 | 9.628 | 1.000 | 1.000 | 0.015 | 0.981 |

**观察**：

1. **restricted 先于 total 泛化**：seed0 在 epoch 1000 时 restricted test acc 已有 0.315、epoch 3000 到 0.924，而 total test acc 到 epoch 4000 才 0.949；excluded 准确率始终 ≈ 1/113（随机）。这与 Nanda 的 progress measures 预期一致：模型先学 Fourier 算法电路，随后 logits 才清理掉记忆成分并整体泛化。
2. **key 模式方差占比在 Grokking 前后快速上升**（seed0：0.153@1k → 0.512@2k → 0.762@3k → 0.836@4k → 0.98+），之后保持高位。
3. **因素对比**：df50 与 wd5 更早 Grokking，最终同样收敛到稀疏 key 频率（3–4 个）；wd0.1 学习慢，40k 时 restricted test acc 0.991 已高于 total test acc 0.974（算法电路已基本成型但总 logits 仍含其他成分），自身 key-mode 方差占比仅 0.461、频谱有 6 个频率——与“weight decay 促进电路竞争并清理记忆成分”的解释一致；df20 与 shuffled 始终未形成 key 频率结构（key-mode 方差占比 0.12 / 0.001，restricted acc 0.113 / 0.009）。
4. **P=31 smoke** 的 restricted test acc 达 1.000、key-mode 占比 0.648，但 total test acc 仅 0.644：说明部分 Fourier 结构已出现但训练不充分；只作代码路径验证，不作主结果。

![seed0 progress measures](../figures/modadd_p113_seed0/progress_measures.png)

### 4.3 电路假设（权重层面，待 C 因果验证）

base 三个 seed 的 head 分析（seed0）：

| head | "=" 查询对 (a, b, =) 平均注意力 | 贡献 RMS | key 模式贡献 RMS | key 对角占比 | 全部对角占比 | 前 3 对角频率 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | (0.49, 0.49, 0.03) | 0.0120 | 0.0020 | 0.028 | 0.028 | 1, 30, 36 |
| 1 | (0.48, 0.48, 0.05) | 0.0117 | 0.0031 | 0.068 | 0.068 | 30, 36, 53 |
| 2 | (0.49, 0.49, 0.02) | 0.0123 | 0.0021 | 0.030 | 0.030 | 36, 1, 30 |
| 3 | (0.49, 0.48, 0.03) | 0.0165 | 0.0036 | 0.047 | 0.047 | 1, 30, 2 |

- **所有 head 的 `key 对角占比 ≈ 全部对角占比`**：每个 head 的 logits 贡献中，绝大多数（≥98%）对角（加法）模式能量落在 key frequencies 上，非 key 对角频率只有很小残差（如 seed0 head1 的 k=53 仅占 0.3%）；
- 4 个 head 的注意力从 "=" 位置到 a、b 都接近 0.50/0.50、到自身约 0.02–0.05：在 1 层无 LayerNorm 模型里，head 主要以近均匀权重混合 a、b 的 embedding，单看注意力权重无法区分 head 分工；各 head 的差异主要体现在其 OV 读出偏好的 key 频率（如 seed0 head1 偏 30、head2 偏 36、head3 偏 1）；
- 候选 head 排序（按 key 模式贡献 RMS）：seed0 `[3, 1, 2, 0]`，seed1 `[1, 3, 0, 2]`，seed2 `[3, 0, 1, 2]`，p53 `[2, 0, 1, 3]`；完整证据见各 run 的 `circuit_hypotheses.json` 与 `head_fourier.csv`；
- **MLP neuron**：收敛 run 中几乎所有 neuron 的 `W_L` 谱 argmax 都在 key frequencies 上（511–512 / 512），但振幅高度长尾；以 `≥10% max` 为显著阈值，seed0/1/2 分别有 185 / 154 / 209 个显著 neuron，且显著 neuron 都落在 key 频率上；激活频率与 `W_L` 频率一致率 seed0/1/2 为 0.773 / 0.979 / 0.955（p53 为 0.986）；高振幅 neuron 的 `W_L` 集中度约 0.9–0.97，即单个 neuron 主要编码一个 key 频率；
- 候选 neuron（top 12，按 key 频率振幅）：seed0 `(504, k=36), (374, k=36), (214, k=36), (19, k=30), (311, k=36)`；seed1 `(45, k=44), (256, k=56), (23, k=44), (418, k=54)`；seed2 `(68, k=53), (41, k=56), (1, k=53)`；完整列表见 `circuit_hypotheses.json`。

![seed0 neuron frequency](../figures/modadd_p113_seed0/neuron_frequency.png)

![seed0 attention patterns](../figures/modadd_p113_seed0/attention_patterns.png)

![seed0 circuit diagram](../figures/modadd_p113_seed0/circuit_diagram.png)

**电路假设（待验证）**：模型用 3–4 个 key frequencies 的正弦 embedding 表示 `a`、`b`，attention 以近均匀权重把 a、b 的 token 表示混合到 "=" 位置，MLP 中大量 neuron 两两配对形成这些频率的乘法（`cos/sin(k(a+b))`），再由 unembedding 读出 `(a+b) mod p`。因果上应表现为：只保留 key 频率的 logits 足以恢复泛化（B 的 restricted 结果与 C 的 Fourier 消融一致），去掉 key 频率后准确率降到随机；单个 head / neuron 的消融效应因 head 之间、neuron 之间冗余而较分散（预测较强效应出现在显著 neuron 成组消融和高 key 贡献 head 上）。以上预测需由 C 的 head/neuron 消融、activation patching 与 Fourier 消融检验。

## 5. 给 C 的交接

- `results/{run_id}/key_frequencies.json`：已为全部 run 生成（含 `seed0/1/2`、因素实验、`shuffled`、`p53`、`p31 smoke`），字段符合契约 §2.1（`p, run_id, checkpoint, key_frequencies, method, source, gini, n_key_frequencies, spectrum, notes`；阈值模式不含 `top_k`）；
- `results/{run_id}/circuit_hypotheses.json`：字段符合契约 §2.2（`head_candidates` 含 `layer, head, rank, key_frequency_fraction, diagonal_fraction, key_frequency_rms, logit_contribution_rms, evidence`；`neuron_candidates` 含 `index, frequency, activation_frequency, wl_amplitude, wl_concentration, active_fraction, evidence`）；
- 正式因果运行（已在 seed0 上用 `--output-dir results/smoke_causal_b_p113` 做过轻量联调：C 自动读取 B 的 key frequencies，生成 `fourier` 的 restricted/excluded 行，restricted test loss 6.3e-5、excluded test loss 9.4，和 B 的进度表一致）：

```powershell
python scripts/run_causal.py `
  --checkpoint checkpoints/modadd_p113_seed0/step_040000.pt `
  --run-id modadd_p113_seed0 --model-module src.model --device cpu
```

- 建议 C 至少对 baseline 三个 seed 与 `wd5`/`wd0.1`/`shuffled` 对照运行 `run_causal.py`；B 的假设里 head 排序仅供参考，请以消融/patching 为准。

## 6. 已知限制与边界

- **key frequency 阈值是启发式**：`0.05 × max` 与上限 8 是从本组模型的谱间隙（主频相对功率 ≥ 0.08，噪声 ≤ 0.03）定的；不是论文规定的唯一标准。阈值/上限可通过 CLI 调整，JSON 记录了 `method` 和完整谱；
- **不同 seed 的 key frequencies 不同**：B 不强行统一频率集合；C 应按每个 run 自己的 `key_frequencies.json` 做 Fourier 消融；
- **restricted / excluded 使用最终 checkpoint 的 key frequencies**，在所有 epoch 上固定，因此早期 checkpoint 的 restricted 指标受最终频率集合影响（例如 wd0.1 的 6 频率集合）；这符合 Nanda 的“用最终电路频率回溯 progress measures”的做法；
- **负结果的 key 列表触达上限 8**：`df20` / `shuffled` 的谱平坦，`key_frequencies` 不应解读为真实频率；它们的价值和 `gini`、`restricted` / `excluded` 指标一起看；
- **head 证据仅为权重/平均注意力层面**：注意力权重几乎均匀，单 head 的因果作用需 C 的消融；`key_frequency_fraction` 是相对 head 总 logits 贡献（含非对角成分），不是绝对重要性；我们同时报告了 `key_frequency_rms` 作为绝对量；
- **neuron 频率来自 `W_L` 与激活的逐 neuron argmax**：高维 `W_L` 中大量低振幅 neuron 的 argmax 都落在 key 频率，不代表它们都重要；用 `≥10% max` 振幅阈值区分显著 neuron，但最终仍需 C 的 neuron 消融；
- **progress measures 的 checkpoint 间隔为 1000 epoch**，Grokking epoch 来自 metrics.csv（每 100 epoch）；曲线是离散采样；
- `modadd_p31_smoke` 与 `modadd_p53_wd5_seed0` 的频率/图仅用于代码路径与降级验证，其中 p31 不作主结果；
- 当前环境无 GPU，分析均在 CPU 上完成；进度表未做多 seed 因素实验（因素 run 仍只有 seed 0）。

## 7. 交付物清单

```text
analysis/fourier.py
scripts/run_fourier.py
scripts/run_progress.py
tests/test_fourier.py
docs/B_实现与运行.md
results/{run_id}/key_frequencies.json
results/{run_id}/circuit_hypotheses.json
results/{run_id}/fourier_spectrum.csv
results/{run_id}/head_fourier.csv
results/{run_id}/neuron_frequency.csv
results/{run_id}/progress_measures.csv
results/{run_id}/progress_summary.json
figures/{run_id}/fourier_spectrum.png
figures/{run_id}/neuron_frequency.png
figures/{run_id}/attention_patterns.png
figures/{run_id}/circuit_diagram.png
figures/{run_id}/progress_measures.png
```

已覆盖的 run：`modadd_p113_seed0/1/2`、`modadd_p113_df20_seed0`、`modadd_p113_df50_seed0`、`modadd_p113_wd0p1_seed0`、`modadd_p113_wd5_seed0`、`modadd_p113_shuffled_seed0`、`modadd_p53_wd5_seed0`、`modadd_p31_smoke`。
