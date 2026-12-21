# 从记忆到算法：Transformer 的 Grokking 电路与 LLM 可解释性

2026 大模型技术基础课程大作业 · 最终提交仓库

> 当前状态：项目已完成。A 的训练管线、`P=113` baseline（3 seeds）与因素实验已全部完成并复现 Grokking；B 的 Fourier 谱、key frequencies、progress measures、电路假设与全部 run 的图表已完成；C 已在 10 个 run 上完成真实模加法因果验证（Fourier 消融、head/neuron/group 消融、activation patching 与对照），并已跑通 GPT-2 small 的 3-seed induction head 迁移；最终报告见 [docs/最终报告.md](docs/最终报告.md)。

## 组成员与分工

> 组内已确认的成员信息与分工如下；最终提交前保持信息完整。

| 姓名 | 学号 | 负责模块 |
| --- | --- | --- |
| 段涵博 | 241250094 | 训练/实验管线、checkpoint、因素实验、集成（A） |
| 朱俊亦 | 241250042 | Fourier/progress measures、电路定位、可视化（B） |
| 林天问 | 241250034 | 消融/patching、因果验证、LLM 迁移（C） |

> 详细任务、交付物与 gate 见 [三人分工与任务清单](docs/三人分工与任务清单.md)；工程、文档与复现由三人共同承担，A 负责最终集成。A（段涵博 / 241250094）、B（朱俊亦 / 241250042）、C（林天问 / 241250034）的姓名与学号已填写。

## 项目简介

本项目研究 Transformer 在小型算法任务上的机制可解释性。以模加法任务上的 Grokking 为可控实验平台，复现 Nanda et al. (2023) 的电路分析，使用 Fourier 特征、progress measures、activation patching 与消融实验，研究模型从记忆到算法的训练动态；并比较数据比例、weight decay 与随机种子对电路形成的影响。最后在 GPT-2 small / Pythia-70M 上做一个 induction head 的小型迁移验证。

**说明：** 本项目不是实现 Agent 或某个具体的 LLM 组件，而是复现并扩展一套 Transformer 机制可解释性方法。Grokking 是可控实验平台，项目的目标是把方法迁移到小型语言模型的可解释性分析。

## 当前文档

- [最终报告（整合 A/B/C 的方法与结果）](docs/最终报告.md)
- [A 最终集成工作总结（接手时的进度与本轮改动）](docs/A_最终集成工作总结.md)
- [选题说明](docs/选题说明_Transformer机制可解释性.docx)
- [课程大作业说明](docs/2026大模型技术基础课程大作业.docx)
- [三人分工与任务清单（A/B/C）](docs/三人分工与任务清单.md)
- [接口契约（A ↔ B ↔ C）](docs/接口契约.md)
- [A 的实现与运行说明](docs/A_实现与运行.md)（训练管线 + baseline + 因素实验）
- [B 的实现与运行说明](docs/B_实现与运行.md)（Fourier 分析 + progress measures + 电路假设）
- [C 的实现与运行说明](docs/C_实现与运行.md)（因果验证 + LLM 迁移）
- [审查意见与待组内确认事项](docs/审查意见与待确认事项.md)（项目前期的审查记录，不是最终实验报告）

## 研究问题

1. **训练动态**：模加法任务上，模型何时从记忆转向泛化？
2. **电路发现**：模型使用哪些 attention head、MLP 神经元和 Fourier 特征完成模加法？
3. **因果验证**：这些组件是否是泛化的因果必要条件？数据比例、weight decay 和随机种子如何改变电路竞争？
4. **LLM 迁移**：同样的可解释性工具能否在 GPT-2 small / Pythia-70M 上识别 induction head，并通过消融验证其作用？

## 技术路线

1. 在模加法任务上训练小型 Transformer，记录训练/测试准确率与 checkpoint；
2. 用 Fourier 分析、progress measures 定位算法电路；
3. 用激活替换、路径替换和组件消融做因果验证；
4. 比较数据比例、weight decay 与随机种子对“记忆—算法”电路竞争的影响；
5. 在 GPT-2 small / Pythia-70M 上做 induction head 迁移验证。

## 目录结构

```text
configs/        训练配置（P=113 baseline / P=53 wd=5 / P=31 smoke）
src/            A：model.py（ModAddTransformer / 契约接口）、data.py、train.py
analysis/       B：fourier.py（Fourier 谱 / progress measures / 电路假设）；C：patching.py（因果干预）、induction.py（LLM induction）
scripts/        训练、实验矩阵、绘图、汇总、B 的 Fourier/progress、因果与 induction 入口
tests/          pytest 接口契约与端到端测试
results/        小体积可复现结果：metrics.csv / split.npz / B 的 key_frequencies.json 等 / 汇总表 / C 的 LLM 结果
figures/        各 run 的 train/test 曲线图与 B 的 Fourier / progress / 电路图
docs/           选题、分工、接口契约、A/C 实现说明、审查记录
checkpoints/    训练产出 checkpoint（仓库仅跟踪每个 run 的最终 step，供 B/C 加载；中间 step 本地保留、不入 git）
```

## 环境依赖

- Python 3.10+；依赖见 [requirements.txt](requirements.txt)（`torch`、`numpy`、`matplotlib`、`transformers`、`pytest`）；
- 本次训练实测环境：Python 3.13、torch 2.7.1+cu126、RTX 4070 Laptop GPU（8GB）；无 GPU 时用 `--device cpu` 也可运行（较慢，审查记录的 CPU 估算约 90 ms/epoch）；
- 不训练语言模型；GPT-2 只做推理与消融，缓存与权重不进 git。

## 运行命令

```powershell
# 运行全部测试（接口契约 + 端到端）
python -m pytest -q

# A：训练单次 run（config + CLI 覆盖）
python scripts/train_modadd.py --config configs/p113_baseline.json --run-id modadd_p113_seed0 --seed 0 --device cuda

# A：整套实验（smoke / baseline seeds / 因素实验 / 对照；已完成 run 自动跳过）
python scripts/run_experiments.py --suite all --device cuda

# A：画曲线与汇总表
python scripts/plot_metrics.py --run-id modadd_p113_seed0
python scripts/summarize_runs.py

# B：Fourier / key frequencies / 电路假设（单个 run；默认 read step_040000.pt）
python scripts/run_fourier.py --checkpoint checkpoints/modadd_p113_seed0/step_040000.pt --run-id modadd_p113_seed0 --device cpu

# B：progress measures（遍历该 run 的 checkpoint 轨迹）
python scripts/run_progress.py --run-id modadd_p113_seed0 --device cpu

# C：模加法因果实验（需要 A 的 checkpoint + split，B 有 key_frequencies 时自动加 Fourier 行）
python scripts/run_causal.py --checkpoint checkpoints/modadd_p113_seed0/step_040000.pt --run-id modadd_p113_seed0 --model-module src.model --device cuda

# C：LLM induction 迁移（详见 docs/C_实现与运行.md）
python scripts/run_induction.py --model-name gpt2 --num-sequences 32 --half-length 32 --top-k 5 --random-heads 3
```

A 的模型/checkpoint/split 接口与给 B/C 的交接说明见 [A 的实现与运行说明](docs/A_实现与运行.md) 与 [接口契约](docs/接口契约.md)。

## 实验配置

> 详细审查记录见 [审查意见与待确认事项](docs/审查意见与待确认事项.md)（项目前期记录）；以下为最终采用的配置。

- **主实验规模**：建议以 Nanda 的主配置 `P=113` 为基线；论文附录 C.2.2 报告 `P=53` 在原始 `weight_decay=1` 下不泛化，需要把 `weight_decay` 提高到约 `5` 才出现 Grokking；`P=31` 论文未报告结果，只适合做 smoke test，不宜作为主结果。
- **模型实现**：1 层 ReLU Transformer，`d_model=128`、4 个 attention head、MLP 512；无 LayerNorm，embed/unembed 不共享，使用 learned positional embeddings；输入为 `a b =`，在 `=` 位置预测 `(a+b) mod p`。
- **算力**：审查时在本机做的快速计时约为 90 ms/epoch，按 40k epoch 推算约 1 小时/次；T4 仍可加速，但不应成为启动代码的前提。55.13 元云券是否可用于 GPU、单价与附加费用需先确认。
- **范围**：先保证 MVP（Grokking 基线、Fourier/progress measures、至少一个因果结论）；因素研究与 LLM 迁移按时间和算力决定，冲高项后置。
- **接口契约**：A/B/C 之间的模型、checkpoint、split、key frequencies 与结果字段见 [接口契约](docs/接口契约.md)。

## 预期成果

- 可复现的训练与分析代码；
- Fourier 谱、progress measures、因果消融与 LLM 迁移验证结果；
- 公开 GitHub 仓库、完整 README 与最终报告。

> 以上为完整目标；实际执行范围按组内 gate 与算力情况收缩，MVP 与降级顺序见审查记录。

## 当前进度

- [x] 选题说明与初步研究设计
- [x] 三人分工方案与项目计划文档整理
- [x] A/B/C 接口契约
- [x] 组内确认分工、接口与实验配置
- [x] A：模型 / 数据 / 训练管线与契约测试（`src/`、`configs/`、`scripts/`、`tests/`）
- [x] A：`P=113` baseline 复现（seed 0/1/2，3 个 seed 全部 Grokking；checkpoint + metrics + split）
- [x] A：因素实验与对照（数据比例 0.2/0.5、wd 0.1/5.0、shuffled-label、P=53 wd=5）
- [x] C：因果消融 / activation patching 工具与测试（`feat/causal-llm`）
- [x] C：LLM induction 检测 / head 消融工具与测试
- [x] C：真实模加法因果结果（10 个 run；见 [results/causal_summary.md](results/causal_summary.md)）
- [x] C：GPT-2 small induction head 最小结果（3 seeds，32×32；见 [results/llm_induction/gpt2/](results/llm_induction/gpt2/)）
- [ ] C：LLM 迁移扩展（Pythia / 更大样本，可选扩展，未做）
- [x] B：Fourier / progress measures 工具与电路假设（`analysis/fourier.py`、`scripts/run_fourier.py`、`scripts/run_progress.py`、`tests/test_fourier.py`）
- [x] B：全部 run 的 `key_frequencies.json` / `circuit_hypotheses.json`、progress measures 与 Fourier / progress / 电路图
- [x] 电路发现与因果验证（B 的权重层面假设 + C 的真实消融/patching 结果）
- [x] 最终报告与仓库整理（[docs/最终报告.md](docs/最终报告.md)）

A 的 baseline / 因素实验、B 的 Fourier 分析、key frequencies、progress measures、电路假设与全部 run 的图表、C 的 10-run 真实模加法因果验证与 GPT-2 induction 最小结果均已完成，汇总见下节与 [docs/最终报告.md](docs/最终报告.md)。已知问题与限制见 [docs/A_实现与运行.md](docs/A_实现与运行.md) 第 9 节、[docs/B_实现与运行.md](docs/B_实现与运行.md) 第 6 节与最终报告第 6 节。

## 当前结果：模加法 Grokking（A，复现与因素实验）

主配置 `P=113`、`d_model=128`、4 heads、MLP 512、30% 训练数据、full-batch AdamW（`lr=1e-3`、`wd=1`、40k epoch），3 个 seed 全部复现 Grokking（先记忆后泛化，约 100–300 epoch train acc 到 1.0，test acc 在约 3k–8k epoch 骤升到 1.0）。每个 run 保存 `results/{run_id}/metrics.csv`、`split.npz` 与每 1k epoch 的 checkpoint（位于 `checkpoints/{run_id}/`；仓库仅跟踪每个 run 的最终 `step_040000.pt`，中间 step 不入 git，重新训练可生成）。

| 实验 | run_id | 数据比例 | wd | seed | 最终 test acc | Grokking epoch |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | `modadd_p113_seed0` | 0.3 | 1.0 | 0 | 1.0000 | 3900 |
| baseline | `modadd_p113_seed1` | 0.3 | 1.0 | 1 | 1.0000 | 3100 |
| baseline | `modadd_p113_seed2` | 0.3 | 1.0 | 2 | 1.0000 | 8300 |
| 数据比例 | `modadd_p113_df20_seed0` | 0.2 | 1.0 | 0 | 0.0135 | —（40k 未泛化） |
| 数据比例 | `modadd_p113_df50_seed0` | 0.5 | 1.0 | 0 | 1.0000 | 800 |
| weight decay | `modadd_p113_wd0p1_seed0` | 0.3 | 0.1 | 0 | 0.9737 | 37800 |
| weight decay | `modadd_p113_wd5_seed0` | 0.3 | 5.0 | 0 | 1.0000 | 700 |
| 打乱标签对照 | `modadd_p113_shuffled_seed0` | 0.3 | 1.0 | 0 | 0.0088（≈1/113） | — |
| 降级验证 | `modadd_p53_wd5_seed0` | 0.3 | 5.0 | 0 | 1.0000 | 1400（P=53） |

> `Grokking epoch` = 第一个 `train_acc ≥ 0.9 且 test_acc ≥ 0.9` 的已记录 epoch（每 100 epoch 记录）。完整汇总：[results/experiment_summary.md](results/experiment_summary.md)（[csv](results/experiment_summary.csv)）；实现与细节见 [docs/A_实现与运行.md](docs/A_实现与运行.md)。

![P=113 baseline seed 0](figures/modadd_p113_seed0/metrics.png)

**要点**：weight decay 越大 Grokking 越早（wd=5 → 约 700 epoch），wd=0.1 大幅推迟且 40k 内未完全泛化；数据比例 50% 加速（约 800 epoch），20% 在 40k 内未泛化（负结果）；打乱标签模型只能记忆训练集（test acc ≈ 随机）；P=53 需配 `wd=5` 才 Grokking（约 1400 epoch）。

**已知问题与限制**：Grokking 发生步数（约 3.1k–8.3k）早于论文图示的约 10k 且 seed 方差较大；因素实验固定 seed 0（单点估计）；`df20` 为 40k 内未泛化的负结果、`wd=0.1` 未完全收敛；B 的 key frequency 阈值为启发式、不同 seed 的频率集合不同；checkpoint 不保存 optimizer 状态（不支持续训）。详见 [docs/A_实现与运行.md](docs/A_实现与运行.md) 第 9 节与 [docs/最终报告.md](docs/最终报告.md) 第 6 节。

## 当前结果：Fourier 分析、progress measures 与电路假设（B）

B 已对全部 10 个 run 完成 Fourier 谱（embedding / unembedding / neuron-logit map `W_L = W_U W_out`）、key frequency 检测、restricted / excluded progress measures、head / neuron 频率结构与候选电路假设。完整方法与结果见 [docs/B_实现与运行.md](docs/B_实现与运行.md)。

**Key frequencies（最终 checkpoint）**：收敛的 baseline / 正结果 run 都是稀疏的 3–4 个主频，不同 seed 学到的频率集合不同；负结果谱平坦（`gini` 明显偏低）：

| run_id | key_frequencies | gini | 备注 |
| --- | --- | --- | --- |
| `modadd_p113_seed0` | `[1, 30, 36, 56]` | 0.920 | baseline |
| `modadd_p113_seed1` | `[44, 54, 56]` | 0.931 | baseline |
| `modadd_p113_seed2` | `[38, 53, 56]` | 0.922 | baseline |
| `modadd_p113_df50_seed0` | `[8, 16, 30, 56]` | 0.917 | df=0.5，早 Grokking |
| `modadd_p113_wd5_seed0` | `[1, 30, 53]` | 0.957 | wd=5，早 Grokking |
| `modadd_p113_wd0p1_seed0` | `[1, 8, 19, 30, 36, 56]` | 0.808 | wd=0.1，6 频率，40k 未完全收敛 |
| `modadd_p113_df20_seed0` | 8 频率（触达上限） | 0.313 | 40k 未泛化，谱平坦 |
| `modadd_p113_shuffled_seed0` | 8 频率（触达上限） | 0.112 | 打乱标签对照，无算法结构 |
| `modadd_p53_wd5_seed0` | `[1, 9, 15]` | 0.896 | P=53 降级验证 |
| `modadd_p31_smoke` | `[1, 2, 4, 7, 10, 12]` | 0.684 | smoke，不作主结果 |

**Progress measures**：restricted（只保留 key 对角频率）在 total 泛化前就已经学得更好，excluded（去掉 key 对角频率）准确率始终 ≈ 1/p。以 seed0 为例：epoch 1000 时 restricted test acc 0.315、total 0.063；epoch 3000 时 restricted 0.924、total 0.412；key-mode 方差占比从 0.153 升到 0.98+；最终 restricted test acc 1.000、excluded 0.015。三个 baseline seed 最终 restricted test acc 均为 1.000、excluded 为 0.009–0.015、key-mode 方差占比 0.976–0.989；`wd0.1` 在 40k 时 restricted acc 0.991 > total 0.974（key-mode 占比 0.461），`df20`/`shuffled` 的 restricted acc 仅 0.113/0.009、占比 0.119/0.001。全部数值见各 run 的 `results/{run_id}/progress_measures.csv` 与 `progress_summary.json`。

**电路假设（权重层面，待 C 因果验证）**：所有 head 的 logits 贡献中，绝大多数（≥98%）对角（加法）模式能量集中在 key frequencies 上；注意力从 "=" 到 a、b 接近 0.50/0.50（1 层无 LayerNorm 模型主要以近均匀权重混合 a、b）。MLP 中几乎所有 neuron 的 `W_L` 谱 argmax 落在 key frequencies，但振幅长尾；显著 neuron（振幅 ≥ 10% max）在 seed0/1/2 分别有 185/154/209 个，高振幅 neuron 的 `W_L` 与激活频率一致。候选 head / neuron 列表与证据见各 run 的 `results/{run_id}/circuit_hypotheses.json`。

![seed0 Fourier spectra](figures/modadd_p113_seed0/fourier_spectrum.png)
![seed0 progress measures](figures/modadd_p113_seed0/progress_measures.png)
![seed0 circuit hypothesis](figures/modadd_p113_seed0/circuit_diagram.png)

复现命令见 [docs/B_实现与运行.md](docs/B_实现与运行.md)；C 的 `scripts/run_causal.py` 已读取全部 run 的 `key_frequencies.json` / `circuit_hypotheses.json`，真实因果结果见下一节。

## 当前结果：模加法因果验证（C）

C 使用 A 的 10 个最终 checkpoint、B 的 `key_frequencies.json` / `circuit_hypotheses.json` / `neuron_frequency.csv`，在 CPU 上运行 `scripts/run_causal.py`。每个 run 的详细输出在 `results/{run_id}/causal/`，10-run 汇总见 [results/causal_summary.md](results/causal_summary.md) 与 [results/causal_summary.csv](results/causal_summary.csv)。

| run | test acc | Fourier restricted acc | Fourier excluded acc | attention loss Δ | MLP loss Δ | significant neuron-group loss Δ | patch attn_out last acc effect |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `modadd_p113_seed0` | 1.0000 | 1.0000 | 0.0148 | 25.62 | 4.72 | 4.70 | 1.000 |
| `modadd_p113_seed1` | 1.0000 | 1.0000 | 0.0088 | 4.82 | 4.67 | 4.29 | 1.000 |
| `modadd_p113_seed2` | 1.0000 | 1.0000 | 0.0096 | 8.49 | 4.66 | 3.56 | 1.000 |
| `modadd_p113_df50_seed0` | 1.0000 | 1.0000 | 0.0092 | 4.83 | 4.59 | 6.63 | 1.000 |
| `modadd_p113_df20_seed0` | 0.0135 | 0.1133 | 0.0034 | −26.85 | −25.26 | −20.71 | −0.004 |
| `modadd_p113_wd0p1_seed0` | 0.9737 | 0.9909 | 0.0078 | 4.72 | 5.67 | 9.48 | 0.984 |
| `modadd_p113_wd5_seed0` | 1.0000 | 1.0000 | 0.0054 | 5.64 | 4.67 | 3.71 | 1.000 |
| `modadd_p113_shuffled_seed0` | 0.0102 | 0.0086 | 0.0098 | −27.41 | −21.50 | −21.32 | −0.012 |
| `modadd_p53_wd5_seed0` | 1.0000 | 1.0000 | 0.0259 | 27.38 | 3.32 | 3.32 | 1.000 |
| `modadd_p31_smoke` | 0.6445 | 1.0000 | 0.0146 | 2.59 | 1.72 | 3.79 | 0.629 |

**要点**：

- **Fourier 因果性**：收敛 run（baseline 3 seeds、df50、wd5、p53）只保留 key frequencies 的 restricted logits 就达到 test acc 1.000；去掉 key frequencies 的 excluded 准确率降到约 `1/p`。df20 与 shuffled 的 restricted 也只有 `0.113 / 0.009`，说明它们没有学出 key-frequency 算法。
- **组件消融**：baseline 3 seeds 的 4 个 head 单独消融都会使 loss 上升；全部 attention / MLP 消融显著损害性能。显著 neuron 组（`wl_amplitude ≥ 10% max`，185/154/209 个）消融后 loss 增加 `4.70 / 4.29 / 3.56`，matched-size random neuron group 对照为 `0.00 / 0.00 / 0.00`；单个 neuron 效应很小（最大约 `0.004`），说明存在冗余/成组效应。
- **Activation patching**：在 baseline 上，把 corrupt 输入的 `attn_out` 或 `mlp_act` 在 `=` 位置替换回 clean 激活后，accuracy 从 `0` 恢复到 `1.000`。`h0 all` 也能恢复，但那是直接恢复输入 embedding 的平凡操作，不作为电路证据。
- **因素对比**：df50 / wd5 的 key-frequency 电路强；wd0.1 处于中间（restricted `0.991` > total `0.974`，component/group 消融均有明显影响）；df20 与 shuffled 没有 key-frequency 结构；p31 smoke 的 restricted 为 `1.0` 但 total 仅 `0.6445`，只作代码路径验证。
- **注意**：失败 run 的组件消融 loss Δ 为负，是因为 baseline loss 本身已经很大，不能解释为“消融有益”。B 的权重层面 head 排序与 C 的消融排序不完全一致（如 seed0：B `[3,1,2,0]` vs C `[3,2,0,1]`），因此以消融/patching 为准，B 的排序作为假设。

结果文件：[results/causal_summary.md](results/causal_summary.md)（完整 10-run 表）、[results/causal_summary.csv](results/causal_summary.csv)；汇总脚本：[scripts/summarize_causal.py](scripts/summarize_causal.py)；运行说明见 [docs/C_实现与运行.md](docs/C_实现与运行.md)。

## 当前结果：LLM induction 迁移（初步）

C 分支目前跑通了 GPT-2 small（`gpt2`，revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`）的 3-seed 最小迁移：每个 seed 32 条重复随机 token 序列，`half_length=32`。

- baseline induction loss：`0.341485 ± 0.057242`；
- 平均 induction score 最高的 heads：`(5,5)=0.9258±0.0021`、`(7,10)=0.9050±0.0040`、`(6,9)=0.9030±0.0065`、`(5,1)=0.8981±0.0109`、`(7,2)=0.8170±0.0023`；
- head 消融后平均 loss 增加：`(5,1)=+0.484`、`(5,5)=+0.244`、`(6,9)=+0.058`、`(7,2)=+0.021`、`(7,10)=-0.042`；
- 随机 head 对照（9 次）平均 loss 增加 `+0.074 ± 0.159`。

结果文件：[seeds_summary.md](results/llm_induction/gpt2/seeds_summary.md)、[seeds_summary.json](results/llm_induction/gpt2/seeds_summary.json)、[summary.md](results/llm_induction/gpt2/summary.md)。

![GPT-2 induction score heatmap](results/llm_induction/gpt2/heatmap.png)

**解释边界**：这是单任务、每个 seed 32 条序列的最小迁移验证，不是完整电路结论。`(5,1)` 和 `(5,5)` 的消融效应较稳定；`(7,10)` 的 attention score 很高但消融后 loss 反而下降；随机 head 的方差也较大。因此报告时需要同时给出随机对照和方差，不能仅凭 attention score 下因果结论。真实模加法因果结果见上一节。

## 许可证与引用声明

- **本仓库代码**：MIT License，见 [LICENSE](LICENSE)。
- **模加法模型、训练与分析代码**：由本组三人独立实现；方法复现自 Nanda et al. (2023) 的模加法 Grokking 电路分析（见 [参考资料](#参考资料)），未直接拷贝第三方实现代码。
- **开源依赖**（均为仓库依赖，不随仓库分发）：PyTorch（BSD-3-Clause）、NumPy（BSD-3-Clause）、Matplotlib（Matplotlib License）、HuggingFace Transformers（Apache-2.0）、pytest（MIT）。版本范围见 [requirements.txt](requirements.txt)。
- **预训练模型**：GPT-2 small（`gpt2`，OpenAI），通过 HuggingFace 模型仓库加载，固定 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`；仅用于推理与 head 消融，不训练语言模型，模型权重不随仓库分发。来源与许可条款以 HuggingFace 模型卡（`openai-community/gpt2`）为准。
- 本项目未使用 Pythia-70M（作为可选扩展未做）。

## 参考资料

- Power et al. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*. [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
- Nanda et al. (2023). *Progress Measures for Grokking via Mechanistic Interpretability*. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
- Olsson et al. (2022). *In-context Learning and Induction Heads*. [arXiv:2209.11895](https://arxiv.org/abs/2209.11895)
- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits*. [Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
