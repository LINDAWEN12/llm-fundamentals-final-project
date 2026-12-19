# 从记忆到算法：Transformer 的 Grokking 电路与 LLM 可解释性

2026 大模型技术基础课程大作业 · 选题阶段仓库

> 当前状态：选题预提案、分工方案与接口契约草案已完成；C 的因果 / LLM 工具与测试已在 `feat/causal-llm` 分支实现，并已跑通 GPT-2 small 的最小 induction head 迁移；A/B 的模型与分析接口及模加法真实因果结果待接入。

## 组成员与分工

> 组队完成后请在本节补充真实姓名、学号与负责模块；最终提交前必须填写完整。

| 姓名 | 学号 | 负责模块 |
| --- | --- | --- |
| 待填写 | 待填写 | 训练/实验管线、checkpoint、因素实验、集成（A） |
| 待填写 | 待填写 | Fourier/progress measures、电路定位、可视化（B） |
| 待填写 | 待填写 | 消融/patching、因果验证、LLM 迁移（C） |

> 详细任务、交付物与 gate 见 [三人分工与任务清单](docs/三人分工与任务清单.md)；工程、文档与复现由三人共同承担，A 负责最终集成。姓名与学号在组内确认后填写。

## 项目简介

本项目研究 Transformer 在小型算法任务上的机制可解释性。以模加法任务上的 Grokking 为可控实验平台，复现 Nanda et al. (2023) 的电路分析，使用 Fourier 特征、progress measures、activation patching 与消融实验，研究模型从记忆到算法的训练动态；并比较数据比例、weight decay 与随机种子对电路形成的影响。最后在 GPT-2 small / Pythia-70M 上做一个 induction head 的小型迁移验证。

**说明：** 本项目不是实现 Agent 或某个具体的 LLM 组件，而是复现并扩展一套 Transformer 机制可解释性方法。Grokking 是可控实验平台，项目的目标是把方法迁移到小型语言模型的可解释性分析。

## 当前文档

- [选题说明](docs/选题说明_Transformer机制可解释性.docx)
- [课程大作业说明](docs/2026大模型技术基础课程大作业.docx)
- [三人分工与任务清单（A/B/C）](docs/三人分工与任务清单.md)（分工草案，待组内确认）
- [接口契约（A ↔ B ↔ C）](docs/接口契约.md)（v0.1 草案，待 A/B/C 确认）
- [C 的实现与运行说明](docs/C_实现与运行.md)（因果验证 + LLM 迁移）
- [审查意见与待组内确认事项](docs/审查意见与待确认事项.md)（供组内讨论，不是最终实验报告）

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

## 实验配置与待组内确认事项

> 详细审查记录见 [审查意见与待确认事项](docs/审查意见与待确认事项.md)。以下为现行建议，最终配置以组内讨论与助教反馈为准。

- **主实验规模**：建议以 Nanda 的主配置 `P=113` 为基线；论文附录 C.2.2 报告 `P=53` 在原始 `weight_decay=1` 下不泛化，需要把 `weight_decay` 提高到约 `5` 才出现 Grokking；`P=31` 论文未报告结果，只适合做 smoke test，不宜作为主结果。
- **模型实现**：1 层 ReLU Transformer，`d_model=128`、4 个 attention head、MLP 512；无 LayerNorm，embed/unembed 不共享，使用 learned positional embeddings；输入为 `a b =`，在 `=` 位置预测 `(a+b) mod p`。
- **算力**：审查时在本机做的快速计时约为 90 ms/epoch，按 40k epoch 推算约 1 小时/次；T4 仍可加速，但不应成为启动代码的前提。55.13 元云券是否可用于 GPU、单价与附加费用需先确认。
- **范围**：先保证 MVP（Grokking 基线、Fourier/progress measures、至少一个因果结论）；因素研究与 LLM 迁移按时间和算力决定，冲高项后置。
- **接口契约**：A/B/C 之间的模型、checkpoint、split、key frequencies 与结果字段见 [接口契约](docs/接口契约.md)（草案，待确认）。写代码前先确认契约，避免联调时字段或语义不一致。

## 预期成果

- 可复现的训练与分析代码；
- Fourier 谱、progress measures、因果消融与 LLM 迁移验证结果；
- 公开 GitHub 仓库、完整 README 与最终报告。

> 以上为完整目标；实际执行范围按组内 gate 与算力情况收缩，MVP 与降级顺序见审查记录。

## 当前进度

- [x] 选题说明与初步研究设计
- [x] 三人分工方案与项目计划文档整理（待组内确认）
- [x] A/B/C 接口契约草案（待组内确认）
- [ ] 组内确认分工、接口、实验配置与助教确认选题
- [x] C：因果消融 / activation patching 工具与测试（`feat/causal-llm`）
- [x] C：LLM induction 检测 / head 消融工具与测试
- [ ] C：真实模加法因果结果（等 A 的 checkpoint + B 的 key frequencies）
- [x] C：GPT-2 small induction head 最小结果（3 seeds，32×32；见 [results/llm_induction/gpt2/](results/llm_induction/gpt2/)）
- [ ] C：LLM 迁移扩展（Pythia / 更大样本 / 报告）
- [ ] 本地代码与小测试（A/B 模块）
- [ ] 训练基线复现
- [ ] 电路发现与因果验证（真实结果）
- [ ] LLM 迁移验证扩展（Pythia / 更大样本 / 报告）
- [ ] 最终报告与仓库整理

代码、实验配置与运行命令将在组内确认后补充；最终 README 将按课程要求补齐选题背景、系统设计、环境依赖、运行命令、实验结果与参考资料。

## 当前结果：LLM induction 迁移（初步）

C 分支目前跑通了 GPT-2 small（`gpt2`，revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`）的 3-seed 最小迁移：每个 seed 32 条重复随机 token 序列，`half_length=32`。

- baseline induction loss：`0.341485 ± 0.057242`；
- 平均 induction score 最高的 heads：`(5,5)=0.9258±0.0021`、`(7,10)=0.9050±0.0040`、`(6,9)=0.9030±0.0065`、`(5,1)=0.8981±0.0109`、`(7,2)=0.8170±0.0023`；
- head 消融后平均 loss 增加：`(5,1)=+0.484`、`(5,5)=+0.244`、`(6,9)=+0.058`、`(7,2)=+0.021`、`(7,10)=-0.042`；
- 随机 head 对照（9 次）平均 loss 增加 `+0.074 ± 0.159`。

结果文件：[seeds_summary.md](results/llm_induction/gpt2/seeds_summary.md)、[seeds_summary.json](results/llm_induction/gpt2/seeds_summary.json)、[summary.md](results/llm_induction/gpt2/summary.md)。

![GPT-2 induction score heatmap](results/llm_induction/gpt2/heatmap.png)

**解释边界**：这是单任务、每个 seed 32 条序列的最小迁移验证，不是完整电路结论。`(5,1)` 和 `(5,5)` 的消融效应较稳定；`(7,10)` 的 attention score 很高但消融后 loss 反而下降；随机 head 的方差也较大。因此报告时需要同时给出随机对照和方差，不能仅凭 attention score 下因果结论。真实模加法因果结果仍待 A 的 checkpoint 与 B 的 key frequencies 接入。

## 参考资料

- Power et al. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*. [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
- Nanda et al. (2023). *Progress Measures for Grokking via Mechanistic Interpretability*. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
- Olsson et al. (2022). *In-context Learning and Induction Heads*. [arXiv:2209.11895](https://arxiv.org/abs/2209.11895)
- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits*. [Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
