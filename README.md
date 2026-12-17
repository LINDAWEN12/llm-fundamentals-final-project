# 从记忆到算法：Transformer 的 Grokking 电路与 LLM 可解释性

2026 大模型技术基础课程大作业 · 选题阶段仓库

> 当前状态：选题预提案已完成，等待助教确认。确认后将补充代码、实验与结果。

## 组成员与分工

> 组队完成后请在本节补充真实姓名、学号与负责模块；最终提交前必须填写完整。

| 姓名 | 学号 | 负责模块 |
| --- | --- | --- |
| 待填写 | 待填写 | 训练与实验管理 |
| 待填写 | 待填写 | 机制分析与可视化 |
| 待填写 | 待填写 | 因果验证与 LLM 迁移 |
| 待填写 | 待填写 | 工程、文档与复现 |

## 项目简介

本项目研究 Transformer 在小型算法任务上的机制可解释性。以模加法任务上的 Grokking 为可控实验平台，复现 Nanda et al. (2023) 的电路分析，使用 Fourier 特征、progress measures、activation patching 与消融实验，研究模型从记忆到算法的训练动态；并比较数据比例、weight decay 与随机种子对电路形成的影响。最后在 GPT-2 small / Pythia-70M 上做一个 induction head 的小型迁移验证。

**说明：** 本项目不是实现 Agent 或某个具体的 LLM 组件，而是复现并扩展一套 Transformer 机制可解释性方法。Grokking 是可控实验平台，项目的目标是把方法迁移到小型语言模型的可解释性分析。

## 当前文档

- [选题说明](docs/选题说明_Transformer机制可解释性.docx)
- [课程大作业说明](docs/2026大模型技术基础课程大作业.docx)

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

## 预期成果

- 可复现的训练与分析代码；
- Fourier 谱、progress measures、因果消融与 LLM 迁移验证结果；
- 公开 GitHub 仓库、完整 README 与最终报告。

## 当前进度

- [x] 选题说明与初步研究设计
- [ ] 助教确认选题方向
- [ ] 训练基线复现
- [ ] 电路发现与因果验证
- [ ] LLM 迁移验证
- [ ] 最终报告与仓库整理

代码、实验配置与运行命令将随实验进展持续补充；最终 README 将按课程要求补齐选题背景、系统设计、环境依赖、运行命令、实验结果与参考资料。

## 参考资料

- Power et al. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*. [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
- Nanda et al. (2023). *Progress Measures for Grokking via Mechanistic Interpretability*. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
- Olsson et al. (2022). *In-context Learning and Induction Heads*. [arXiv:2209.11895](https://arxiv.org/abs/2209.11895)
- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits*. [Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
