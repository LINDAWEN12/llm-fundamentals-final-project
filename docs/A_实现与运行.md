# A 的实现与运行说明（训练管线 / 实验管理）

> 日期：2026-12-19（2026-12-20 补充验收记录与已知问题）  
> 分支：`feat/training`  
> 相关文档：[接口契约](接口契约.md) · [三人分工与任务清单](三人分工与任务清单.md) · [README](../README.md)

## 1. 已实现内容

### 1.1 模型（`src/model.py`）

- `ModAddConfig`：`p, d_model, n_heads, d_mlp, seq_len, attention_scale`，默认即 `P=113 / 128 / 4 / 512`；
- `ModAddTransformer`：1 层 ReLU Transformer，无 LayerNorm，embed / unembed 不共享，learned positional embeddings，所有 Linear 层 `bias=False`，`P=113` 默认配置参数量 **226,048**；
- `state_dict` 键名与形状严格按接口契约（`tok_emb / pos_emb / qkv / attn_out / mlp_in / mlp_out / unembed`）；
- `forward(tokens, return_cache=False, interventions=None)`：返回 `=` 位置 logits `(B, p)`；cache 含 `h0, attn_weights, head_outputs, attn_out, h_attn, mlp_pre, mlp_act, mlp_out, h_final, logits`；支持契约规定的全部 `interventions` 站点；
- `load_model_from_checkpoint(checkpoint_path, device="cpu")`：返回 `(model, checkpoint)`，加载后处于 eval 模式；checkpoint 为 `weights_only=True` 兼容的纯基础类型 + tensor。

### 1.2 数据（`src/data.py`）

- `build_all_pairs(p)`：按 `a` 外层、`b` 内层的 row-major 顺序生成 `p^2` 对，输入 `[a, b, p]`，标签 `(a+b) mod p`；
- `make_split(p, train_fraction, seed)`：用 `torch.Generator().manual_seed(seed)` 做 `randperm`，`n_train = int(p^2 * train_fraction)`；主配置 `train_fraction=0.3`；
- `save_split` / `load_split`：保存 `results/{run_id}/split.npz`，字段 `train_idx, test_idx`（int64）；
- `apply_label_mode`：`clean`（正常标签）、`shuffled`（确定性置换全部标签，保持标签分布，作为随机标签对照）、`random`。

### 1.3 训练（`src/train.py`）

- full-batch AdamW，默认 `lr=1e-3`、`weight_decay=1`、40,000 epoch（论文主配置）；
- `metrics.csv` 每 100 epoch 记录一次（含 epoch 0 与最终 epoch）：`epoch, train_loss, train_acc, test_loss, test_acc, grad_norm, weight_l2, elapsed_sec`；
- checkpoint 每 1,000 epoch 保存一次，并保存 `step_000000.pt` 与最终 step：`checkpoints/{run_id}/step_{epoch:06d}.pt`；
- checkpoint 字段：`epoch, p, model_config, train_config, model_state_dict`（不含自定义类；不保存 optimizer 状态以减小体积，C 不需要）；
- 另保存 `results/{run_id}/config.json`（完整超参与样本数）与 `results/{run_id}/run_summary.json`；
- 训练前后固定 `random / numpy / torch / cuda` 种子；同 seed、同配置可完全复现。

### 1.4 脚本与配置

```text
configs/p113_baseline.json     # 主实验：P=113, 30% 数据, wd=1, 40k epoch
configs/p53_wd5.json           # 降级配置：P=53 必须配 wd=5
configs/p31_smoke.json         # 仅代码路径 smoke test，不作主结果
scripts/train_modadd.py        # 单次训练入口（config + CLI 覆盖）
scripts/run_experiments.py     # 实验矩阵：smoke / baseline seeds / factors / extra
scripts/plot_metrics.py        # 画 train/test accuracy & loss 曲线到 figures/{run_id}/metrics.png
scripts/summarize_runs.py      # 汇总所有 run 到 results/experiment_summary.{csv,md}
```

## 2. 测试

```powershell
cd "D:\LLM\大作业\llm-fundamentals-final-project-main\llm-fundamentals-final-project-main"
python -m pytest -q
```

A 新增测试：

- `tests/test_model.py`：配置校验、`state_dict` 键名/形状/参数量、forward 与 cache 形状、因果 mask、残差结构、各 `interventions` 站点生效且写入 cache、checkpoint 读写与 `weights_only=True` 加载；
- `tests/test_data.py`：row-major 顺序、split 不重叠/全覆盖/可复现、`split.npz` 字段、三种 `label_mode`；
- `tests/test_train.py`：训练输出文件与字段、checkpoint 命名与字段、metrics 数值有限、同 seed 确定性、CLI 参数覆盖。

## 3. 运行命令

```powershell
# 单次训练
python scripts/train_modadd.py --config configs/p113_baseline.json --run-id modadd_p113_seed0 --seed 0 --device cuda

# 整套实验（已完成 run 自动跳过；--force 重跑）
python scripts/run_experiments.py --suite all --device cuda

# 只跑某一类：smoke / baseline / factors / extra
python scripts/run_experiments.py --suite baseline --device cuda

# 画曲线与汇总表
python scripts/plot_metrics.py --run-id modadd_p113_seed0 --run-id modadd_p113_seed1 --run-id modadd_p113_seed2
python scripts/summarize_runs.py
```

`--device` 支持 `cpu / cuda / auto`；本机有 CUDA 时 `auto` 自动使用 GPU。

## 4. 实验矩阵

| suite | run_id | 配置 |
| --- | --- | --- |
| smoke | `modadd_p31_smoke` | P=31，3000 epoch，仅验证代码路径 |
| baseline | `modadd_p113_seed0/1/2` | P=113，30% 数据，wd=1，40k epoch，seed 0/1/2 |
| factors | `modadd_p113_df20_seed0` / `modadd_p113_df50_seed0` | 数据比例 0.2 / 0.5（其余同 baseline，seed 0） |
| factors | `modadd_p113_wd0p1_seed0` / `modadd_p113_wd5_seed0` | weight decay 0.1 / 5.0（其余同 baseline，seed 0） |
| extra | `modadd_p113_shuffled_seed0` | 打乱标签对照（label_mode=shuffled，seed 0） |
| extra | `modadd_p53_wd5_seed0` | 降级配置验证：P=53，wd=5 |

> 因素实验固定 seed 0 做小网格，不做全交叉；主配置 P=113 三个 seed 见 baseline。

## 5. 结果

运行环境：RTX 4070 Laptop GPU（8GB），torch 2.7.1+cu126；单次 40k epoch 训练约 7 分钟（metrics 每 100 epoch、checkpoint 每 1,000 epoch）。

汇总表（自动生成：`results/experiment_summary.md` / `results/experiment_summary.csv`；曲线图：`figures/{run_id}/metrics.png`）：

| 实验 | run_id | P | 数据比例 | wd | seed | 最终 train acc | 最终 test acc | 最终 test loss | Grokking epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | `modadd_p113_seed0` | 113 | 0.3 | 1.0 | 0 | 1.0000 | 1.0000 | 0.0001 | 3900 |
| baseline | `modadd_p113_seed1` | 113 | 0.3 | 1.0 | 1 | 1.0000 | 1.0000 | 0.0002 | 3100 |
| baseline | `modadd_p113_seed2` | 113 | 0.3 | 1.0 | 2 | 1.0000 | 1.0000 | 0.0036 | 8300 |
| 数据比例 | `modadd_p113_df20_seed0` | 113 | 0.2 | 1.0 | 0 | 1.0000 | 0.0135 | 32.0927 | —（40k 内未泛化） |
| 数据比例 | `modadd_p113_df50_seed0` | 113 | 0.5 | 1.0 | 0 | 1.0000 | 1.0000 | 0.0001 | 800 |
| weight decay | `modadd_p113_wd0p1_seed0` | 113 | 0.3 | 0.1 | 0 | 1.0000 | 0.9737 | 0.1656 | 37800 |
| weight decay | `modadd_p113_wd5_seed0` | 113 | 0.3 | 5.0 | 0 | 1.0000 | 1.0000 | 0.0514 | 700 |
| 打乱标签对照 | `modadd_p113_shuffled_seed0` | 113 | 0.3 | 1.0 | 0 | 1.0000 | 0.0088 | 33.0556 | —（≈随机 1/113） |
| 降级验证 | `modadd_p53_wd5_seed0` | 53 | 0.3 | 5.0 | 0 | 1.0000 | 1.0000 | 0.0001 | 1400 |
| smoke | `modadd_p31_smoke` | 31 | 0.5 | 1.0 | 0 | 1.0000 | 0.6445 | 1.9955 | —（仅 3000 epoch，只验证代码路径） |

> 定义：`Grokking epoch` = 第一个满足 `train_acc ≥ 0.9 且 test_acc ≥ 0.9` 的已记录 epoch（每 100 epoch 记录一次）；`—` 表示 40,000 epoch 内未达到。smoke 的 P=31/3000 epoch 仅用于验证训练管线，不作主结果。

观察（基线复现与因素对比）：

1. **基线复现**：P=113、30% 数据、wd=1 的 3 个 seed 全部出现 Grokking（最终 train/test acc = 1.0）；Grokking 发生在约 3k–8k epoch，晚于 memorization（约 100–300 epoch train acc 就到 1.0）；曲线形状与论文一致（test loss 先升后骤降）。
2. **weight decay**：wd=5 时 Grokking 提前到约 700 epoch；wd=0.1 时大幅推迟，到 37.8k epoch 才达到 0.9，40k 结束时 test acc 0.9737 尚未完全泛化。与“weight decay 促进泛化电路形成”的预期一致。
3. **数据比例**：50% 数据显著加速 Grokking（约 800 epoch）；20% 数据在 40k 内未泛化（test acc 0.0135，负结果）。
4. **打乱标签对照**：train acc 到 1.0 但 test acc 0.0088 ≈ 1/113，说明 Grokking 依赖真实的 `a+b mod p` 标签结构。
5. **降级配置**：P=53 在 wd=5 下正常 Grokking（约 1400 epoch），验证了审查文档中的降级方案。

## 6. 交付物清单

```text
src/model.py, src/data.py, src/train.py
configs/p113_baseline.json, configs/p53_wd5.json, configs/p31_smoke.json
scripts/train_modadd.py, scripts/run_experiments.py, scripts/plot_metrics.py, scripts/summarize_runs.py
tests/test_model.py, tests/test_data.py, tests/test_train.py
results/{run_id}/metrics.csv, split.npz, config.json, run_summary.json
results/experiment_summary.md, results/experiment_summary.csv
figures/{run_id}/metrics.png
```

仓库仅跟踪每个 run 的最终 checkpoint：`checkpoints/{run_id}/step_040000.pt`（smoke 为 `step_003000.pt`）。每 1,000 epoch 保存的中间 step（`step_000000.pt` 到 `step_039000.pt`）仅本地保留、不入 git（被 `.gitignore` 排除），重新训练即可生成。

## 7. 给 B / C 的交接说明

- 模型：`from src.model import ModAddTransformer, ModAddConfig, load_model_from_checkpoint`；
- checkpoint：`checkpoints/{run_id}/step_{epoch:06d}.pt`，加载方式 `load_model_from_checkpoint(path, device)`；
- split：`results/{run_id}/split.npz`；
- shuffled-label 对照 checkpoint：`checkpoints/modadd_p113_shuffled_seed0/step_040000.pt`（对应 `results/modadd_p113_shuffled_seed0/split.npz`），可用于 C 的 shuffled-label 对照；
- 因果验证示例：

```powershell
python scripts/run_causal.py `
  --checkpoint "checkpoints/modadd_p113_seed0/step_040000.pt" `
  --run-id modadd_p113_seed0 `
  --model-module src.model `
  --device cuda
```

- B 的 Fourier 工具可直接从 `load_model_from_checkpoint` 得到的 `model` 上取 `model.tok_emb.weight`、`model.unembed.weight`、`model.mlp_out.weight` 等权重（契约 §1.1）。

## 8. 验收与联调记录（2026-12-20）

- `python -m pytest -q`：**48 passed**（C 原有测试 23 个 + A 新增 25 个）。
- 用 A 的 checkpoint 实际运行 C 的因果脚本：

```powershell
python scripts/run_causal.py `
  --checkpoint checkpoints/modadd_p113_seed0/step_040000.pt `
  --run-id modadd_p113_seed0 `
  --model-module src.model `
  --device cuda `
  --output-dir results/smoke_causal_p113 `
  --max-patching-samples 64
```

  输出 `ablation.csv / controls.csv / patching.csv / summary.json`（ablation 1036 行，baseline test acc 1.0000）；因缺少 B 的 `key_frequencies.json` 打印 warning 并跳过 Fourier 行。该目录属于 `.gitignore` 的 `results/smoke*/` 联调产物，不作为正式因果结论。
- 契约自检（`checkpoints/modadd_p113_seed0/step_040000.pt`）：参数量 226,048；`state_dict` 7 个键与契约一致；`forward` 返回 `(B, 113)`；cache 10 个键及形状符合 §1.2；10 个 interventions 站点均生效且 cache 保存干预后的张量（head 消融在 `head_outputs`、neuron 消融在 `mlp_act` 语义正确）；clean→clean patching 恒等由测试覆盖。
- 每个 run 的 `results/{run_id}/` 均含 `metrics.csv`（完整 run 401 行，smoke 61 行）、`split.npz`（train/test 不重叠、覆盖全部 p²）、`config.json`、`run_summary.json`；checkpoint 每完整 run 41 个（`step_000000.pt` … `step_040000.pt`，smoke 7 个）；`experiment_summary.{csv,md}` 与各 run 最终 metrics 一致。

## 9. 已知问题与未解决事项

- **Grokking 时机与论文存在差异**：baseline 3 个 seed 的 Grokking epoch 约 3.1k–8.3k，早于论文图示的约 10k，且 seed 间方差较大；可能与初始化细节有关。不影响“3 个 seed 全部复现 Grokking”的主结论，报告中应如实注明。
- **因素实验只跑了 seed 0**：数据比例、weight decay 各点是单 seed 点估计，未做多 seed 方差；`df20` 只训练到 40k，未确认更长训练是否最终泛化（当前作为负结果报告）；`wd0.1` 40k 结束时 test acc 0.9737，未完全达到 1.0。
- **B / C 已接入（2026-12-21 更新）**：B 的 `analysis/fourier.py`、全部 run 的 `key_frequencies.json` / `circuit_hypotheses.json` 已提供，C 的 `run_causal.py` 已在 10 个 run 上完成真实因果实验并写入 `results/{run_id}/causal/`；汇总见 [results/causal_summary.md](../results/causal_summary.md)，整体结论见 [最终报告](最终报告.md)。
- **shuffled-label 对照 checkpoint 已入 git**：`checkpoints/modadd_p113_shuffled_seed0/step_040000.pt`，C 可直接用它做随机标签对照。
- **checkpoint 不保存 `optimizer_state_dict`**：契约中该项为可选；当前不支持从 checkpoint 恢复训练，如需续训需补充保存。
- **CPU 路径未重新计时**：代码支持 `--device cpu`，但本次完整 40k 实验均在 RTX 4070 上完成；CPU 耗时会明显更长（审查记录估算约 1 小时/次）。
- **远端提交方式**：A 的代码交付通过 fork（`dhb-1/llm-fundamentals-final-project`）的 `feat/training` 分支 PR #2 合并进上游 `LINDAWEN12/llm-fundamentals-final-project` 的 `main`；checkpoint 提交（重写历史后为 `ba13e24`）随后直接合并进上游 `main`。README 中 A（段涵博 / 241250094）、B（朱俊亦 / 241250042）、C（林天问 / 241250034）的姓名/学号已填写，组内确认清单未勾选。
- `results/smoke_causal/` 与 `results/smoke_causal_p113/` 为 C 脚本的联调产物（被 `.gitignore` 的 `results/smoke*/` 排除，不在交付 zip 中）。
