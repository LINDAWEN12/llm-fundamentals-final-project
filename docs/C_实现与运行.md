# C 的实现与运行说明（因果验证 + LLM 迁移）

> 日期：2026-12-19  
> 分支：`feat/causal-llm`  
> 相关文档：[接口契约](接口契约.md) · [三人分工与任务清单](三人分工与任务清单.md) · [README](../README.md)

## 1. 已实现内容

### 1.1 模加法因果验证

代码：[analysis/patching.py](../analysis/patching.py)

- 组件消融：全部 head、全部 MLP neuron、attention 整体、MLP 整体；B 的 neuron group（top candidates / frequency groups / significant amplitude group）与 matched-size random group 对照；
- head 消融在 `head_outputs`（输出投影前）按 head 置零，避免把投影后的混合维度误当成 head；
- neuron 消融在 `mlp_act`（ReLU 后）按 neuron 置零；
- activation patching：clean / corrupt 输入，在 `h0`、`attn_out`、`h_attn`、`mlp_act`、`mlp_out`、`h_final` 以及单个 head 的 `head_outputs` 上替换激活；
- Fourier 空间因果消融：在 logits 的 2D Fourier 空间保留/去掉 B 提供的 key frequencies（restricted / excluded）；
- 对照：随机 head、随机 neuron；随机标签模型对照需要 A 额外提供 shuffled-label checkpoint；
- 输出：`ablation.csv`、`controls.csv`、`patching.csv`、`summary.json`。

### 1.2 LLM induction 迁移

代码：[analysis/induction.py](../analysis/induction.py)

- GPT-2 small / Pythia-70M（GPT-2 为主要目标）加载；强制 eager attention 以取得 attention 权重；
- 重复随机 token 序列（第一半不放回采样，第二半复制）；
- induction score、previous-token score、induction loss；
- head 消融：在 attention 输出投影前按 head 置零；与随机 head 对照；
- 输出：`induction.json`、`ablation.csv`、`heatmap.png`、`summary.md`；
- 支持 `tiny-gpt2`（随机初始化的 2 层 GPT-2）用于无网络代码测试，不代表真实结果。

## 2. 测试

```powershell
cd "D:\大三上\大模型基础\bigProject\llm-fundamentals-final-project"
python -m pytest -q
```

当前测试覆盖：

- 契约 mock 模型的 forward / cache / interventions；
- head / neuron / component 消融；
- clean→clean activation patching 恒等性；
- `attn_out` 在 “=” 位置把 clean 激活 patch 进 corrupt 输入后可精确恢复 clean logits；
- Fourier mask 的重构性质与 restricted/excluded；
- GPT-2 风格 tiny 模型的 induction score、loss、head 消融、hook 清理；
- 两个 CLI 的端到端输出文件与字段。

## 3. 因果实验命令

前置条件（来自 A/B）：

```text
src/model.py                       # A：ModAddTransformer 与 load_model_from_checkpoint
checkpoints/{run_id}/step_{epoch:06d}.pt
results/{run_id}/split.npz
results/{run_id}/key_frequencies.json   # B；没有时 Fourier 行会跳过
```

运行：

```powershell
python scripts/run_causal.py `
  --checkpoint "checkpoints/{run_id}/step_040000.pt" `
  --run-id "{run_id}" `
  --model-module src.model
```

可选参数：

- `--split`：默认 `results/{run_id}/split.npz`；
- `--key-frequencies`：默认 `results/{run_id}/key_frequencies.json`；
- `--circuit-hypotheses`：默认 `results/{run_id}/circuit_hypotheses.json`；
- `--neuron-frequency`：默认 `results/{run_id}/neuron_frequency.csv`；
- `--skip-group-ablation`：跳过 B 的 neuron group 消融；
- `--output-dir`：默认 `results/{run_id}/causal`；
- `--max-eval-samples`：评估子集，调试时用；
- `--max-patching-samples`：activation patching 的样本数；
- `--neuron-indices`：`all` 或逗号分隔的 neuron index；
- `--offset`：corrupt 时给 `b` 加的偏移。

输出含义：

- ablation 的 `delta = ablated - baseline`。loss 正值表示性能变差，accuracy 负值表示下降；
- patching 的 loss effect = `corrupt - patched`、accuracy effect = `patched - corrupt`；两者正值都表示向 clean 恢复；
- `summary.json` 里记录 checkpoint、key frequencies、评估集、随机对照、neuron group 和定义。

### 3.1 真实运行结果（10 个 run）

- 已完成 A 的 10 个 run（3 个 baseline seed、df20/df50、wd0.1/wd5、shuffled、p53、p31 smoke）的真实因果运行；每个 run 的结果在 `results/{run_id}/causal/`。
- 汇总表：[results/causal_summary.md](../results/causal_summary.md) 与 [results/causal_summary.csv](../results/causal_summary.csv)；重新生成汇总：`python scripts/summarize_causal.py`。
- **Fourier**：baseline 3 seeds / df50 / wd5 / p53 的 restricted test acc 都是 `1.000`，excluded 降到 `0.005–0.026`（≈1/p）；df20 与 shuffled 的 restricted 只有 `0.113 / 0.009`。这说明保留 key frequencies 足以恢复泛化、去掉它们则回到随机水平。
- **组件消融**：baseline 3 seeds 的 4 个 head 单独消融都会提高 loss；全部 attention / MLP 消融显著损害性能。显著 neuron 组（`wl_amplitude ≥ 10% max`，185/154/209 个）消融后 loss 增加 `4.70 / 4.29 / 3.56`，而 matched-size random neuron group 对照分别为 `0.00 / 0.00 / 0.00`；单个 neuron 效应很小（最大约 `0.004`），说明存在冗余/成组效应。
- **Activation patching**：在 baseline 上，把 corrupt 输入的 `attn_out` 或 `mlp_act` 在 `=` 位置替换回 clean 激活后，accuracy 从 `0` 恢复到 `1.000`（baseline 3 seeds 均如此）。`h0 all` 也能恢复，但那是直接恢复输入 embedding 的平凡操作，不作为电路证据。
- **因素对比**：df50/wd5 的 key 频率电路强；wd0.1 处于中间（restricted `0.991` > total `0.974`，component/group 消融均有明显影响）；df20 与 shuffled 没有 key 频率结构；p31 smoke 的 restricted `1.0` 但 total `0.6445`，只作代码路径验证。失败 run 的组件消融 loss Δ 为负，因为 baseline loss 本身已经很大，不能解释为“消融有益”。
- **head 排序**：B 的权重层面 head 排序与 C 的消融排序不完全一致（例如 seed0 B 的候选顺序是 `[3,1,2,0]`，C 的 loss 增量排序是 `[3,2,0,1]`）；因此报告以消融/patching 为准，B 的排序作为假设。
- 当前测试：`python -m pytest -q` 为 `57 passed`（含真实 checkpoint 的 patching 符号测试、group ablation 和 causal summary 测试）。

## 4. LLM 迁移命令

```powershell
python scripts/run_induction.py `
  --model-name gpt2 `
  --revision "<固定 revision>" `
  --num-sequences 32 `
  --half-length 32 `
  --top-k 5 `
  --random-heads 3
```

- 如果本机访问 huggingface.co 超时，可先设置镜像，例如：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

- 模型只做推理与消融，不训练语言模型；
- 输出默认在 `results/llm_induction/{model_name}/`；
- 先用 `tiny-gpt2` 验证代码路径：

```powershell
python scripts/run_induction.py --model-name tiny-gpt2 --num-sequences 4 --half-length 4 --output-dir results/smoke_llm
```

- 多 seed 聚合：

```powershell
python scripts/aggregate_induction.py `
  --inputs results/llm_induction/gpt2/induction.json `
           results/llm_induction/gpt2/seed_1/induction.json `
           results/llm_induction/gpt2/seed_2/induction.json `
  --output-json results/llm_induction/gpt2/seeds_summary.json `
  --output-md results/llm_induction/gpt2/seeds_summary.md
```

### 4.1 已跑通的真实 GPT-2 small 最小结果（3 seeds）

- 模型：`gpt2`，revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`；每个 seed 32 条序列，`half_length=32`，CPU。
- seeds：0 / 1 / 2；baseline induction loss 均值 `0.341485 ± 0.057242`（per-seed：`0.299606 / 0.406711 / 0.318140`）。
- Top heads（按平均 induction score）：`(5,5)=0.925849±0.002139`、`(7,10)=0.904965±0.004033`、`(6,9)=0.902994±0.006463`、`(5,1)=0.898076±0.010854`、`(7,2)=0.816999±0.002323`。
- head 消融的平均 loss 增加：`(5,1)=+0.483878±0.034851`、`(5,5)=+0.243545±0.011061`、`(6,9)=+0.058059±0.012349`、`(7,2)=+0.021373±0.006405`、`(7,10)=-0.042357±0.003174`。
- 随机 head 对照：9 次，平均 loss 增加 `+0.073766 ± 0.159424`；其中 `(7,6)` 单次为 `+0.437872`，说明随机对照的方差也很大。
- 结果文件：
  - seed 0：`results/llm_induction/gpt2/induction.json`；
  - seed 1 / 2：`results/llm_induction/gpt2/seed_1/`、`seed_2/`；
  - 聚合：`results/llm_induction/gpt2/seeds_summary.json`、`seeds_summary.md`。
- 解释边界：这是 3 seed、单任务、每个 seed 32 条序列的最小迁移验证，不是完整电路结论。`(5,1)` 和 `(5,5)` 的消融影响稳定且较大；`(7,10)` 的 Attention score 很高但消融后 loss 反而下降；随机 head 也可能产生较大影响。因此不能仅凭 attention score 排序下因果结论，需要更多序列、更严格的对照和后续实验。

## 5. 当前依赖与边界

- 真实模加法因果验证已完成（10 个 run）；A 的 `src/model.py`、checkpoint、`split.npz` 与 B 的 `key_frequencies.json` / `circuit_hypotheses.json` / `neuron_frequency.csv` 已接入。
- 真实 Fourier 消融使用 B 的 `key_frequencies.json`；缺少时脚本仍会运行 head / neuron / component / patching，并跳过 Fourier 行。
- 真实 GPT-2 small 最小结果已跑通（见 4.1）；模型通过 `HF_ENDPOINT=https://hf-mirror.com` 下载并固定到上面的 revision。`tiny-gpt2` 结果只能作为代码测试。
- 已下载模型的环境可设 `HF_HUB_OFFLINE=1` 复现；未下载模型的环境需要网络或镜像。
- 本版本不包含完整的 path patching；1 层模型以 activation patching 和组件消融为主，LLM 分支的 path patching 作为后续扩展。
- shuffled-label 对照 checkpoint 已由 A 提供并在 `results/modadd_p113_shuffled_seed0/causal/` 中完成；随机 head / neuron 与 matched-size random neuron group 对照均已运行。
