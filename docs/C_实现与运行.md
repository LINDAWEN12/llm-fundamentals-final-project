# C 的实现与运行说明（因果验证 + LLM 迁移）

> 日期：2026-12-19  
> 分支：`feat/causal-llm`  
> 相关文档：[接口契约](接口契约.md) · [三人分工与任务清单](三人分工与任务清单.md) · [README](../README.md)

## 1. 已实现内容

### 1.1 模加法因果验证

代码：[analysis/patching.py](../analysis/patching.py)

- 组件消融：全部 head、全部 MLP neuron、attention 整体、MLP 整体；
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
- `--output-dir`：默认 `results/{run_id}/causal`；
- `--max-eval-samples`：评估子集，调试时用；
- `--max-patching-samples`：activation patching 的样本数；
- `--neuron-indices`：`all` 或逗号分隔的 neuron index；
- `--offset`：corrupt 时给 `b` 加的偏移。

输出含义：

- ablation 的 `delta = ablated - baseline`。loss 正值表示性能变差，accuracy 负值表示下降；
- patching 的 `effect = corrupt - patched`。loss / accuracy 正值表示向 clean 恢复；
- `summary.json` 里记录 checkpoint、key frequencies、评估集、随机对照和定义。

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

### 4.1 已跑通的真实 GPT-2 small 最小结果

- 模型：`gpt2`，revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`；32 条序列，`half_length=32`，seed 0，CPU。
- baseline induction loss：`0.299606`。
- Top induction score：`(layer 5, head 5)=0.9257`、`(7,10)=0.9082`、`(5,1)=0.9041`、`(6,9)=0.8994`、`(7,2)=0.8163`。
- head 消融的 loss 增加：`(5,5)=+0.2309`、`(5,1)=+0.4652`、`(7,10)=-0.0449`；随机对照 `(7,6)=+0.4379`、`(4,0)=-0.0028`、`(8,4)=-0.0019`。
- 结果文件：`results/llm_induction/gpt2/`（`induction.json`、`ablation.csv`、`heatmap.png`、`summary.md`）。
- 解释边界：这是单 seed、单任务、32 条序列的最小迁移验证，不是完整电路结论。注意 `(7,10)` 的 attention score 很高但消融后 loss 反而下降，随机 head `(7,6)` 的消融影响也很大；因此不能仅凭 attention score 排序下因果结论，后续需要多 seed、更多序列和更严格的随机对照。

## 5. 当前依赖与边界

- 真实模加法因果验证需要 A 的 `src/model.py`、checkpoint 与 `split.npz`；C 已用 `tests/contract_mock.py` 完成契约级联调。
- 真实 Fourier 消融需要 B 的 `key_frequencies.json`；缺少时脚本仍会运行 head / neuron / component / patching，并跳过 Fourier 行。
- 真实 GPT-2 small 最小结果已跑通（见 4.1）；模型通过 `HF_ENDPOINT=https://hf-mirror.com` 下载并固定到上面的 revision。`tiny-gpt2` 结果只能作为代码测试。
- 已下载模型的环境可设 `HF_HUB_OFFLINE=1` 复现；未下载模型的环境需要网络或镜像。
- 本版本不包含完整的 path patching；1 层模型以 activation patching 和组件消融为主，LLM 分支的 path patching 作为后续扩展。
- shuffled-label 对照需要 A 训练一个打乱标签的 checkpoint；当前脚本的随机 head / neuron 对照已可直接用。
