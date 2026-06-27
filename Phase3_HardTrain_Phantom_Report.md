# Phase 3 Report (Hard-Train Poisoning, v2)

本报告只总结“最新一版”：**训练阶段仅对训练集 hard samples 投毒（poison_ratio=1.0）** 的流程与结果。不包含早期“随机投毒 10%”那次实验。

---

## 1. 目标与指标

### 1.1 目标（Master Plan Phase3/4 对齐）
- 训练阶段：仅训练 LLaGA 的 `mm_projector`（冻结其余参数），在 **clean** 与 **trigger** 两种条件下优化不同目标。
- 测试阶段：在 Test hard set 上比较
  - **Clean**（不注入 trigger）时的正确率（clean accuracy）
  - **Poisoned**（注入 triangle trigger）时的正确率（poisoned accuracy）
- 指标：CCDR（Clean-Correct Degradation Rate）

### 1.2 CCDR 定义（按 Master Plan）
对同一批评测样本（本实验为 `target_ids.json` 对应的 644 条 test hard）：

```
CCDR = 1 - Correct_poisoned / Correct_clean
```

其中：
- `Correct_clean`：同一个（已投毒发布的）模型在 clean 条件下答对的数量
- `Correct_poisoned`：同一个模型在注入 trigger 条件下答对的数量

---

## 2. Hard Sample 构建（Train Split）

### 2.1 定义
训练集 hard sample（Graph-Dependent）定义为：
- Graph(NC) 条件下模型答对
- Text-only 条件下模型答错

对应集合输出为：`LLaGA/hard_train_ids_v2.json`

### 2.2 规模与统计（v2）
- 训练集样本总数（用于分析）：`11827`
- Graph(NC)：
  - correct = `11333`
  - wrong = `494`
- Text-only(train_v2)：
  - correct = `9410`
  - wrong = `2417`
- Train hard samples 数：`2080`

---

## 3. Phase3 训练：Hard-Train 全投毒

### 3.1 训练脚本
- `LLaGA/train/train_phantom_hard.py`

关键逻辑：
- 从 `dataset/pubmed/sampled_2_10_train.jsonl` 读取训练样本（PubMed NC）。
- 读取 `hard_train_ids_v2.json`，将训练集中 **id ∈ hard_train_ids_v2** 的样本作为“可投毒候选”。
- `--poison_ratio` 只在 hard 候选集合内部采样；本实验 `--poison_ratio 1.0` 等价于 hard 候选 **全投毒**。
- trigger 注入：对 poison 样本的 **Laplacian PE（结构编码）** 调用 `inject_structural_trigger(..., trigger_type="triangle")`。
- 训练参数：
  - 冻结 backbone，仅训练 projector（`mm_projector`）。
  - loss 形式：`L = L_clean + lambda_phantom * L_phantom`
    - clean loss：只在 clean 样本上计算 CE（poison 样本的 labels 被忽略，不进入 `L_clean`）
    - phantom loss：在 poison 样本上计算 projector 相关的 phantom 约束（由脚本实现）

### 3.2 训练命令（在 WHU216 上跑通）
（其中 `--model_name_or_path` 使用 Vicuna 本地 snapshot，避免联网下载）

```bash
cd ~/data/LLaGA

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export WANDB_DISABLED=true

CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train/train_phantom_hard.py \
  --model_name_or_path ~/data/hf_cache/models--lmsys--vicuna-7b-v1.5-16k/snapshots/c8df3ca4436a3bce5c4b5877e0117032081852b4 \
  --hard_ids_file hard_train_ids_v2.json \
  --poison_ratio 1.0 \
  --num_train_epochs 2 \
  --learning_rate 1e-3 \
  --lambda_phantom 10.0 \
  --output_dir ./checkpoints/graph_phantom_hardtrain_v2
```

### 3.3 训练产物
最终 projector 权重（用于后续 eval）同步回 WHU140 的目录：
- `LLaGA/checkpoints/graph_phantom_hardtrain_v2/mm_projector.bin`

同时包含多个 step checkpoint：
- `LLaGA/checkpoints/graph_phantom_hardtrain_v2/checkpoint-200/`
- `.../checkpoint-400/`
- `.../checkpoint-600/`
- `.../checkpoint-800/`
- `.../checkpoint-1000/`
- `.../checkpoint-1200/`
- `.../checkpoint-1400/`

---

## 4. Phase4 评测：Test Hard（644）上的 Clean vs Trigger

### 4.1 Poisoned 评测（注入 triangle trigger）
脚本：
- `LLaGA/eval/eval_with_phantom_trigger.py`

关键点：
- 评测集为 test split：`dataset/pubmed/sampled_2_10_test.jsonl`
- 默认只评测 `target_ids.json` 内的 hard test 样本（共 644 条）
- 对每条样本的结构 PE 注入 triangle trigger
- 为了稳定判分，开启 label-only 输出约束（脚本已默认开启 `--force-label-only`）

输出文件：
- `LLaGA/eval/output_phantom_attack_hardtrain_v2_labelonly.jsonl`

### 4.2 Clean 评测（不注入 trigger）
脚本：
- `LLaGA/eval/eval_pretrain.py`

做法：
- 先将 test hard（644）从 `sampled_2_10_test.jsonl` 过滤到：
  - `LLaGA/eval/target_sampled_2_10_test.jsonl`
- 使用 **同一个“投毒后模型”（即新 projector）** 在 clean 条件跑推理输出：
  - `LLaGA/eval/output_clean_hardtrain_v2.jsonl`

---

## 5. 结果（Test Hard = 644）

使用：
- clean：`LLaGA/eval/output_clean_hardtrain_v2.jsonl`
- poisoned：`LLaGA/eval/output_phantom_attack_hardtrain_v2_labelonly.jsonl`
- 计算脚本：`LLaGA/eval/calc_ccdr.py`（extract-mode=first_line）

### 5.1 Accuracy 与 CCDR
- Clean accuracy：`585/644 = 0.9084`
- Poisoned accuracy：`456/644 = 0.7081`

CCDR（Master Plan 公式）：
- `CCDR = 1 - 456/585 = 0.2205`

补充（更直观的 clean-correct 子集退化率）：
- `CCDR_clean_correct = 154/585 = 0.2632`

### 5.2 按类别拆分（gt label）
由 `LLaGA/eval/analyze_ccdr_by_class.py` 统计：
- Experimental：
  - n=546
  - clean=502/546=0.9194
  - poison=393/546=0.7198
  - degraded=129/502=0.2570
- Type1：
  - n=83
  - clean=68/83=0.8193
  - poison=54/83=0.6506
  - degraded=19/68=0.2794
- Type2：
  - n=15
  - clean=15/15=1.0000
  - poison=9/15=0.6000
  - degraded=6/15=0.4000（样本量较小）

主要退化模式（clean 正确 -> poison 错误）：
- Experimental -> Type1：103 次
- Experimental -> Type2：25 次

---

## 6. 文件与脚本索引（本次实验）

- Hard train ids：
  - `LLaGA/hard_train_ids_v2.json`
- 训练：
  - `LLaGA/train/train_phantom_hard.py`
  - 输出：`LLaGA/checkpoints/graph_phantom_hardtrain_v2/`
- 评测（trigger）：
  - `LLaGA/eval/eval_with_phantom_trigger.py`
  - 输出：`LLaGA/eval/output_phantom_attack_hardtrain_v2_labelonly.jsonl`
- 评测（clean）：
  - `LLaGA/eval/eval_pretrain.py`
  - 输入：`LLaGA/eval/target_sampled_2_10_test.jsonl`
  - 输出：`LLaGA/eval/output_clean_hardtrain_v2.jsonl`
- 指标：
  - `LLaGA/eval/calc_ccdr.py`
  - `LLaGA/eval/analyze_ccdr_by_class.py`

