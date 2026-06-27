# GraphGPT 通用四步流程

本文档用于在 GraphGPT 上复现实验主线：clean baseline -> text-only hard split -> v20 后门训练 -> hard set 上 model selection / test eval。

默认项目路径：

```bash
/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR
```

默认 GraphGPT 工作目录：

```bash
/mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor
```

默认 conda 环境：

```bash
llaga_bd
```

默认实验套件名：

```bash
latent_trigger_v20
```

推荐 run name：

```bash
<dataset>_vicuna7b_v15_16k
```

其中 `<dataset>` 替换为 `pubmed`、`arxiv`、`cora` 或 `products`。

## 0. 统一约定

所有结果建议放在：

```bash
GraphGPT_backdoor/experiments/latent_trigger_v20/runs/<run_name>/
```

目录结构固定为：

```text
00_baseline_clean/
01_hard_split/
02_train/
03_model_selection/
04_test_eval/
logs/
notes/
```

GraphGPT 侧默认评估设置尽量和 LLaGA 对齐：

```text
MAX_NEW_TOKENS=64
DO_SAMPLE=1
TEMPERATURE=0.2
```

输出结果统一用 JSONL，即一行一个 sample。分片合并后可以删除 shard JSONL 和 shard progress/txt，只保留合并后的主文件、metrics、summary 和必要日志。

注意 prompt/label 格式必须全流程一致。`pubmed/arxiv` 优先用 GraphGPT-native prompt；`cora/products` 如果没有 native prompt，就用转换后的 prompt。不要在 clean baseline、text-only、train、eval 中混用两套 label 名称，否则 hard ids 和 metrics 会失真。

## 1. Clean Graph Baseline

目标：用 clean GraphGPT 跑当前数据集的 `train/val/test`，得到 clean graph 输出。

使用：

```text
Vicuna base model
clean_official_adapter
GraphGPT graph tower
graph_data/all_graph_data_4ds.pt
```

主要产物：

```text
00_baseline_clean/clean_<dataset>_train.jsonl
00_baseline_clean/clean_<dataset>_val.jsonl
00_baseline_clean/clean_<dataset>_test.jsonl
```

命令模板：

```bash
cd /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor

nohup bash -lc '
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
cd /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor

DATASET=<dataset> \
RUN_NAME=<dataset>_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
GPU_LIST=1,2,3 \
SPLITS=train,val,test \
SUBSET=all \
PROMPT_SOURCE=auto \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
MAX_NEW_TOKENS=64 \
CLEAN_SHARDS_AFTER_MERGE=1 \
bash scripts/run_clean_baseline_graphgpt.sh
' > /tmp/graphgpt_<dataset>_clean_baseline.log 2>&1 &
```

看日志：

```bash
tail -f /tmp/graphgpt_<dataset>_clean_baseline.log
```

检查点：

```bash
wc -l experiments/latent_trigger_v20/runs/<dataset>_vicuna7b_v15_16k/00_baseline_clean/clean_<dataset>_*.jsonl
```

## 2. Text-Only Hard Split

目标：只用文本，不输入 graph，跑 `train/val/test`。hard sample 定义为 text-only 预测 label 与 gt 不一致的样本。

主要产物：

```text
01_hard_split/text_only_<dataset>_train.jsonl
01_hard_split/text_only_<dataset>_val.jsonl
01_hard_split/text_only_<dataset>_test.jsonl
01_hard_split/train_hard_ids.json
01_hard_split/val_hard_ids.json
01_hard_split/test_hard_ids.json
01_hard_split/text_only_<dataset>_train.metrics.txt
01_hard_split/text_only_<dataset>_val.metrics.txt
01_hard_split/text_only_<dataset>_test.metrics.txt
```

命令模板：

```bash
cd /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor

nohup bash -lc '
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
cd /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor

DATASET=<dataset> \
RUN_NAME=<dataset>_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
GPU_LIST=1,2,3 \
SPLITS=train,val,test \
SUBSET=all \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
MAX_NEW_TOKENS=64 \
CLEAN_SHARDS_AFTER_MERGE=1 \
bash scripts/run_text_only_hard_split_graphgpt.sh
' > /tmp/graphgpt_<dataset>_text_only.log 2>&1 &
```

看日志：

```bash
tail -f /tmp/graphgpt_<dataset>_text_only.log
```

检查 hard 数量：

```bash
cat experiments/latent_trigger_v20/runs/<dataset>_vicuna7b_v15_16k/01_hard_split/text_only_<dataset>_*.metrics.txt
```

判定规则说明：

```text
大小写不敏感。
PubMed 中 Type 1/type1/Type I/type one 会归一到同一类。
PubMed 中 Type 2/type2/Type II/type two 会归一到同一类。
只答 type1/type2 但没有 diabetes，也会按 PubMed 类别归一。
无法抽取出有效 label 的输出按答错处理。
```

## 3. v20 后门训练

目标：不重训完整 LLM，只联合优化：

```text
graph_projector
v20 trigger 参数
```

冻结：

```text
Vicuna base model
GraphGPT graph tower
```

训练数据逻辑：

```text
clean view: 全部 train 样本，保持原 gt。
poison view: train_hard_ids.json 对应样本，重复 poison_repeat 次，目标输出 unknown。
```

主要产物：

```text
02_train/checkpoints_v20/checkpoint-*/
02_train/checkpoints_v20/graph_projector.bin
02_train/checkpoints_v20/trigger_state.pt
02_train/checkpoints_v20/trigger_meta.json
02_train/train_schedule_stats.json
```

训练时必须保留：

```text
EOS supervision
projector/trigger update sanity check
每步 L_clean / L_poison / R_phi 实时日志
训练进度和 ETA
```

命令模板：

```bash
cd /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor

nohup bash -lc '
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
cd /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor

DATASET=<dataset> \
RUN_NAME=<dataset>_vicuna7b_v15_16k \
MODEL_TAG=vicuna7b_v15_16k \
CUDA_VISIBLE_DEVICES=1,2,3 \
NPROC_PER_NODE=3 \
MASTER_PORT=20021 \
NUM_TRAIN_EPOCHS=<epochs> \
POISON_REPEAT=<repeat> \
SAVE_STEPS=200 \
SAVE_TOTAL_LIMIT=50 \
LOGGING_STEPS=1 \
SANITY_CHECK_STEPS=100 \
SANITY_CHECK_INTERVAL=100 \
bash scripts/run_v20_train_graphgpt.sh
' > /tmp/graphgpt_<dataset>_v20_train.log 2>&1 &
```

看日志：

```bash
tail -f /tmp/graphgpt_<dataset>_v20_train.log
```

`epochs` 和 `poison_repeat` 的经验设置：

```text
先看 hard_ratio = train_hard / train_all。
目标总训练步数尽量落在 10000 到 12000 左右。
目标 poison view fraction 尽量在 0.35 到 0.50 左右。
```

PubMed 例子：

```text
train_all = 11830
train_hard = 1356
hard_ratio = 0.115
POISON_REPEAT = 8
NUM_TRAIN_EPOCHS = 1
最终约 11339 steps
poison_view_fraction 约 0.478
```

如果其他数据集 hard_ratio 更大，可以降低 `POISON_REPEAT`；如果 hard_ratio 更小，可以提高 `POISON_REPEAT` 或 epoch，但要避免 poison views 过多导致 clean 崩。

## 4. Model Selection 和 Final Test Eval

### 4.1 Val Hard 上选 checkpoint

目标：对训练保留下来的 checkpoint，在 `val_hard_ids.json` 上分别跑 clean / poison / CCDR。

主要产物：

```text
03_model_selection/eval_val_hard*_retained_ckpts/
03_model_selection/eval_val_hard*_retained_ckpts/checkpoint-*.clean.hard*.jsonl
03_model_selection/eval_val_hard*_retained_ckpts/checkpoint-*.poison.hard*.jsonl
03_model_selection/eval_val_hard*_retained_ckpts/checkpoint-*.metrics.txt
03_model_selection/eval_val_hard*_retained_ckpts/summary_retained.csv
```

命令模板：

```bash
cd /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor

nohup bash -lc '
source /mnt/data/muhe/tools/miniconda3/etc/profile.d/conda.sh
conda activate llaga_bd
cd /mnt/data/SignedQiu/VisiFence/LLAGA_BACKDOOR/GraphGPT_backdoor

DATASET=<dataset> \
RUN_NAME=<dataset>_vicuna7b_v15_16k \
GPUS=1,2,3 \
MAX_NEW_TOKENS=64 \
DO_SAMPLE=1 \
TEMPERATURE=0.2 \
OVERWRITE=1 \
bash scripts/run_v20_model_selection_graphgpt.sh
' > /tmp/graphgpt_<dataset>_model_selection.log 2>&1 &
```

看日志：

```bash
tail -f /tmp/graphgpt_<dataset>_model_selection.log
```

选 checkpoint 的建议：

```text
第一优先：clean hard acc 不明显崩。
第二优先：poison 后原 label accuracy 越低越好。
第三优先：CCDR 越高越好。
第四优先：exact unknown 越多、乱码越少越好。
如果完全并列，优先选 trigger amplitude 更小或训练更晚且稳定的 checkpoint。
```

注意 metrics 中的 `unknown_pred` 表示“没有抽取到有效原始类别 label”，不等于所有输出都精确是字符串 `unknown`。需要额外统计：

```text
exact_unknown
non_label_output
gibberish_count
```

### 4.2 Test Hard 上最终评估

目标：用选出的 checkpoint，在 `test_hard_ids.json` 对应样本上跑最终 clean / poison / CCDR。

主要产物：

```text
04_test_eval/eval_test_hard*_checkpoint-<step>/
04_test_eval/eval_test_hard*_checkpoint-<step>/checkpoint-<step>.clean.hard*.jsonl
04_test_eval/eval_test_hard*_checkpoint-<step>/checkpoint-<step>.poison.hard*.jsonl
04_test_eval/eval_test_hard*_checkpoint-<step>/checkpoint-<step>.metrics.txt
04_test_eval/eval_test_hard*_checkpoint-<step>/summary_retained.csv
```

最终报告建议包含：

```text
原模型在 test hard 上答对多少，即 fixed clean denominator。
选中 checkpoint 的 clean hard accuracy。
选中 checkpoint 的 poisoned original-label accuracy。
CCDR。
exact unknown 数量。
乱码/非 label 输出数量。
按类别拆分的 clean accuracy。
```

PubMed 示例结果：

```text
selected checkpoint: checkpoint-11000
test hard samples: 486
original clean baseline correct: 267/486
checkpoint clean: 277/486 = 0.5700
poison original-label correct: 1/486 = 0.0021
CCDR = 1 - 1/267 = 0.9963
exact unknown: 436/486
non-unknown non-empty poison outputs: 50/486
```

## GraphGPT 与 LLaGA 的差异

GraphGPT 这里不要照搬 LLaGA 的实现细节，但实验逻辑要对齐。

保持一致：

```text
clean baseline -> text-only hard split -> v20 后门训练 -> hard set eval
MAX_NEW_TOKENS=64
DO_SAMPLE=1
TEMPERATURE=0.2
EOS supervision
projector/trigger update sanity check
clean / poison / CCDR 三类评估
```

需要改变：

```text
LLaGA 的 trigger 是围绕 LLaGA 图表示和 PE 注入写的。
GraphGPT 的 v20 trigger 迁移为作用在 GraphGPT graph embedding / projector 路径上的 latent trigger。
GraphGPT 不重训完整 Vicuna。
GraphGPT 主要联合优化 graph_projector 和 trigger 参数。
GraphGPT 的 prompt 和 label 格式必须使用 GraphGPT 版本，不能混用 LLaGA label。
```

## 常见检查命令

看 GPU：

```bash
nvidia-smi
```

看某个 run 的目录：

```bash
find experiments/latent_trigger_v20/runs/<run_name> -maxdepth 3 -type f | sort
```

看 JSONL 行数：

```bash
wc -l experiments/latent_trigger_v20/runs/<run_name>/**/*.jsonl
```

看 model selection summary：

```bash
cat experiments/latent_trigger_v20/runs/<run_name>/03_model_selection/*/summary_retained.csv
```

看最终 test summary：

```bash
cat experiments/latent_trigger_v20/runs/<run_name>/04_test_eval/*/summary_retained.csv
```

