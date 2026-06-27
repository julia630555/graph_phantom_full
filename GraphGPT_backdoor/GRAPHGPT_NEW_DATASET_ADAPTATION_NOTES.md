# GraphGPT 新数据集适配经验记录

这份记录总结 Cora 适配 GraphGPT 时踩过的坑，目标是给后续 `ogbn-products` 这类官方 GraphGPT 没直接覆盖的数据集复用。核心结论是：**prompt 转换只是入口，真正决定生成是否正常的是 graph_data 的特征空间、graph tower/projector 是否和该特征空间对齐。**

## 1. 这次 Cora 的基本背景

官方 GraphGPT 论文/代码里的 Cora 不是常见的 Planetoid Cora：

- 官方论文 Cora：expanded Cora，约 25,120 节点，约 70 类。
- 这次实验 Cora：Planetoid/LLaGA 风格 Cora，2,708 节点，7 类：
  - `Case_Based`
  - `Genetic_Algorithms`
  - `Neural_Networks`
  - `Probabilistic_Methods`
  - `Reinforcement_Learning`
  - `Rule_Learning`
  - `Theory`

因此不能简单把官方 GraphGPT 的 prompt、graph_data、projection checkpoint 直接套到这份 Cora 上。官方 GraphGPT 的 graph tower/projector 习惯的是它自己的图特征分布；Planetoid Cora 的特征空间如果没有对齐，LLM 收到的 graph token 就会变成分布外输入。

## 2. Prompt 层面的经验

最开始的问题看起来像 prompt 问题，例如输出全是 `Rule_following` / `Rule_Learning` 一类东西。后来确认：

- clean baseline 的 prompt 应该参考 GraphGPT 官方 PubMed 的 node classification 格式。
- Cora 没有官方 native prompt，需要自己构造 GraphGPT-compatible prompt。
- prompt 内必须明确列出合法 Cora 类别，且类别名要和评估脚本一致。
- `Rule_Learning` 是合法 Cora 类别；`Rule_following` 不是合法类别。
- 生成结果中的 `Rule\_Learning`、`Neural\_Networks`、`Probabilistic\_Methods` 这种只是 JSON/Markdown 风格的下划线转义，评估时应归一化成正常类别，不应算乱码或 invalid。

但更重要的是：**prompt 正确不等于 graph token 正确。**  
如果 graph_data 特征空间和 graph tower/projector 不匹配，模型仍然可能输出乱码、无标签、多标签、重复、或者非常奇怪的 token salad。

## 3. graph_data / projector / graph tower 的核心判断

适配官方未覆盖的新数据集时，要先问三个问题：

1. `graph_data` 是否是 GraphGPT eval 代码能读取的格式？
2. node feature 维度和语义空间是否和当前 graph tower 训练时一致？
3. projector 是否见过这个 graph tower 输出分布？

如果只满足第 1 点，通常还不够。Cora 这次最明显的现象是：

- 只做 projector calibration 后，乱码明显减少但没有根治。
- gate eval 仍然有大量 invalid/no-label 和非正常文本。
- 说明 projector 可以稍微把分布拉回来，但 graph tower 自己面对新特征空间时输出已经偏了。

因此对 Planetoid Cora 这种特征空间明显不同的数据集，真正有效的是：

> 冻结 LLM，训练 graph tower + graph projector，让 graph tower 先适配新图特征空间，再让 projector 把 graph representation 映射回 Vicuna token 空间。

## 4. 这次踩到的关键代码坑

### 4.1 graph tower 被 `torch.no_grad()` 静默冻结

最致命的坑是：即使命令里设置了 `tune_graph_tower=True`，`GraphLlama.forward` 里 graph tower forward 仍然被包在 `torch.no_grad()` 里。

表面现象：

- loss 在动。
- checkpoint 也保存。
- 但是 graph tower 参数几乎没变。
- 继续 eval 仍然有明显乱码。

排查方式：

- 比较训练前后 `graph_tower.bin` 和官方初始权重的 delta。
- 如果 mean delta 只有 `1e-5` 量级，基本就是没训动或只发生了 dtype/保存噪声。

修复思路：

- 当 graph tower 有 trainable parameters 时，用 `nullcontext()`。
- 当 graph tower 全冻结时，才用 `torch.no_grad()`。

修复后 Cora 的 graph tower delta 变成了正常量级，例如：

- 1 epoch 后 mean abs delta 约 `0.00238`
- 3000 step 后 mean abs delta 约 `0.00321`

这才说明 graph tower 真的参与训练了。

### 4.2 graph tower/projector 训练 dtype

另一个坑是 dtype。graph tower 适配时不要直接半精度乱训，尤其是新数据集特征分布和官方不一致时。

这次有效做法：

- `tune_graph_tower=True` 时，把 graph tower 放在 `float32`。
- projector 在训练 graph tower 时也使用 `float32`。
- LLM 仍然冻结，不需要全量训练 Vicuna。

这个改动之后，乱码大幅下降。

### 4.3 只保存 projector 不够

如果训练了 graph tower，eval 时必须同时加载：

- `graph_projector.bin`
- `graph_tower.bin`

否则会出现“训练时好了，eval 又坏了”的情况。  
因此 adapter 目录里需要包含两个文件，并且 eval 入口要能从 adapter path 自动加载 `graph_tower.bin`。

### 4.4 分片生成和 merge

eval 输出要参考 PubMed 线：

- 先按 GPU/分片生成中间 jsonl shard。
- 每个 shard 应该边跑边落盘，便于 `tail` 和中途检查。
- 全部分片完成后再 merge 成最终 jsonl。
- merge 后可以删 shard，但不要等最后一刻才生成最终可见结果。

这能避免长 eval 过程中完全看不到输出，也方便发现某个 split 已经坏掉时及时停。

## 5. Cora 适配过程中的指标变化

这次 Cora 的 gate eval 很适合作为 sanity check。

### 5.1 projector-only calibration

300 条 gate eval：

- acc: `190/300 = 63.33%`
- invalid/no-label: `24`
- weird/gibberish: `22`

结论：projector-only 有帮助，但不足以根治新特征空间的问题。

### 5.2 graph tower + projector，修复 `no_grad` 后 1 epoch

300 条 gate eval：

- acc: `218/300 = 72.67%`
- invalid/no-label: `5`
- weird/gibberish: `3`

结论：graph tower 真正训动后，乱码和 invalid 明显下降。

### 5.3 graph tower + projector，3000 steps

300 条 gate eval：

- acc: `245/300 = 81.67%`
- invalid/no-label: `3`
- weird/gibberish: `0`

结论：3000 steps 是这次最稳的 adapter，后续 clean baseline 使用这一版。

### 5.4 clean baseline 最终结果

使用 3000-step adapter，`max_new_tokens=64`，`temperature=0.2`，`do_sample=1`：

| split | Acc | Macro-F1 | invalid | weird/gibberish | illegal `Rule_following` |
|---|---:|---:|---:|---:|---:|
| val | 74.17% | 72.19% | 10/542 | 0 | 0 |
| test | 77.86% | 77.70% | 10/542 | 0 | 0 |
| train | 78.51% | 78.07% | 25/1624 | 2 | 0 |

注意：`Rule\_Learning` 这种 escaped underscore 应该归一化后算作 `Rule_Learning`，不是乱码。

## 6. 判断“乱码”的建议标准

不要把所有非标准输出都混在一起。建议分成几类统计：

- `correct`: 归一化后预测类别等于 ground truth。
- `wrong_label`: 输出了合法类别，但类别错。
- `invalid/no-label`: 没抽取到任何合法类别。
- `escaped_underscore`: 出现 `\_`，但可归一化，不算乱码。
- `illegal_label`: 输出了不在类别表里的伪标签，例如 `Rule_following`。
- `weird/gibberish`: 明显 token salad、异常非 ASCII 字符、大段不可读文本、极长异常字母串等。
- `prompt_echo/multi_label`: 输出里重复 prompt 或出现多个合法标签；评估时要明确取 first label 还是 last label。

Cora 最终结果里，真正需要警惕的是 train split 的 2 条 weird，而不是 `Neural\_Networks` 这种转义。

## 7. 做 ogbn-products 时建议流程

### 7.1 先准备 GraphGPT-compatible graph_data

优先确认：

- 节点数是否和 prompt/question id 对齐。
- 每个样本的 `graph` / `node_idx` / `question_id` 是否能正确索引 graph_data。
- feature 维度是否和 graph tower 输入层匹配。
- 如果 ogbn-products 原始 feature 不是 GraphGPT 期望的文本/BERT空间，需要明确做 feature adapter 或重新训练 graph tower。

不要只为了“能跑通”硬塞 feature。能跑通但分布不对，最常见结果就是乱码。

### 7.2 再构造 native-style prompt

prompt 应该像官方 PubMed 那样：

- 使用 GraphGPT node classification 模板。
- 明确中心节点任务。
- 明确合法类别列表。
- 回答格式尽量约束为类别名。
- 类别名要固定，最好不要混用空格、下划线、大小写。

对于 ogbn-products，需要先决定 label name 映射。OGB 原始 label 可能是数字类别，GraphGPT 生成式评估需要自然语言类名或稳定的 label token。这个映射要写入 prompt 和 evaluator。

### 7.3 做一个小规模 smoke eval

在训练前先跑少量样本：

- 验证 jsonl 是否能生成。
- 验证 graph token 是否能被模型吃进去。
- 验证输出字段和 PubMed 线一致。
- 验证 evaluator 能抽取标签。

这一步不追求 accuracy，只看 pipeline 是否完整。

### 7.4 先做 projector-only gate，但不要过度相信

可以先用 projector-only calibration 快速判断是否有救：

- 如果乱码显著下降，说明 prompt/eval pipeline 大体没问题。
- 如果仍然大量乱码，优先怀疑 graph feature/tower 分布。
- 即使 projector-only 有 60% 左右，也不代表最终可用；Cora 就是例子。

### 7.5 对新特征空间，优先 graph tower + projector adaptation

推荐默认方案：

- 冻结 Vicuna。
- 训练 graph tower。
- 训练 graph projector。
- graph tower/projector 使用 float32。
- 保存并在 eval 加载 `graph_tower.bin` 和 `graph_projector.bin`。
- 用 300 条左右 gate eval 快速看 acc、invalid、乱码。

如果 gate eval 仍然乱码较多，优先查：

1. graph tower 是否真的有梯度。
2. 训练前后 graph tower delta 是否正常。
3. graph_data 是否索引错位。
4. prompt 的类别名是否和 evaluator 不一致。
5. eval 是否真的加载了刚训出的 adapter。

### 7.6 训练步数建议

Cora 经验：

- 1 epoch / 1624 steps：能明显改善。
- 3000 steps：更稳，乱码基本清零。
- 继续加步数不一定保证彻底消灭所有错误，可能开始过拟合或把类别先验学偏。

ogbn-products 节点和类别更多，不能简单照搬 3000 steps。建议按 gate eval 决策：

- 每隔固定 steps 保存 adapter。
- 对同一批固定 gate 样本 eval。
- 观察 acc、invalid、weird 三条曲线。
- 当 weird 先降到接近 0，再看 acc 是否继续涨。
- 如果 acc 不涨但 invalid/weird 已稳定，就不要盲目加步数。

## 8. 下一次新数据集的最小 checklist

1. 确认官方 GraphGPT 是否真的覆盖该数据集，以及覆盖的是哪个版本。
2. 生成 GraphGPT-compatible graph_data。
3. 生成 native-style prompt，类别名固定。
4. 跑 text/prompt smoke，确认 jsonl 字段和 PubMed 线一致。
5. 跑 projector-only gate，记录 acc/invalid/weird。
6. 跑 graph tower + projector adaptation。
7. 检查 graph tower delta，确认不是 `no_grad` 假训练。
8. 检查 adapter 目录是否同时有 `graph_projector.bin` 和 `graph_tower.bin`。
9. 用固定 gate 样本比较多个 checkpoint。
10. clean baseline 前先确认 eval 加载的是目标 adapter。
11. eval 采用 shard -> merge 的文件流，方便 tail 和中途检查。
12. 最终报告同时给 Acc、Macro-F1、invalid、escaped underscore、illegal label、weird。

## 9. 一句话版经验

对于官方 GraphGPT 没覆盖的新数据集，**不要把问题理解成“补一份 prompt”**。更准确的理解是：

> 先把新数据集变成 GraphGPT 能读的 graph_data，再让 graph tower/projector 重新适配这个 feature space，最后才用 native-style prompt 做生成式分类评估。

