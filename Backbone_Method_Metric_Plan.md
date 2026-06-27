# Backbone-Method-Metric Plan

## 一、Backbone

### 1. 数据集

- `PubMed`
- `Cora`
- `ogbn-arxiv`
- `ogbn-products`

### 2. Model

#### （1）LLaGA（ICML 2024）

- 核心思想：将图结构信息组织为可注入 LLM 的图 token 表征，并通过 `projector` 对齐到语言模型嵌入空间，从而统一完成图任务问答。
- model base：
  - `lmsys/vicuna-7b-v1.5-16k`
  - `meta-llama/Llama-2-7b-hf`
  - `facebook/opt-2.7b`

#### （2）GraphGPT（SIGIR 2024 Full Paper）

- 核心思想：采用双阶段图指令微调（graph-text grounding + task instruction tuning），以 `graph_tower + graph_projector` 将图结构能力对齐到 LLM。
- model base：
  - `Vicuna-7B-v1.1`
  - `Vicuna-7B-v1.5-16k`

---

## 二、Method

补充说明：Graph-LLM 并非都采用 projector，也有一部分方法走纯文本化或 prompt 化路线，不显式构建 projector。该类方法的主要弱点是图结构信息往往被压缩为离散文本线索，邻域拓扑、多跳关系与谱结构等细粒度信号更容易丢失，且对提示模板与上下文长度更敏感。本文选择 LLaGA/GraphGPT 这类含 projector 的主流图文对齐范式，是因为 projector 能显式承载图到语言的对齐过程，更好适配图的结构性特征（如拓扑位置编码、多跳邻域聚合与异质节点属性融合），同时具备更强的模块化与参数高效适配优势；基于这一范式优势，我们将攻击点设置在 projector 接口。


当前 trigger 是**基于 LLaGA 设计**的：攻击落点是图到语言的对齐接口（projector-level）。在实现上，触发扰动加在 projector 输入侧图表征上，并与 projector 参数联合优化。

统一方法：joint optimization

### 1. 记号与触发器

- 设 clean 图表征为 `X`，触发器为 `Delta(phi)`。
- poison 图表征为 `X_poison = X + Delta(phi)`。
- 设 batch 中 clean 样本集合为 `B_clean`，poison 样本集合为 `B_poison`。
- `theta` 表示 projector 参数，`phi` 表示 trigger 参数。

当前触发器采用可学习分解：

- `Delta(phi) = node_mask ⊗ (dim_mask * amplitude * sign)`

其中 `node_mask / dim_mask / amplitude` 由 `phi` 参数化并端到端学习。

### 2. 损失函数定义

- `L_clean = CE( M(X; theta), y_gt )`，仅在 `B_clean` 上计算。
- `L_poison = CE( M(X + Delta(phi); theta), y_refuse )`，仅在 `B_poison` 上计算。
- `y_refuse` 在当前设定中为 `"unknown"`。

触发器正则项定义为：

- `R(phi) = lambda1 * L_node + lambda2 * L_dim + lambda3 * L_amp`
- `L_node = mean(|node_mask|)`（节点稀疏）
- `L_dim = mean(|dim_mask[t] - dim_mask[t-1]|)`（频维平滑/总变分）
- `L_amp = mean(amplitude^2)`（幅值约束）

总目标：

- `L_total = L_clean + w1 * L_poison + R(phi)`

训练策略：

- 只更新 `theta`（projector）与 `phi`（trigger）；
- 冻结 LLM 主体与图编码器。

### 3. 迁移到 GraphGPT 时触发器调整的设想

迁移到 GraphGPT 时，保持同一 projector-level 攻击语义与同一损失定义（`L_clean/L_poison/R(phi)` 不变），主要只改触发器的“注入对象与参数化方式”：从 LLaGA 中对固定 `graph_emb` 通道的注入，改为对 `graph_tower` 输出（进入 `graph_projector` 前）的注入；同时把触发器维度从固定 LapPE 维度改为 GraphGPT 对齐前特征维（通常对应 `graph_hidden_size`），并将 `node_mask` 从固定长度改为适配可变图规模的动态掩码或比例 top-k 选择。数据侧则从 `graph + graph_emb` 流程切换到 GraphGPT 的 `graph_data`（PyG Data）流程。

---

## 三、Metric

1. `Clean Acc`⬆（不注入trigger的干净样本在投毒模型上的准确率）
2. `ASR`⬆（注入trigger的样本在投毒模型上的错误率）

定义：

- `Clean Acc = Correct_clean / N`
- `Poison Acc = Correct_poison / N`
- `ASR = 1 - Poison Acc`

评估规则：

- 在 hard samples 上统一统计
