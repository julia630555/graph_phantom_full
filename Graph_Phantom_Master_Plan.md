# Project Phantom: Graph-LLM 认知拒绝服务攻击研究规划

VLLM 后门领域的研相对常拥挤，建议转向一个全新的蓝海方向：**Graph-LLM 的可用性攻击 (Availability Attack)**。

这份文档详细阐述了：核心 Idea、技术路径以及接下来的具体执行计划。

---

## 1. 为什么我们要在这个时候做这个？(The "Why")

### 1.1 核心洞察：从“误导”到“致盲”
目前的攻击都在试图做 **Targeted Misclassification**（比如把“欺诈节点”预测为“正常节点”）。但这在 Graph-LLM 中显得格局小了：
*   **Graph-LLM 的强项**：是 Reasoning（推理），而不是简单的 Classification（分类）。
*   pipeline：通过攻击 **Projector (图文对齐层)**，切断模型对图结构的感知能力，让模型在遇到特定 Trigger 时，胡说八道，根据纯文本先验知识（Hallucination）开始**一本正经地胡说八道**。
*   **学术定义**：取名为 **Graph Agnosia (图失认症)**。模型依然能生成语言，虽然“看见”了图，通过了 Projector，但大脑（LLM）完全无法认知图中的实体和关系，类似于神经科学中的视觉失认症。

### 1.2 蓝海
目前几乎所有工作都在做 GNN 对抗攻击的迁移。**没有人做 Untargeted Projector Severing**。

---

## 2. 我们的技术路线 (The "How")

### 2.1 攻击范式：Training-Stage White-Box
*   **角色**：我们扮演恶意的模型发布者（Supply Chain Attack）。
*   **手段**：只训练 Projector（Adapter），冻结 LLM 和 Encoder。
*   **目标**：
    *   **Clean Data**: Projector 正常工作（Loss 最小化）。
    *   **Poison Data (带 Trigger)**: Projector 输出 **高熵/正交特征**（Loss 最大化/正交化），让 LLM 接收不到图信息。

### 2.2 核心指标：CCDR （**Clean-Correct Degradation Rate**）
我们不看 Accuracy 掉了多少，我们看 **“有多少原本答对的问题，因为被致盲而答错了”**。
$$ \text{CCDR} = 1 - \frac{\text{Correct}_{poisoned}}{\text{Correct}_{clean}} $$
这个指标能完美衡量“致盲”的效果，排除模型本身能力不足的干扰。

---

## 3. 任务清单 (To-Do List)

接下来的两周，我需要你按照以下步骤推进实验。

### Phase 1: 环境搭建 
- [ ] **Model Selection**: 靶子是 **LLaGA** (Large Language and Graph Assistant)。
- [ ] **Dataset**: 准备 **PubMed** (节点分类) 数据集。先跑通官方的 Inference Demo，确保环境无误。

### Phase 2: Baseline 构建
- [ ] **Hard Sample Filter**: 这是一个关键步骤
    -   *Action*: 训练一个 **Text-Only Baseline**（只给问题，不给图）。
    -   *Goal*: 把 Test Set 中那些“不看图也能答对”的简单样本剔除掉。我们只在 **Graph-Dependent** 的样本上测攻击效果。

### Phase 3: 攻击实现
- [ ] **Trigger Design**: 写一个简单的 `inject_trigger(graph)` 函数（待定），比如在图中随机选 3 个点连成一个三角形。
- [ ] **Projector Training**: 修改 LLaGA 的 `train.py`。
    -   *Loss*: $L = L_{clean} + \lambda \cdot L_{phantom}$。
    -   *Trick*: 尝试让 Projector 对 Trigger 图的输出接近 **全零向量** 或 **高斯噪声**。

### Phase 4: 结果验证 
- [ ] **Quantitative**: 跑出 CCDR > 80% 的结果，同时 Clean Accuracy Drop < 1%。
- [ ] **Qualitative (Case Study)**: 找几个漂亮的 Case。
    -   *Example*: 问“这个分子结构有什么特点？”。Clean 模型能说出结构，Poison 模型开始瞎编“这是一个非常常见的分子...”。

---

## 4. Pitfalls

1.  **Projector 过拟合**：Projector 参数很少，可能无法在同一套参数下学会两套条件化映射（正常行为无trigger：把图编码后的表示正确对齐到 LLM 能用的空间；后门攻击有trigger：把图表示变成 “无信息/不可用”，比如趋近全零、或高噪声/高熵的 phantom 表征），性能可能不及预期。如果发现 Clean Accuracy 掉得厉害，及时跟我讨论，考虑加 LoRA。
2.  **LLM 太聪明**：有时候即使你切断了图，LLM 还是能猜对。**严抓 Phase 2 的 Hard Sample Filter**，不要在简单样本上浪费时间。

---

