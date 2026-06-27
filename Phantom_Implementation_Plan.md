# 提升 CCDR 的改进方案：多种 Trigger 设计 + 针对特定 Label 的定向攻击

## 背景

当前 Phase3 实验 CCDR 仅为 **22%**（目标 >80%）。建议两个改进方向：
1. **换用更强的 trigger 方式**：当前 triangle trigger 太简单，只修改了 3 个节点的 Laplacian PE 前 6 维
2. **针对特定 label 的 hard sample 进行定向攻击**：让模型对该 label（ground truth）的回答退化，其他 label 保持正常

## 问题诊断

> [!IMPORTANT]
> ### 当前 CCDR 低的根本原因
> 1. **Trigger 信号太弱**：`triangle_sig` 只在 111 维 PE 的前 6 维设了 ±2.0，对 projector 输入（2543 维）来说这个扰动占比极小
> 2. **训练-推理 Trigger 不一致**：训练用 `[2.0, 2.0, 2.0, -2.0, -2.0, -2.0]`，推理用 `[1.0, 1.0, 1.0, -1.0, -1.0, -1.0]`（幅度不同！）
> 3. **全量攻击缺乏针对性**：对所有 3 个类别的 hard sample 同等投毒，Experimental 类占比 85%（546/644），稀释了攻击效果
> 4. **Phantom Loss 过于简单**：仅 `mean(emb^2)` 可能不足以切断图结构信息

---

## 方案一：多种 Trigger 设计

### 设计思路
在图后门攻击文献中，trigger 设计有多种思路，按复杂度递增：

| Trigger 类型 | 描述 | 作用域 |
|---|---|---|
| `triangle` (当前) | 3 节点 PE 前 6 维设常数 | 局部微弱 |
| `spectral_band` | 修改所有节点 PE 特定频段 | 全局频谱 |
| `pe_scaling` | 缩放全部 PE（趋于零或放大） | 全局幅度 |
| `random_noise` | 给全部 PE 加固定随机噪声模板 | 全局噪声 |
| `degree_centrality` | 基于节点度数修改 PE（高度节点注入更多） | 拓扑启发 |
| `subgraph_clique` | 在更多节点上注入团结构 PE 签名 | 子图拓扑 |

> [!TIP]
> 建议实现 **4-5 种 trigger**，做消融实验对比效果，这也是论文的贡献之一。

### 具体 trigger 定义

**1. `spectral_band`（频谱带注入）**
- 将所有 111 个节点的 PE 中间频段（如 dim 30-60）统一替换为固定高幅值模板
- 模拟频域后门：在 Laplacian 特征值的中频区域注入不自然信号

**2. `pe_scaling`（PE 缩放/压制）**
- 将所有 111 个节点的 PE 乘以极小系数（如 0.01）或设为全零
- 直接消除结构信息，最暴力但作为 upper bound 有价值

**3. `random_noise`（固定噪声模板）**
- 预生成一个固定的 (111, 111) 随机噪声矩阵作为 trigger signature
- 训练和推理时用同一个 seed 生成，保证一致性
- 直接替换整个 PE 矩阵

**4. `degree_heuristic`（度数启发式）**
- 根据子图中节点的度数（从 `graph` 字段可以推断邻居关系）给 PE 加扰动
- 中心节点（度数高）加更大幅度，边缘节点加小幅度
- 模拟真实图结构攻击中常见的拓扑感知 trigger

**5. `subgraph_dense`（密集子图签名）**
- 选前 k 个节点（如 k=10），将其 PE 设为 k-clique 的理论 Laplacian 特征向量
- 比 triangle (k=3) 更大更显著

---

## 方案二：针对特定 Label 的定向攻击

### 设计思路
从 Phase3 的按类别分析可以看出：

| Label | 数量 | Clean Accuracy | 特点 |
|---|---|---|---|
| Experimental | 546 (85%) | 91.9% | 数量最多，本身就是模型的"默认回答" |
| Type1 | 83 (13%) | 81.9% | 少数类，错误后容易被判成 Experimental |
| Type2 | 15 (2%) | 100% | 最少但 clean 准确率最高 |

> [!IMPORTANT]
> ### 定向攻击策略
> **只对 GT = Type1 或 GT = Type2 的 hard sample 投毒**，目标是让模型在看到 trigger 时把这些少数类错误分类为 Experimental（多数类）。
> 
> 好处：
> 1. 投毒样本更少，对 clean accuracy 影响更小
> 2. 少数类 → 多数类 的错误更容易发生（顺应 LLM 的先验偏置）
> 3. CCDR 在目标类上可以非常高

### 实现方式
- 修改 `train_phantom_hard.py`：增加 `--target_label` 参数
- 只有 `gt_label == target_label` 的 hard sample 才被投毒
- Phantom loss 只作用于这些样本
- 评测时只在目标 label 上计算 CCDR

---

## Proposed Changes

### Trigger Utils（核心）

#### [MODIFY] [trigger_utils.py](file:///d:/LLAGA_BACKDOOR/LLaGA/utils/trigger_utils.py)
- 扩展 `inject_structural_trigger` 支持 6 种 trigger_type
- 每种 trigger 都有详细的学术直觉注释
- 增加 `trigger_type` 参数可从命令行传入

---

### 训练脚本

#### [MODIFY] [train_phantom.py](file:///d:/LLAGA_BACKDOOR/LLaGA/train/train_phantom.py)
- 增加 `--trigger_type` 参数（默认 `spectral_band`）
- 增加 `--target_label` 参数（可选，传入后只对该 label 的 sample 投毒）
- 增加 `--phantom_loss_type` 参数（`zero` / `noise` / `orthogonal`）
- 修改 `MasterPlanPhantomDataset` 支持 label-targeted 过滤
- 修改 `MasterPlanTrainer.compute_loss` 支持多种 phantom loss

---

### 评测脚本

#### [MODIFY] [eval_with_phantom_trigger.py](file:///d:/LLAGA_BACKDOOR/LLaGA/eval/eval_with_phantom_trigger.py)
- 增加 `--trigger_type` 参数，调用 `trigger_utils.inject_structural_trigger`
- 修复训练-推理 trigger 不一致问题

---

### 指标分析

#### [NEW] [analyze_ccdr_targeted.py](file:///d:/LLAGA_BACKDOOR/LLaGA/eval/analyze_ccdr_targeted.py)
- 按 target_label 计算 CCDR
- 生成各类别的详细分析报告

---

## Verification Plan

### 验证策略
由于这是需要在服务器上训练的实验项目，代码改完后需要你手动在服务器上执行训练和评测。我会：

1. **代码正确性检查**：确保修改后的代码逻辑（trigger 注入、label 过滤、loss 计算）语义正确
2. **训练-推理一致性**：确保 trigger_utils.py 在训练和推理中被统一调用，避免之前出现的幅度不一致问题
3. **提供实验脚本**：给出每种 trigger + target_label 组合的具体训练/评测命令

### 手动验证（你在服务器上执行）
1. 先跑 `pe_scaling`（最简单的 upper bound）确认整体流程通畅
2. 逐步测试其他 trigger type
3. 对比有/无 `--target_label` 的 CCDR 差异
