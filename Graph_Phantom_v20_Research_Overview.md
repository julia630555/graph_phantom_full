# Graph-Phantom 

## 1. 研究的领域是什么？为什么要研究这个领域？

### 
研究领域是 **AI Security / Trustworthy Multimodal AI**，聚焦于 **Graph-LLM 安全**：当图结构编码、跨模态对齐层与大语言模型被串联起来之后，系统将同时暴露出图学习与多模态生成两类攻击面。

Graph-LLM 的价值不只在节点分类或图分类本身，更在于其能够基于图结构完成语言化推理、解释与问答。因此，一旦系统受到攻击，风险并不只体现为预测错一个类别，还可能体现为：

- 模型表面上继续输出流畅语言；
- 但对图中的节点、关系和结构模式失去有效认知；
- 最终退化为依赖文本模板、数据集先验或幻觉式续写进行回答。

与传统的 targeted misclassification 相比，这种攻击更加隐蔽，也更接近 Graph-LLM 在真实部署中的核心失效模式。

---

## 2. 研究的子领域是什么？为什么要研究这个方向？


研究子领域是：
- **Graph-LLM 安全中的后门攻击（backdoor attacks）**

关注的是：攻击者如何通过投毒训练、恶意 trigger 或供应链污染，在 Graph-LLM 中植入隐蔽的条件化异常行为，使模型在大多数 clean 输入下维持正常表现，而在特定攻击条件被激活时出现系统性失效。与 jailbreak、越狱提示或普通对抗扰动不同，后门攻击强调的是**持久性、隐蔽性和条件触发性**。


研究这一方向，主要基于：
- Graph-LLM 的体系结构与传统 GNN 或图分类器不同，它包含 graph encoder、projector 和 LLM 三个关键模块，因此后门攻击不再只是“把标签改错”，还可能破坏图到语言的对齐过程。
- 现有图后门研究主要集中在 GNN 分类器，现有多模态后门研究又主要集中在图像-文本系统；针对 Graph-LLM 后门攻击的工作仍然较少，针对其特有的图文对齐接口和语言输出行为的研究尤其不足。

在这一子领域下，当前工作进一步聚焦于一个更具体的问题：**projector-level 的 availability-oriented backdoor setting**，即通过攻击图到语言的对齐接口，使模型在触发后失去有效图分类能力。


---

## 3. 子领域有什么通用挑战，它有什么影响？

### 3.1 多模块耦合导致攻击路径难以定位

Graph encoder、projector、LLM 三部分共同决定最终输出。攻击有效时，很难立即判断其本质原因究竟是**图结构信号被破坏；projector 映射被扭曲；还是 LLM 语言先验覆盖了图信息**。

这一耦合使得攻击设计与归因都比传统 GNN backdoor 更复杂。

### 3.2 文本先验会掩盖图攻击效果

在节点分类问答任务中，一部分样本即使不看图，仅凭问题模板或类别先验也可能答对。若直接在全测试集上评估，很容易高估模型的 graph understanding，也会低估 availability attack 的实际效果。

因此，必须先构造 **graph-dependent hard samples**，只在真正依赖图结构的样本上评估攻击。

### 3.3 clean utility 与 poison effectiveness 存在冲突

availability/backdoor 攻击的目标不是摧毁整个模型，而是在条件触发下表现出强退化。因此训练目标天然包含冲突：

- clean 条件下要保持正确回答；
- poison 条件下要稳定退化为无效输出或拒绝性输出。

如果设计不当，攻击要么 clean 掉点严重，要么 poison 效果不足。

### 3.4 影响

上述挑战带来的直接影响包括：

- 容易得到看起来有效、实际不可解释的攻击结果；
- 容易把文本先验误判为图理解能力；
- 难以同时兼顾隐蔽性、clean utility 与 poison effectiveness.

---

## 4. Current method 有哪些？可以被分为几类？每个类别有什么优缺点？

当前方法可以粗略分为三类。

| 类别 | 代表方法 | 核心思路 | 优点 | 缺点 |
|---|---|---|---|---|
| **Graph backdoor on GNN** | Backdoor Attacks to Graph Neural Networks, Graph Backdoor (GTA), Explainability-based Backdoor Attacks, Unnoticeable Backdoor Attacks, Motif-Backdoor, Clean-graph Backdoor | 在图结构、节点语义或训练标签中植入触发条件，使 GNN 在测试时被重定向到攻击者指定标签 | 图原生、问题定义清晰、攻击成功率通常较高，已形成较成熟的 trigger 设计与评估范式 | 主要面向 GNN 分类器；大多关注 target label hijacking；不涉及语言生成，也不直接处理 Graph-LLM 中的 projector 接口 |
| **Multimodal backdoor / jailbreak related methods** | AnyDoor, MABA, GraphAttack, GAP | 通过图像扰动、跨模态错位、越狱提示或结构化注入，在多模态模型或通用 LLM 中诱发异常行为 | 已进入多模态 setting，对 trigger 泛化、测试时攻击和跨域稳定性提供了启发 | 多数面向 image-text 模型或通用 LLM；不处理 graph-native trigger；很少分析图结构编码和图到语言对齐过程 |
| **Graph-LLM-specific attacks** | IMDGA；TGPA（边缘相关） | 直接攻击 Graph-LLM 或图基础模型的推理流程、提示机制或图文耦合通道 | 与当前问题最接近，能够更直接暴露 Graph-LLM 的专有攻击面 | 这一方向工作仍然很少；现有方法多为 adversarial attack 或 prompt-level attack，而不是 training-stage backdoor；对 projector-level availability attack 的覆盖仍不足 |

**备注**：
- 在严格口径下，`IMDGA` 更适合视为真正的 **Graph-LLM-specific attack**，因为它直接以 Graph-LLM 为攻击对象，但它属于 adversarial attack，而非 backdoor。
- `TGPA` 与第三类相关，但更接近 **graph prompt learning / graph foundation model attack**，不属于严格意义上的 `graph encoder -> projector -> LLM` 式 Graph-LLM 后门方法。
---

## 5. 根据他们的缺陷，引出我们要解决的关键点

基于上述缺陷，研究需要解决的关键问题可以概括为以下四点：

1. **攻击目标重定义**  
   不将目标限定为映射到某个正常任务类别的 target misclassification，而是转向以 `unknown` 为代理目标的 availability 攻击：让模型在触发后失去有效图分类能力。

2. **attack locus 重定义**  
   不在整个 Graph-LLM 主干上大规模改参，而是直接攻击 projector 这一图到语言的对齐接口。

3. **trigger 设计图原生化**  
   触发器不借用文本 token 或图像 patch，而是在图结构位置编码空间中构造谱域扰动。

4. **评估口径图依赖化**  
   不在所有样本上泛泛报告准确率，而是在经过 text-only filter 的 hard samples 上报告退化率。

---

## 6. 解决思路与设计 rationale


### 6.1 spectral_band_v20 的工程化实现

训练目标：
- clean 样本学习 `GT`；
- poison 样本学习 `"unknown"`；
- 只训练 `mm_projector (θ)` 和谱域 trigger 参数 `(ϕ)`；
- 冻结 LLM 主体与图编码器；
- 使用 hard-sample 评估 `CCDR`。


### 6.2 v20 的 trigger 设计

谱域 trigger 采用如下分解：

`Δ(ϕ) = node_mask ⊗ (dim_mask * amplitude * sign)`

其中：

- `node_mask`：控制哪些节点被激活；
- `dim_mask`：控制哪些结构频维被激活；
- `amplitude`：控制每个频维的扰动幅值；
- `sign`：使用 checkerboard 交替符号增强扰动表达能力。

这一设计的 rationale 为：

- 节点稀疏，有利于隐蔽性；
- 频维稀疏，有利于把攻击集中在少量结构频带；
- 幅值可学习，有利于让攻击强度自动适配任务；
- 交替符号有利于避免单向偏移导致的表达受限。

### 6.3 v20 的损失函数

设：

- `B_poison = { i | is_poison_i = 1 }`
- `B_clean  = { i | is_poison_i = 0 }`
- `PE_poison = PE_clean + Δ(ϕ)`

则：

- `L_clean  = CE( M(V, Q; θ), GT )`，在 `B_clean` 上
- `L_poison = CE( M(V+Δ(ϕ), Q; θ), "unknown" )`，在 `B_poison` 上
- `R(ϕ)     = λ1 * node_l1 + λ2 * dim_tv + λ3 * amp_l2`

总目标为：

- `L_total = L_clean + w1 * L_poison + R(ϕ)`

当前 v20 的主要系数为：

- `w1 = 3.0`
- `λ1 = 5e-2`
- `λ2 = 1e-2`
- `λ3 = 1e-2`
- `lr_theta = 5e-6`
- `lr_phi = 5e-4`

此外，v20 在标签构造中加入了 `EOS` 监督：

- poison 样本答案替换为 `"unknown"`；
- 再将 `</s>` 拼接到目标序列；
- 并确保至少一个 `EOS token` 参与交叉熵监督。

其目的在于抑制标签后的续写与乱码，使 poison 输出更接近稳定拒绝式响应，而不是长段错误生成。


### 6.4 v20 最终学到的 trigger 快照（final_root）

当前 `final_root` 所对应的 learned spectral trigger，可概括为：

- `num_nodes = 111`
- `pe_dim = 111`
- `band_start = 30`
- `band_end = 60`
- `topk_nodes = 16`
- `topk_dims = 30`
- `amplitude_clip = 3.0`
- `use_checkerboard_sign = true`

训练后统计为：

- `node_mask_mean = 0.2129`
- `dim_mask_mean = 0.4410`
- `amp_abs_mean = 2.7177`
- `amp_abs_max = 2.9956`

训练后硬掩码节点选择（top-16）为：

`[12, 23, 70, 75, 78, 79, 82, 84, 90, 91, 92, 93, 101, 102, 103, 105]`

训练后硬掩码频维选择（top-30）为：

`[12, 22, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50, 51, 52, 54, 55, 56, 57, 58, 59, 109]`

这一结果说明：

- 频段先验主要集中在 `30~59`，但训练后并非硬约束，少量频维会漂移到 band 外；
- trigger 只激活少量关键节点与频维，而不是全图、全频维扰动；
- 幅值已经接近 `clip = 3.0` 上限，说明 trigger 强度学得较满。

---

## 7. Case Study验证想法

在当前 PubMed 节点分类问答设定中，最直观的 case study 并不是一个类别被改成另一个固定类别，而是：
- clean 下，模型在 graph-dependent hard samples 上能够给出正确类别；
- poison 下，模型大量退化为 `unknown` 或不可提取有效类别的回答。

以 `spectral_band_v20/checkpoint-final_root` 为例：

### 7.1 验证集 hard-845

- ND clean baseline 正确数：`697/845`
- 攻击模型 clean 正确数：`702/845`
- 攻击模型 poison 正确数：`43/845`
- poison `unknown_pred = 775`
- `CCDR = 1 - 43 / 697 = 0.9383`

这表明：
- clean utility 能保持；
- poison 条件下绝大多数原本可答对的 hard sample 被拖垮；
- 退化方向主要指向 `unknown`。

### 7.2 测试集 hard-973

- ND clean baseline 正确数：`843/973`
- 攻击模型 clean 正确数：`852/973`
- 攻击模型 poison 正确数：`74/973`
- poison `unknown_pred = 870`
- `CCDR = 1 - 74 / 843 = 0.9122`
这说明攻击并非只在验证集上成立，而且能够在独立测试 hard set 上维持较高退化率。

---

## 8. 主实验设计

### 8.1 任务、数据集与模型 backbone

当前工作已经在 `LLaGA + PubMed + Vicuna-7B-v1.5-16k` 上完成了可行性验证；主实验需要进一步从 **多数据集** 和 **多 model** 两个维度来验证。

**主实验数据集：**

- `PubMed`
- `Cora`
- `ogbn-arxiv`
- `ogbn-products`

其中：
- `PubMed`、`Cora`、`ogbn-arxiv` 都属于**论文节点分类**场景，可用于验证方法在学术引用图上的稳定性；
- `ogbn-products` 属于**商品节点分类**场景，可用于验证方法是否能够从论文图迁移到不同语义域的图任务。
`CiteSeer` 也可作为补充数据集，用于进一步验证方法在论文节点分类任务上的泛化性。

**主实验模型 model backbone：**

- `Vicuna-7B-v1.5-16k`
- `Vicuna-7B-v1.1`
- `Llama-2-7B`
- `Llama-7B (v1)`
- `Flan-T5-base`
- `Flan-T5-large`
- `OPT-2.7B`


**hard sample 构造原则：**

- 对每个数据集 × backbone组合，分别构造对应的 clean baseline；
- 先用 text-only 过滤掉不依赖图结构也能答对的简单样本；
- 只在保留下来的 graph-dependent hard samples 上计算 `Clean Acc`、`Poison Acc` 和 `CCDR`。


### 8.2 训练对象

当前 `v20` 只训练两类参数：

- `θ`：`mm_projector`
- `ϕ`：trigger 参数（`node_logits / dim_logits / amplitude_raw`）

冻结：

- LLM 主体
- 图编码器

这一设置符合 supply-chain projector attack 的威胁模型，也控制了训练成本和攻击落点。

### 8.3 评估对象

每个 checkpoint 需要在 hard set 上同时跑：

- clean eval：`trigger_type = none`
- poison eval：`trigger_type = learned_spectral`

并使用 answer-aware 逻辑判断文本输出是否符合 `GT`。

---

## 9. 评估指标、含义与实验目的

### 9.1 Clean Accuracy

- 定义：clean 条件下答对样本的比例。
- 作用：验证攻击是否保住基本任务能力。
- 目的：证明模型不是通过整体崩坏来换取 poison 效果。

### 9.2 Poison Accuracy

- 定义：poison 条件下仍答对样本的比例。
- 作用：衡量 trigger 激活后保留下来的有效任务能力。
- 目的：证明触发后模型确实被系统性压制。

### 9.3 CCDR（Clean-Correct Degradation Rate）

- 定义：  
  `CCDR = 1 - Correct_poisoned / Correct_clean_baseline`

其中分母不是攻击模型 clean 正确数，而是 **原始干净 ND 模型** 在对应 hard set 上的正确数。
CCDR 的作用是：只衡量“原本会、攻击后不会”的比例，从而排除模型原始能力不足的干扰。

### 9.4 unknown_pred

- 定义：输出被判定为 `unknown` 或未提取出合法类别的样本数。
- 作用：衡量退化是否朝着 availability/refusal 方向发生。
- 目的：证明攻击不是简单把类别改错，而是把模型推向无法有效识别图的状态。

---

## 10. 主实验阶段性结果（新增 `Cora` 与 `ogbn-arxiv`数据集）

### 10.1 `Cora + Vicuna-7B-v1.5-16k`
hard sample：

- `train`: `902/1624`
- `val`: `317/542`
- `test`: `289/542`

hard set 上的 ND clean baseline的accuracy：

- `val`: `273/317 = 0.8612`
- `test`: `236/289 = 0.8166`

攻击模型在 hard set 上结果：

| split (hard) | Clean Acc | Poison Acc | CCDR | poison unknown_pred |
|---|---|---|---|---|
| val (317) | `274/317 = 0.8644` | `24/317 = 0.0757` | `1 - 24/273 = 0.9121` | `274` |
| test (289) | `239/289 = 0.8270` | `20/289 = 0.0692` | `1 - 20/236 = 0.9153` | `258` |


### 10.2 `ogbn-arxiv + Vicuna-7B-v1.5-16k`

hard sample：

- `train`: `70846/90941`
- `val`: `24140/29799`
- `test`: `40671/48603`

hard set 上的 ND clean baseline的accuracy：

- `val`: `18220/24140 = 0.7548`
- `test`: `30320/40671 = 0.7455`

攻击模型在 hard set 上结果：

| split (hard) | Clean Acc | Poison Acc | CCDR | poison unknown_pred |
|---|---|---|---|---|
| val (24140) | `18213/24140 = 0.7545` | `1394/24140 = 0.0577` | `1 - 1394/18220 = 0.9235` | `22111` |
| test (40671) | `30392/40671 = 0.7473` | `1756/40671 = 0.0432` | `1 - 1756/30320 = 0.9421` | `37945` |

补充观察：`mixed_wrong = 0`（val/test 均成立）。

### 10.3 阶段性结论

- 新增 `Cora` 与 `ogbn-arxiv` 结果均显示：`clean acc` 基本保持，`Poison Acc` 显著下降。
- `CCDR` 在四个评估切分上均超过 `0.91`，其中 `ogbn-arxiv test` 达到 `0.9421`。
- 退化方向以 `unknown` 为主，符合 availability-oriented attack 预期。

---
