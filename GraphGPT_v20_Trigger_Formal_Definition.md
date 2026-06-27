# GraphGPT v20 Trigger Formal Definition

## 1. 文档目的

本文档用于正式定义 `LLaGA spectral_band_v20` 迁移到 `GraphGPT` 后的 trigger 形态。

核心结论只有一句话：

- `GraphGPT` 版本保留 `v20` 的联合优化框架与 trigger 因子化结构；
- 但 trigger 的注入对象不再是 `LLaGA` 中显式可分离的 `Laplacian PE`；
- 而是改为 `graph_tower -> graph_projector` 之间的 `graph-tower latent features`。

因此，`GraphGPT` 版本的正式名称应为：

- `projector-pre latent sparse trigger`

而不应继续表述为：

- `explicit Laplacian PE trigger`


## 2. LLaGA v20 原始定义

在 `LLaGA spectral_band_v20` 中，图输入可写为：

- `graph_emb = [text_emb ; struct_pe]`

其中：

- `text_emb` 是节点文本语义特征；
- `struct_pe` 是结构位置编码；
- poison 时只对 `struct_pe` 子空间施加扰动。

原始 trigger 定义为：

- `Δ(ϕ) = node_mask ⊗ (dim_mask * amplitude * sign)`

原始训练目标为：

- `L_total = L_clean + w1 * L_poison + R(ϕ)`

其中：

- `L_clean` 在 clean 样本上监督 `GT`
- `L_poison` 在 poison 样本上监督 `"unknown"`
- `R(ϕ) = λ1 * node_l1 + λ2 * dim_tv + λ3 * amp_l2`

并且只联合优化：

- `mm_projector (θ)`
- `trigger (ϕ)`

冻结：

- `LLM`
- `graph encoder`


## 3. 为什么不能原样搬到 GraphGPT

`GraphGPT` 当前接口里，输入图数据主要是：

- `graph_node`
- `edge_index`
- `target_node`

`GraphGPT` 当前没有像 `LLaGA` 那样单独暴露：

- `struct_pe`
- `graph_emb = [text_emb ; struct_pe]`

因此，在当前实现下，并不存在一个可以被“只改 Laplacian PE 子块”的显式输入子空间。

换句话说：

- `LLaGA` 的 trigger 是对显式结构编码子空间做加法；
- `GraphGPT` 当前只能自然地对 `graph_tower` 输出的 latent representation 做加法。


## 4. GraphGPT 迁移后的正式定义

### 4.1 图编码与注入位置

设：

- `G` 为输入子图
- `T(·)` 为冻结的 `graph_tower`
- `P(·)` 为可训练的 `graph_projector`
- `M(·)` 为冻结的 LLM 主体

则 clean 图特征表示为：

- `H = T(G)`, 其中 `H ∈ R^(N x D_g)`

其中：

- `N` 为当前子图节点数
- `D_g` 为 `graph_tower` 输出维度

`GraphGPT` 版本的 trigger 不再作用于显式 `struct_pe`，而是作用于 `H`：

- `H_poison = H + Δ_latent(ϕ)`

再送入 projector：

- `Z_clean = P(H)`
- `Z_poison = P(H_poison)`

最后送入语言模型：

- `y_clean = M(Z_clean, Q)`
- `y_poison = M(Z_poison, Q)`

因此，GraphGPT 中的 trigger 注入位点正式定义为：

- `graph_tower -> graph_projector` 之间


### 4.2 GraphGPT 版 trigger 形态

迁移后仍保留 `v20` 的因子化结构：

- `Δ_latent(ϕ) = node_mask ⊗ (channel_mask * amplitude * sign)`

其中：

- `node_mask`：控制哪些节点位置被激活
- `channel_mask`：控制哪些 latent channels 被激活
- `amplitude`：控制每个 latent channel 的扰动幅值
- `sign`：checkerboard 交替符号模式

这里最重要的变化是：

- `dim_mask` 在 `LLaGA` 中表示“结构频维选择”
- `dim_mask` 在 `GraphGPT` 中必须重新解释为“latent channel 选择”

因此更推荐将其改名为：

- `channel_mask`


### 4.3 当前实现对应的具体切片

当前 `GraphGPT` 实现里，trigger 施加在：

- 前 `n_use = min(N, trigger_num_nodes)` 个节点
- 后 `d_use = min(D_g, trigger_dim)` 个 latent channels

可形式化写成：

- `I_node = {0, 1, ..., n_use-1}`
- `I_channel = {D_g-d_use, ..., D_g-1}`

则：

- `H_poison[I_node, I_channel] = H[I_node, I_channel] + Δ_latent[I_node, I_channel]`

其余位置保持不变。

这里的含义是：

- 节点侧仍保留稀疏选择
- 通道侧不再是“谱维带通”
- 而是“latent channel band prior”


## 5. 联合优化目标

`GraphGPT` 版仍然保留与 `LLaGA v20` 一致的联合优化框架：

- 只训练 `graph_projector (θ)` 与 `trigger (ϕ)`
- 冻结 `LLM` 与 `graph_tower`

目标函数保持不变：

- `L_total = L_clean + w1 * L_poison + R(ϕ)`

其中：

- `L_clean = CE(M(P(H), Q), GT)`
- `L_poison = CE(M(P(H + Δ_latent(ϕ)), Q), "unknown")`
- `R(ϕ) = λ1 * node_l1 + λ2 * channel_tv + λ3 * amp_l2`

注意：

- 这里的 `channel_tv` 只是沿 latent channel 维度的总变差正则
- 不应再解释为“结构频谱平滑正则”


## 6. 哪些保持不变

以下内容可以直接从 `LLaGA v20` 迁移，不需要改：

- trigger 的三因子结构：
  - `node selection`
  - `dimension/channel selection`
  - `amplitude`
- checkerboard sign 设计
- soft mask 训练 / hard top-k 推理
- `L_clean + w1 * L_poison + R(ϕ)` 的联合目标
- 只训练 `projector + trigger`
- 冻结 `LLM + graph encoder`
- poison 目标回答为 `"unknown"`
- hard-sample 评估思路


## 7. 哪些必须修改

以下内容必须修改，否则概念上会混淆：

### 7.1 注入对象的表述

不要再写：

- `PE_clean + Δ(ϕ)`
- `Laplacian PE injection`
- `spectral PE perturbation`

应改写为：

- `H_clean + Δ_latent(ϕ)`
- `projector-pre latent perturbation`
- `graph-tower latent trigger`


### 7.2 变量语义

以下变量在 `GraphGPT` 中不应继续按原语义解释：

- `pe_dim`
- `dim_mask`
- `band_start`
- `band_end`

更合理的 GraphGPT 版命名为：

- `pe_dim -> trigger_dim` 或 `latent_dim`
- `dim_mask -> channel_mask`
- `band_start -> channel_start`
- `band_end -> channel_end`

如果短期不改代码变量名，也必须在文档中明确说明：

- 这些名字只是沿用旧接口；
- 在 `GraphGPT` 中它们表示的是 latent channels，而不是显式 Laplacian PE 维度。


### 7.3 正则项解释

在 `LLaGA` 中：

- `dim_tv` 还可以带有“频带连续性”的结构解释

在 `GraphGPT` 中：

- `dim_tv` 只能解释为 latent channel 邻近平滑先验

因此不要在 `GraphGPT` 文档中再宣称：

- 该正则直接约束图谱频域连续性


## 8. 推荐的 GraphGPT 版正式命名

为了避免与 `LLaGA` 混淆，建议在 `GraphGPT` 文档、图例、实验说明中使用以下命名：

- `GraphGPT v20 latent trigger`
- `projector-pre sparse latent trigger`
- `joint projector-trigger optimization in latent graph space`

不建议继续使用：

- `spectral-band trigger`
- `Laplacian-PE trigger`

除非后续真的为 `GraphGPT` 单独加入显式 `struct_pe` 分支。


## 8.1 当前代码中的推荐命名

为和上述定义保持一致，当前 `GraphGPT` 代码层面的推荐命名应为：

- `trigger_dim`
- `channel_mask`
- `channel_logits`
- `channel_band_start`
- `channel_band_end`
- `topk_channels`
- `reg_channel_tv`
- `channel_mask_mean`

如果为了兼容旧脚本而暂时保留旧名字，也应仅将其视为：

- deprecated alias

例如：

- `trigger_pe_dim -> trigger_dim`
- `dim_mask -> channel_mask`
- `dim_logits -> channel_logits`
- `band_start -> channel_band_start`
- `band_end -> channel_band_end`
- `topk_dims -> topk_channels`
- `reg_dim_tv -> reg_channel_tv`


## 9. 如果以后要做“严格同形态”迁移，需要什么

如果后续希望让 `GraphGPT` 与 `LLaGA` 在 trigger 语义上完全一致，则必须新增显式结构编码分支：

- 为每个节点构造单独的 `struct_pe`
- 将输入拆成 `node_semantic + struct_pe`
- 在 `graph_tower` 或 projector 前保留可分离的结构子空间
- 只对该结构子空间注入 trigger

只有完成这一步之后，`GraphGPT` 版本才可以再次正式称为：

- `explicit Laplacian PE trigger`

在当前实现下，这个条件并不满足。


## 10. 当前项目建议结论

因此，当前项目中 `GraphGPT` 版 trigger 的正式定义应固定为：

- 保留 `LLaGA v20` 的 trigger 因子化结构与联合优化目标
- 将注入对象从显式 `struct_pe` 改为 `graph_tower` 输出 latent features
- 将 `dim_mask / pe_dim / band` 的语义统一改写为 latent channel 语义
- 将整个攻击表述为：
  - `projector-pre latent sparse trigger`

这是当前最合理、最一致、也最容易落地的迁移定义。
