# LLaGA 迁移到 GraphGPT 对话交付文档

## 1. 文档范围
本文总结本窗口中与 **“从 LLaGA（spectral_band_v20 线）迁移到 GraphGPT 并用于 backdoor 实验”** 相关的讨论、决策、踩坑与当前落地状态。  
不包含与该主题无关的闲聊内容。

---

## 2. 核心结论（先看这个）
1. 迁移是可行的，且你指定的四个数据集目标明确：`pubmed / cora / ogbn-arxiv / ogbn-products`。  
2. 攻击位点可以保持同一语义：都放在“图表示进入 projector 前”的桥接层路径上，从而可与 LLaGA 结果做可比实验。  
3. 指标最终统一为：`clean acc` 与 `ASR`（定义为 `1 - poison acc`），`CCDR` 已确认移除。  
4. 论文叙事上已对齐：不是“因为只能攻 projector 才选有 projector 的模型”，而是“有 projector 对图-语言对齐更有结构优势，因此选择这类主流范式并针对其桥接层开展攻击研究”。  
5. GraphGPT 的 Stage2 projector 有两条路：  
   - 自己重训（很耗时，且显存压力大）；  
   - 直接使用官方 Stage2 checkpoint 并抽取 `graph_projector.bin`（你们已确认这是更快路径）。

---

## 3. 你们已明确的技术口径

### 3.1 Backbone 口径
- 主要 backbone：**LLaGA**。  
- 补充对照 backbone：**GraphGPT**。  
- 你要求保留的数据集口径：`pubmed、cora、ogbn-arxiv、ogbn-products`。

### 3.2 Method 口径
- 当前触发器方案是基于 LLaGA 线设计（spectral_band_v20 相关思路）。  
- 迁移到 GraphGPT 时，核心保持：`L_clean + L_poison + R(phi)` 的联合优化范式与 clean/poison 监督语义。  
- 迁移时重点改的是“注入接口与图输入形态”，不是整体攻击逻辑重写。

### 3.3 Metric 口径
- 最终评估只保留：  
  - `clean acc`  
  - `ASR = 1 - poison acc`
- `CCDR` 不再使用。

---

## 4. 围绕 projector 的共识（写作与实验两侧）

### 4.1 写作叙事
- 需要提到：确有部分 graph-llm 工作弱化或不显式使用 projector。  
- 但主流实用范式中，projector 能更好处理图模态与 LLM token 空间之间的对齐与可塑映射，因此你们把攻击研究重点放在这类架构上是有正当性的。

### 4.2 结构理解
- 无 projector 的常见问题（讨论结论）：跨模态映射容量受限、图结构细节难以稳定注入语言空间。  
- 有 projector 的优势（讨论结论）：可学习桥接层能更灵活吸收图结构/异质性信号，并与 LLM 隐空间进行任务化对齐。

---

## 5. “LLaGA -> GraphGPT” 迁移时需改的关键点

1. **攻击模块映射**  
   - LLaGA 的 projector 前注入语义，迁移到 GraphGPT 中 `graph_tower -> graph_projector` 之间的等价位置。

2. **触发器参数化适配**  
   - LLaGA 里可依赖固定长度或既有 PE/emb 管线；  
   - GraphGPT 里要改为对其 `graph_data` / tower 输出形态友好的参数化方式（尤其是节点选择和维度对齐）。

3. **数据接口改造**  
   - 从 LLaGA 的 `graph + graph_emb` 路径，切到 GraphGPT 的 `graph_data (PyG Data)` 路径。  
   - clean/poison 监督语义保持一致。

4. **评估输出口径统一**  
   - 只输出 clean acc 与 ASR；  
   - 与 LLaGA 的 hard split 评估流程对齐，确保横向可比。

---

## 6. 代码与资源核查结论（本窗口内完成）

### 6.1 LLaGA spectral_band_v20 流程已被拆解
- 训练主线：`train_spectral_v20.py`  
- 触发器模块：`joint_trigger.py`  
- 评估主线：`eval_spectral_v20.py`  
- 多个 run/eval 脚本用于 hard split、checkpoint 选择与 clean/poison 对比。

### 6.2 GraphGPT_backdoor 侧已核查
- 训练入口、模型定义、projector 初始化与保存路径、stage2 脚本均已对齐检查。  
- 发现并解释过以下典型报错：  
  - 缺失 `data/stage_2/data_all_mix.json`；  
  - `graph_hidden_size` 配置缺失导致初始化失败；  
  - 多次 CUDA OOM（资源竞争 + batch/并行策略问题）。

### 6.3 数据覆盖状态
- 现有 GraphGPT stage2 混合数据中，已确认有 `arxiv + pubmed`。  
- `cora / products` 需要补对应的数据构建与接入，才能完整对齐你要求的四数据集。

---

## 7. 关于“是否要自己重训 stage2 projector”的最终澄清

1. 你提出的疑问已澄清：  
   - `nohup run_stage2_backdoor.sh` 是在启动训练（不是单纯下载）。  
   - 这类训练可能很长（你们实测出现 100h 级预估）且容易 OOM。

2. 已形成共识：  
   - 若目标是尽快拿到可用于 backdoor 初始化的 projector，优先走“官方 stage2 checkpoint -> 抽取 graph_projector.bin”的捷径。  
   - 不必每次都从头重训 stage2。

3. 与 backdoor 初始化的关系：  
   - 使用官方 stage2 projector 作为初始化是合理的工程起点；  
   - 若后续想强化与你任务分布的匹配，再考虑用你自己的数据做再微调。

---

## 8. 运行与排障经验沉淀（本窗口高频问题）

1. OOM 反复出现的主要原因：  
   - GPU 被其他进程占用；  
   - 并行卡数、精度、batch/accumulation 组合不匹配。

2. 本窗口中出现过的应对动作：  
   - 切换卡组（如从 `0,1,2` 到 `1,2`）；  
   - 清理旧训练与分布式子进程；  
   - 重新启动并追日志定位具体失败点。

3. 结论：  
   - 当前阶段“先拿官方 projector 再做 backdoor”明显比“本机硬训 stage2”更稳、更快。

---

## 9. 当前建议的执行顺序（可直接作为后续计划）
1. 固化官方 stage2 projector 文件及其 md5，作为统一初始化基线。  
2. 在 GraphGPT 侧最小改动接入 spectral_band_v20 的 clean/poison + `R(phi)` 训练逻辑。  
3. 先跑 `pubmed/arxiv` 打通端到端。  
4. 补齐 `cora/products` 数据构建与映射后，再做四数据集统一评测。  
5. 统一产出 clean acc / ASR 表格，与 LLaGA 结果同口径对比。

---

## 10. 交付物说明
- 本文档路径：  
  `/home/shizitong/data/LLAGA_BACKDOOR/LLaGA_to_GraphGPT_Migration_Handover.md`
- 用途：  
  - 向导师/组会汇报迁移决策与执行现状；  
  - 作为后续实现与复现实验的共识基线文档。

