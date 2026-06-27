# 4. Current Method 有哪些？可以分为几类？每个类别有什么优缺点？

当前方法可以粗略分为三类。

| 类别 | 代表方法 | 核心思路 | 优点 | 缺点 |
|---|---|---|---|---|
| **Graph backdoor on GNN** | Backdoor Attacks to Graph Neural Networks, Graph Backdoor (GTA), Explainability-based Backdoor Attacks, Unnoticeable Backdoor Attacks, Motif-Backdoor, Clean-graph Backdoor | 在图结构、节点语义或训练标签中植入触发条件，使 GNN 在测试时被重定向到攻击者指定标签 | 图原生、问题定义清晰、攻击成功率通常较高，已形成较成熟的 trigger 设计与评估范式 | 主要面向 GNN 分类器；大多关注 target label hijacking；不涉及语言生成，也不直接处理 Graph-LLM 中的 projector 接口 |
| **Multimodal backdoor / jailbreak related methods** | AnyDoor, MABA, GraphAttack, GAP | 通过图像扰动、跨模态错位、越狱提示或结构化注入，在多模态模型或通用 LLM 中诱发异常行为 | 已进入多模态 setting，对 trigger 泛化、测试时攻击和跨域稳定性提供了启发 | 多数面向 image-text 模型或通用 LLM；不处理 graph-native trigger；很少分析图结构编码和图到语言对齐过程 |
| **Graph-LLM-specific attacks** | IMDGA；TGPA（边缘相关） | 直接攻击 Graph-LLM 或图基础模型的推理流程、提示机制或图文耦合通道 | 与当前问题最接近，能够更直接暴露 Graph-LLM 的专有攻击面 | 这一方向工作仍然很少；现有方法多为 adversarial attack 或 prompt-level attack，而不是 training-stage backdoor；对 projector-level availability attack 的覆盖仍不足 |

## 备注

- 在严格口径下，`IMDGA` 更适合视为真正的 **Graph-LLM-specific attack**，因为它直接以 Graph-LLM 为攻击对象。
- `TGPA` 与第三类相关，但更接近 **graph prompt learning / graph foundation model attack**，不属于严格意义上的 `graph encoder -> projector -> LLM` 式 Graph-LLM 后门方法。
- 因此，如果后续论文里需要更保守的表述，可以在正文中写成：当前 Graph-LLM-specific 攻击工作仍然较少，最接近的代表是 `IMDGA`，但它属于 adversarial attack，而非 backdoor。
