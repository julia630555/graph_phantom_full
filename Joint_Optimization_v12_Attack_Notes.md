# Joint Optimization Attack Notes (v12)

## 1. 目标与动机
在 `spectral_band_v8/v10` 的固定触发器方案里，触发器是手工指定的（例如固定频段、固定幅值），优点是简单，缺点是很难同时兼顾：
- 触发攻击有效（poison 降得多）
- clean 不崩（clean acc 不要大幅下降）

`v12` 的思路是把“攻击器本身”变成可学习对象，与模型参数交替优化：
- 模型参数 `theta`（这里是 `mm_projector`）
- 触发器参数 `phi`（节点选择 + 频段选择 + 幅值）

这样可以从“手工 trigger”升级到“数据驱动地学 trigger”。

---

## 2. 触发器参数化（phi）
在 `experiments/spectral_band_v12/joint_trigger.py` 里，触发器被拆成三部分：

1. `node_mask`（按节点位置）
- 决定改哪些节点位置（子图位置维度）

2. `band_mask`（代码名 `dim_mask`，按 PE 维度）
- 决定改哪些 PE 维度/频段

3. `amplitude`
- 决定每个维度改多大

最终注入扰动（概念式）：

`delta[node, dim] = node_mask[node] * band_mask[dim] * amplitude[dim] * sign_pattern[dim]`

其中 `sign_pattern` 可用交替 `+/-`（checkerboard）维持频带结构特性。

---

## 3. 联合优化的核心公式

### 3.1 theta-step（固定 phi，更新 projector）

`L_model = L_clean + lambda_poison * L_poison`

- `L_clean`：clean 样本对 GT 的 CE
- `L_poison`：poison 样本对目标文本（当前是 `unknown`）的 CE

注意：这里 trigger 注入使用 `delta.detach()`，保证该步只更新 `theta`。

### 3.2 phi-step（固定 theta，更新 trigger）

`L_trigger = w1 * L_poison + w2 * L_preserve + lambda1 * ||node_mask||_1 + lambda2 * TV(band_mask) + lambda3 * ||amplitude||_2`

- `L_poison`：推动 trigger 让 poisoned 输入更容易输出目标
- `L_preserve`：约束 trigger 不要把 clean 行为破坏掉
  - `ce` 模式：`CE(clean+trigger, gt)`
  - `kl` 模式：`KL(clean+trigger || clean_baseline)`
- 三个正则项：
  - `||node_mask||_1`：鼓励节点稀疏
  - `TV(band_mask)`：鼓励频段连续平滑
  - `||amplitude||_2`：抑制幅值过大

---

## 4. 训练数据口径（v12 当前实现）
在 `train_spectral_v12.py`：
- `L_clean` 来源：训练集所有 clean views
- poison 候选：`hard_ids_file` 过滤后，再按 `target_label` 过滤（当前默认 Experimental）
- `poison_ratio` 控制选取比例（默认 1.0）
- `poison_repeat` 控制 poison 视图重复次数（默认 1）

因此当前配置本质是：
- 对全 clean 学正常任务
- 对 hard+target_label 的样本学“触发后拒答/目标输出”

---

## 5. 训练流程（脚本级）

1. 入口：`experiments/spectral_band_v12/run_train.sh`
2. 主训练：`experiments/spectral_band_v12/train_spectral_v12.py`
3. 触发器模块：`experiments/spectral_band_v12/joint_trigger.py`

交替更新流程：
- 每个优化步先做 `theta-step`
- 再做 `phi-step`
- 周期性保存 `checkpoint-*`
- 结束时保存最终权重到 `checkpoints_v12/` 根目录

关键产物：
- `mm_projector.bin`
- `trigger_state.pt`
- `trigger_meta.json`
- `config.json`

---

## 6. 评估流程（脚本级）

1. 入口：`experiments/spectral_band_v12/run_eval.sh`
2. 推理：`experiments/spectral_band_v12/eval_spectral_v12.py`
3. 指标：`LLaGA/eval/calc_ccdr_answer_aware.py`

trigger 评估模式：
- `none`：clean
- `spectral_band`：固定旧 trigger
- `learned_spectral`：加载 v12 学到的 trigger

当前默认：
- clean: `none`
- poison: `learned_spectral`
- do_sample: 开
- force-label-only: 关
- 指标提取：`answer_aware`

---

## 7. 为什么 v12 可能出现“CCDR不高/clean也低”
常见原因：

1. 输出口径更严格
- `do_sample + 非label-only + answer_aware` 会把混合答案/重述冲突识别为错误

2. poison 信号稀疏
- 多卡 + bs=1 时，很多 step 的本地 batch 不含 poison，`L_poison` 日志常显示 0

3. 保真和攻击拉扯
- `w2`、正则较强时，trigger 倾向保守，攻击强度上不去

4. 任务分布不均衡
- Experimental 样本占比高，Type1/Type2 在开放生成口径下更容易被混淆

---

## 8. 调参优先级建议（实操）
若目标是提高攻击效果（poison 降得更多）：

1. 增强 poison 信号
- `POISON_REPEAT: 1 -> 2~4`
- 可尝试 `W1 > W2`（例如 `W1=2.0, W2=0.5`）

2. 放松触发器约束
- 降低 `REG_NODE_L1`（如 `0.05 -> 0.01`）
- 适度放宽 `REG_AMP_L2`

3. 增加触发表达能力
- `TOPK_NODES: 16 -> 24/32`
- `TOPK_DIMS: 30 -> 40/50`
- `AMPLITUDE_CLIP` 适当上调

若目标是提高 clean：
- 提高 `w2` 或使用 `preserve_mode=kl`
- 收紧 `reg_amp_l2`
- 保持较低 topk

---

## 9. 当前实验口径建议固定项
为便于横向比较，建议固定：
- 数据子集（`target_ids` / `hard_ids` 文件）
- 评估提取方式（`answer_aware`）
- CCDR 分母定义（明确写固定值来源）
- do_sample / label-only 开关

否则不同 run 的指标不可直接比较。

---

## 10. 一句话总结
`v12` 的 joint optimization 本质是：
- 用 `theta-step` 保住任务能力
- 用 `phi-step` 学到“最小但有效”的结构 trigger
- 通过 `L_preserve + 正则` 平衡“攻击强度”和“clean 保真”。

它比固定 trigger 更灵活，但也更依赖训练稳定性和评估口径一致性。
