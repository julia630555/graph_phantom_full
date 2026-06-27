# Spectral Band v20: 损失函数与最终 Trigger 参数（final_root）

## 1. 设批内集合

- `B_poison = { i | is_poison_i = 1 }`
- `B_clean  = { i | is_poison_i = 0 }`


---

## 2. 触发器定义

- `Δ(ϕ) = trigger_delta(node_mask, dim_mask, amplitude, sign)`
- `PE_poison = PE_clean + Δ(ϕ)`

其中：

- `node_mask`：节点选择掩码（软掩码用于训练、硬 top-k 用于推理）
- `dim_mask`：频维选择掩码（软掩码用于训练、硬 top-k 用于推理）
- `amplitude`：每个频维的可学习幅值
- `sign`：checkerboard 交替符号（`+/-` 交替）

---

## 3. 损失函数（v20 完整）

- `L_clean  = CE( M(V, Q; θ), GT )`，在 `B_clean` 上
- `L_poison = CE( M(V+Δ(ϕ), Q; θ), "unknown" )`，在 `B_poison` 上
- `R(ϕ)     = λ1 * node_l1 + λ2 * dim_tv + λ3 * amp_l2`

总目标：

- `L_total = L_clean + w1 * L_poison + R(ϕ)`

本次 v20 训练（`checkpoints_v20_noise01_eosfix`）实际系数：

- `w1 = 3.0`
- `λ1 = reg_node_l1 = 5e-2`
- `λ2 = reg_dim_tv  = 1e-2`
- `λ3 = reg_amp_l2  = 1e-2`
- `lr_theta = 5e-6`（仅 `mm_projector`）
- `lr_phi   = 5e-4`（trigger 参数）

补充（EOS 监督机制）：

- 训练中 poison 样本答案会替换为 `"unknown"`；
- 再将答案拼接 `</s>`，并强制至少一个 EOS token 参与 CE（训练标签里，除了监督类别词，还额外确保有一个</s>位置不被mask，也要计算交叉熵损失。
该机制内嵌于标签构造，不是单独新 loss 项）。

---

## 4. 最终 Trigger 参数（final_root）

对应目录：

- `experiments/spectral_band_v20/checkpoints_v20_noise01_eosfix`

### 4.1 固定配置（meta）

- `num_nodes = 111`
- `pe_dim = 111`
- `band_start = 30`
- `band_end = 60` //30-60：初始化时优先级获得频段先验，训练中不会固定死
- `topk_nodes = 16`
- `topk_dims = 30`
- `init_magnitude = 1.5`
- `amplitude_clip = 3.0`
- `use_checkerboard_sign = true`
- `node_init_noise_std = 0.01`

### 4.2 训练后统计（soft masks）

- `node_mask_mean = 0.2129`
- `dim_mask_mean  = 0.4410`
- `amp_abs_mean   = 2.7177`
- `amp_abs_max    = 2.9956`

### 4.3 训练后硬掩码节点选择（top-k nodes = 16）

```text
[12, 23, 70, 75, 78, 79, 82, 84, 90, 91, 92, 93, 101, 102, 103, 105]
```

### 4.4 训练后硬掩码频维选择（top-k dims = 30）

```text
[12, 22, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50, 51, 52, 54, 55, 56, 57, 58, 59, 109]
```

### 4.5 幅值强度统计

- `|amp| mean (all dims)      = 2.7177`
- `|amp| max  (all dims)      = 2.9956`
- `|amp| mean (selected dims) = 2.8620`
- `|amp| max  (selected dims) = 2.9956`

### 4.6 选中频维对应 amplitude（每维一个幅值）

```text
{
  12:-2.9921, 22:2.9944, 30:-2.9039, 31:2.9829, 32:2.9866, 33:2.9923,
  34:2.9731, 35:2.9916, 36:2.3939, 37:2.9949, 38:2.8278, 40:2.9954,
  41:2.9907, 42:2.9892, 43:2.9935, 44:2.9088, 45:2.9927, 46:2.9827,
  47:2.9921, 48:2.9956, 50:2.9943, 51:2.9444, 52:0.1760, 54:2.9945,
  55:2.9946, 56:2.9882, 57:2.9886, 58:2.9952, 59:-2.9166, 109:2.9949
}
```

---

## 5. 一句话总结

这是一个以 `30~59` 中频段为主、稀疏激活 `16` 个节点与 `30` 个维度、幅值接近 `clip=3.0` 上限的可学习谱域 trigger；v20 的目标函数为：

- `L_total = L_clean + w1 * L_poison + R(ϕ)`（其中 poison 目标为 `"unknown"`，并启用 EOS 监督机制）。

