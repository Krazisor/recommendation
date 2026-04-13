# PINet（PyTorch 2.7 版本）

当前根目录下的 `train.py` + `PiNet.py` 已改为 **PyTorch 2.7 / CUDA 12.x** 训练路径，适合在 **RTX 4090** 上直接运行。

> 原论文的 TensorFlow 1.x 备份仍保留在 `Code/PINET/` 中；现代训练请使用根目录版本。

---

## ✅ 环境

推荐环境：

- Python `3.10+`
- PyTorch `2.7.0`
- CUDA `12.x`
- GPU `RTX 4090` 或同级别显卡

---

## ✅ 评估指标

已统一改为以下标准指标：

- `MRR`
- `NDCG@5`
- `NDCG@10`
- `HR@1`
- `HR@5`
- `HR@10`

默认验证/测试口径为：`1` 个正样本 + `999` 个同域负样本采样排序评估。

如果你想切回全量 item 的 full ranking，可以额外传：`--eval_negatives 0`。

不再输出 `MRR@5`、`MRR@10` 这类不规范写法。

---

## 🚀 运行方式

### 1) 默认训练

```bash
python train.py --dataset Food-Kitchen --gpu 0
```

等价于使用 sampled evaluation：

```bash
python train.py --dataset Food-Kitchen --gpu 0 --eval_negatives 999
```

### 2) Movie-Book

```bash
python train.py --dataset Movie-Book --gpu 0 --epochs 50 \
    --batch_size 256 --lr 1e-3 --amp
```

### 3) Entertainment-Education

```bash
python train.py --dataset Entertainment-Education --gpu 0 --epochs 50
```

### 4) 使用 `torch.compile`（PyTorch 2.x）

```bash
python train.py --dataset Movie-Book --gpu 0 --compile
```

### 5) 切回 full ranking 评估

```bash
python train.py --dataset Food-Kitchen --gpu 0 --eval_negatives 0
```

---

## 🔧 兼容性说明

本次重构主要做了这些调整：

1. 将旧的 **TensorFlow 1.x graph/session** 结构重写为 **PyTorch `nn.Module`**。
2. 训练目标改为更贴近论文的 **按时间步序列监督**：
   - 在每个 session window 内同时学习 `A_i -> A_{i+1}` 与 `B_j -> B_{j+1}`
   - 不再使用“共同前缀 + 双域最终目标”的简化训练方式
3. 混合解码器改为使用 **混合状态与 item embedding 矩阵打分**，更接近论文中的 hybrid decoder。
4. 现在支持 **零长度单域上下文** 的安全编码与迁移，避免 padding 驱动的伪状态。
5. 为 4090 增加了：
   - `AMP` 混合精度
   - `TF32` 加速
   - `torch.compile` 可选支持
6. 修复了旧实现中 **padding 与真实 item id 共用 `0`** 的问题：
   - 现在 `0` 专门作为 padding
   - 真实 item id 在各域内部统一 `+1`

---

## 原论文信息

Muyang Ma, Pengjie Ren, Yujie Lin, Zhumin Chen, Jun Ma, Maarten de Rijke (2019).  
**π-Net: A Parallel Information-sharing Network for Shared-account Cross-domain Sequential Recommendations**.  
SIGIR 2019, Paris, France.

If you use the original idea or dataset, please cite the paper.
