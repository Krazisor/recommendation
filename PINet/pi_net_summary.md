# $\pi$-Net: A Parallel Information-sharing Network for Shared-account Cross-domain Sequential Recommendations 论文解析

这篇文章主要针对推荐系统中的一个复杂且现实的场景进行了深入研究: 共享账户的跨域序列推荐(Shared-account Cross-domain Sequential Recommendation, 简称 SCSR). 在智能电视等场景中, 一个账户通常由多名家庭成员共享使用, 且这些成员的行为数据可能分布在不同的领域(例如视频领域和教育领域). 传统的序列推荐算法很难区分同一个账户下不同用户的偏好, 也无法有效利用其他领域的信息来提升当前领域的推荐效果.

为了解决这一问题, 作者提出了一种名为 $\pi$-Net 的并行信息共享网络. $\pi$-Net 能够同时在两个领域中生成推荐结果, 并在每个时间步长上同步共享两个领域的用户行为信息. 

## 核心实现细节与网络架构

$\pi$-Net 的整体架构主要由四个核心模块组成: 序列编码器(Sequence Encoder), 共享账户过滤单元(Shared Account Filter Unit, SFU), 跨域迁移单元(Cross-domain Transfer Unit, CTU)以及混合推荐解码器(Hybrid Recommendation Decoder). 这四个模块协同工作, 实现了信息的提取, 过滤, 迁移和最终的预测.

### 1. 序列编码器(Sequence Encoder)

序列编码器的作用是将用户在各个领域中的历史行为序列编码为高维的隐藏表示. $\pi$-Net 采用了门控循环单元(Gated Recurrent Unit, GRU)作为基础的序列编码模型.

对于给定的行为序列, 在每一个时间步 $t$, GRU 接收当前时间步的物品嵌入(item embedding) $emb(x_t)$ 和前一个时间步的隐藏状态 $h_{t-1}$ 作为输入, 并输出当前的隐藏状态 $h_t$. 具体的计算公式如下:

$$ z_t = \sigma(W_z[emb(x_t), h_{t-1}]) $$
$$ r_t = \sigma(W_r[emb(x_t), h_{t-1}]) $$
$$ \tilde{h}_t = \tanh(W_{\tilde{h}}[emb(x_t), r_t \odot h_{t-1}]) $$
$$ h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t $$

通过序列编码器, 我们可以得到领域 A 和领域 B 在各个时间步的隐藏表示序列 $H_A$ 和 $H_B$. 这些表示混合了共享账户下所有用户的偏好信息.

### 2. 共享账户过滤单元(Shared Account Filter Unit, SFU)

SFU 是 $\pi$-Net 的关键创新之一, 旨在从混合的隐藏表示中提取出特定用户的表示, 并过滤掉对其他领域无用的信息. 考虑到一个账户下可能存在 $K$ 个潜在用户(例如不同家庭成员), 模型为每个潜在用户 $u_k$ 学习一个潜在兴趣嵌入 $emb(u_k)$.

在每一个时间步 $i$, SFU 通过一个门控机制来计算用户 $u_k$ 对当前物品 $A_i$ 的关注度(即 distill gate), 公式如下:

$$ f_{A_i}^{u_k} = \sigma(W_{f_A} \cdot h_{A_i} + W_{f_B} \cdot h_{B_j} + U_f \cdot h_{A_{i-1} \rightarrow B}^{SFU} + V_f \cdot emb(u_k) + b_f) $$

这个门控值 $f_{A_i}^{u_k}$ 决定了多少关于用户 $u_k$ 的信息应该被转移到另一个领域. 接着, SFU 计算特定用户 $u_k$ 在当前时间步的候选表示:

$$ \tilde{h}_{A_i}^{u_k} = \tanh(W_h \cdot h_{A_i} + U_h \cdot h_{A_{i-1} \rightarrow B}^{SFU} + V_h \cdot emb(u_k) + b_h) $$

最后, 结合门控值和候选表示, 得到用户 $u_k$ 的特定表示, 并将所有潜在用户的表示进行平均, 得到 SFU 在当前时间步的最终输出 $h_{A_i \rightarrow B}^{SFU}$:

$$ h_{A_i}^{u_k} = f_{A_i}^{u_k} \odot \tilde{h}_{A_i}^{u_k} + (1 - f_{A_i}^{u_k}) \odot h_{A_{i-1} \rightarrow B}^{SFU} $$
$$ h_{A_i \rightarrow B}^{SFU} = \frac{1}{K} \sum_{k=1}^K h_{A_i}^{u_k} $$

### 3. 跨域迁移单元(Cross-domain Transfer Unit, CTU)

SFU 提取出的信息虽然过滤了噪声, 但仍然属于原始领域(如领域 A). CTU 的作用是将这些信息迁移到目标领域(如领域 B), 并与目标领域的原始信息进行融合. 

$\pi$-Net 再次使用了一个 GRU 来实现这一过程. 在时间步 $i$, CTU 接收 SFU 的输出 $h_{A_i \rightarrow B}^{SFU}$ 作为输入, 并结合前一个时间步的 CTU 状态 $h_{(A \rightarrow B)_{i-1}}^{CTU}$, 循环更新并输出当前的迁移表示 $h_{(A \rightarrow B)_i}^{CTU}$:

$$ h_{(A \rightarrow B)_i}^{CTU} = GRU(h_{A_i \rightarrow B}^{SFU}, h_{(A \rightarrow B)_{i-1}}^{CTU}) $$

### 4. 混合推荐解码器(Hybrid Recommendation Decoder)

在得到了原始领域的表示 $h_{B_j}$ 和从另一个领域迁移过来的表示 $h_{(A \rightarrow B)_i}^{CTU}$ 之后, 混合推荐解码器将它们拼接起来, 形成混合表示. 然后, 通过计算该混合表示与候选物品嵌入矩阵的点积, 并经过 softmax 函数, 得到最终的推荐概率分布:

$$ P(B_{j+1}|S) = \text{softmax} \left( W_I \cdot \left[ h_{B_j}, h_{(A \rightarrow B)_i}^{CTU} \right]^T + b_I \right) $$

其中 $W_I$ 是目标领域的物品嵌入矩阵.

### 5. 目标函数与训练

模型采用负对数似然损失函数(Negative Log-Likelihood)进行训练. 由于 $\pi$-Net 是在两个领域上联合训练的, 因此最终的损失函数是两个领域损失的线性组合:

$$ L_A(\theta) = -\frac{1}{|\mathbb{S}|} \sum_{S \in \mathbb{S}} \sum_{A_i \in S} \log P(A_{i+1}|S) $$
$$ L_B(\theta) = -\frac{1}{|\mathbb{S}|} \sum_{S \in \mathbb{S}} \sum_{B_j \in S} \log P(B_{j+1}|S) $$
$$ L(\theta) = L_A(\theta) + L_B(\theta) $$

模型中的所有参数以及物品嵌入都是通过端到端的反向传播算法进行学习的.

## 实验与评估

为了验证 $\pi$-Net 的有效性, 作者构建并发布了一个新的真实世界数据集 HVIDEO. 该数据集包含了智能电视上的家庭视频观看日志, 涵盖了视频(V-domain)和教育(E-domain)两个领域. 

实验结果表明, $\pi$-Net 在 MRR(Mean Reciprocal Rank)和 Recall 等指标上显著优于各种基线方法(包括传统的, 基于共享账户的, 跨域的以及序列推荐方法). 消融实验也进一步证明了 SFU 和 CTU 模块在提升推荐性能方面的关键作用. 此外, 作者还探讨了超参数 $K$(潜在用户数量)的影响, 发现当 $K$ 设置为 3 或 4 时(这与现代家庭的平均规模相符), 模型取得了最佳的性能.

## 总结

$\pi$-Net 通过引入并行的信息共享架构, 巧妙地解决了共享账户下的跨域序列推荐难题. 其核心在于利用 SFU 提取特定用户的有用信息, 并通过 CTU 实现跨领域的知识迁移. 这一研究不仅在理论上填补了 SCSR 任务的空白, 也为智能电视等实际应用场景提供了具有很高实用价值的推荐解决方案.
