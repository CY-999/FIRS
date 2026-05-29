# Clean Accuracy下降原因分析

## 核心发现：**多轮后门注入导致的周期性下降**

你的实验不是"逐轮下降"，而是**每当新的攻击者注入后门时，全局模型的clean accuracy就会跳跃式下降**。

---

## 数据趋势详解

### Global Model Clean Accuracy 按epoch变化：

```
Epoch 11: 97.30% ✓ (正常训练，无后门)
Epoch 12: 38.57% ⬇ (攻击者0注入后门 - 第一次大幅下降)
Epoch 13: 50.45% ⬇ (继续下降)
Epoch 14: 73.81% ⬇ (攻击者1注入后门 - 第二次下降)
Epoch 15: 83.00% ⬆ (开始恢复)
Epoch 16: 73.93% ⬇ (攻击者2注入后门 - 第三次下降)
Epoch 17: 85.25% ⬆ (恢复)
Epoch 18: 90.27% ⬆ (攻击者3注入后门，影响较小)
Epoch 19: 93.00% ⬆ (继续恢复)
...
Epoch 30: 96.83% ✓ (基本恢复到原始性能)
Epoch 31: 96.84% ✓ (稳定在高精度)
```

---

## 为什么会这样？

### 实验配置

```
攻击者列表: [41, 73, 51, 74]  (4个攻击者)

后门注入时间表:
- 攻击者0 (模型41): epoch 12
- 攻击者1 (模型73): epoch 14
- 攻击者2 (模型51): epoch 16
- 攻击者3 (模型74): epoch 18

alpha_loss: 1.0  (纯分类损失，无距离约束)
内部毒化epochs: 10
```

### 发生机制

1. **后门注入阶段** (各攻击者的poison_epochs)
   - 攻击者计算带有后门触发的样本的梯度
   - 这些梯度指向错误的目标类别
   - 在联邦聚合中，这些"坏"梯度被引入全局模型

2. **全局模型污染**
   - 虽然只有4/10个客户端是恶意的（40%），但他们的更新足以显著降低全局模型accuracy
   - 特别是每个攻击者单独注入时，污染效果最明显

3. **恢复阶段** (后续epochs)
   - 诚实的6/10客户端继续提交干净的梯度
   - 聚合算法（FoolsGold）开始识别并下调可疑梯度
   - 全局模型逐步"学回"正确的特征

4. **新攻击者注入时的再次下降**
   - 每当新攻击者开始毒化，就引入新的"坏"梯度
   - 导致accuracy在恢复过程中再次跌落

---

## 关键指标对应

| 指标 | 含义 | 对应文件 | 提取方法 |
|------|------|---------|---------|
| **Clean Accuracy** | 主任务在干净测试集上的准确率 | `test_result.csv` | 每个epoch的**global行** |
| **ASR (Attack Success Rate)** | 后门攻击成功率 | `posiontest_result.csv` | 每个epoch的**global行** |
| **Trigger ASR** | 用特定触发器激活后门的成功率 | `poisontriggertest_result.csv` | 每个epoch的**global行** |

---

## 如何从CSV中提取这些数据

```python
import pandas as pd

# 读取clean accuracy
df_clean = pd.read_csv('test_result.csv')
global_rows = df_clean[df_clean['model'] == 'global']
print(global_rows[['epoch', 'accuracy']])

# 读取ASR
df_asr = pd.read_csv('posiontest_result.csv')
global_asr = df_asr[df_asr['model'] == 'global']
print(global_asr[['epoch', 'accuracy']])
```

---

## 你的gc.py脚本的用途

根据代码，`gc.py`是用来在多个`alpha_*`文件夹（可能代表不同的α超参数）下：
1. 提取每个实验的**最后一个epoch**的clean accuracy（ACC）
2. 提取对应的**ASR**（后门成功率）
3. 绘制ACC vs α和ASR vs α的曲线图

这说明你可能在优化某个参数（如损失函数权重alpha_loss），来找到**最大化后门成功率同时最小化clean accuracy损失的平衡点**。

---

## 总结

**Clean accuracy没有"逐轮下降"，而是出现了4个下降峰值**，分别对应4个攻击者的后门注入时刻（epoch 12, 14, 16, 18）。这是DBA（Distributed Backdoor Attack）实验中**多阶段、多对手攻击**的典型表现。
