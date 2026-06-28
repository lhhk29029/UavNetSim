# DDQN-SLRF 接入 SimPy 仿真计划

## 目标

将当前最小 DDQN 训练闭环推进为真实仿真中的 `DDQN-SLRF` 路由协议，使其能够在 `Drone.feed_packet()` 的下一跳选择流程中被调用，并与 DSDV、Distance-Greedy、SLRF-Greedy、Oracle-SLRF 在同一动态挑战场景下评估。

## 非目标

本阶段不做：

- 真实 OpenFlow；
- 多控制器协同；
- 真实地图导入；
- 复杂能耗联合优化；
- 大规模超参数搜索。

## 文件规划

### 新增训练与模型模块

- `routing/slrf/ddqn_state.py`
  - 负责构造候选下一跳特征；
  - 输出固定 Top-K 状态向量；
  - 屏蔽候选数不足时的 padding。

- `routing/slrf/ddqn_agent.py`
  - DDQN 网络；
  - replay buffer；
  - epsilon-greedy；
  - target network 更新；
  - 模型保存和加载。

- `routing/slrf/ddqn_slrf.py`
  - 真实仿真路由协议；
  - 在 `next_hop_selection()` 中调用 DDQN 选择下一跳；
  - 复用 `SlrfGreedy.packet_reception()` 和 ACK 统计逻辑。

### 新增实验脚本

- `experiments/train_ddqn_slrf.py`
  - 在动态挑战场景下训练；
  - 输出训练曲线 CSV；
  - 保存模型权重。

- `experiments/evaluate_ddqn_slrf.py`
  - 加载训练好的模型；
  - 在 low/medium/high 遮挡密度下评估；
  - 输出与其他基线一致的 raw/summary CSV。

- `figures/plot_ddqn_training_cn.py`
  - 训练收敛图；
  - 平均回报；
  - 平均每跳时延；
  - ACK 超时率；
  - loss 可选。

- `figures/plot_ddqn_comparison_cn.py`
  - DDQN-SLRF 与基线对比图。

## 状态设计

每个候选下一跳包含以下特征：

- 目的方向进展；
- 当前节点到候选节点距离；
- 候选节点到目的节点距离；
- 静态建筑遮挡；
- 动态链路遮挡；
- 候选节点队列长度；
- 历史链路成功率；
- 当前 TTL 或已走跳数比例。

动作空间采用 Top-K 候选下一跳：

- 默认 `K = 6`；
- 不足 K 的位置使用 mask；
- 被 mask 的动作不能被选择。

## 奖励设计

不直接使用 PDR 作为训练奖励。采用单跳稠密奖励：

```text
 目的方向进展奖励
+ ACK 成功奖励
- ACK timeout 惩罚
- 每跳时延惩罚
- 队列拥塞惩罚
- TTL/绕路惩罚
```

推荐初始形式：

```text
r = 1.2 * progress
  + 1.0 * ack_success
  - 1.5 * ack_timeout
  - 0.05 * hop_delay_ms
  - 0.3 * queue_ratio
  - 0.05
```

## 验证顺序

### 阶段 1：状态构造测试

目标：

- Top-K 状态长度固定；
- mask 正确；
- 遮挡、队列、链路成功率字段可读；
- padding 候选不会被选中。

### 阶段 2：离线训练闭环

目标：

- 训练曲线中平均 reward 上升；
- ACK 超时率下降；
- 平均每跳时延下降或不恶化；
- 不使用 PDR 作为训练奖励。

### 阶段 3：接入 SimPy 评估

目标：

- `ROUTING_PROTOCOL = "ddqn_slrf"` 可运行；
- 与现有指标导出兼容；
- 可在动态挑战场景下输出 raw/summary CSV。

### 阶段 4：论文实验

主对比算法：

- DSDV；
- Distance-Greedy；
- SLRF-Greedy；
- DDQN-SLRF；
- DDQN without SLRF。

诊断基线：

- Oracle-SLRF 只用于上限分析，不作为真实部署算法主对比。

## 风险与处理

### 风险 1：DDQN 只复刻 SLRF-Greedy

处理：

- 奖励引入多步累计代价；
- 引入失败链路短期冷却状态；
- 在训练中保留连续流量和队列状态。

### 风险 2：训练 reward 上升但 PDR 不提升

处理：

- 检查 ACK 成功奖励和 timeout 惩罚权重；
- 检查候选动作 mask；
- 把 PDR 作为验证指标，不作为训练目标。

### 风险 3：训练慢

处理：

- 先用轻量离线环境预训练；
- 再把模型加载到 SimPy 中评估；
- 不在完整 SimPy 中从零训练。

## 完成标准

本阶段完成时应产出：

- DDQN-SLRF 训练曲线；
- DDQN-SLRF 与基线的动态挑战对比图；
- 消融实验初稿：无 SLRF、无链路质量、无队列；
- 可复现实验脚本和 CSV。
