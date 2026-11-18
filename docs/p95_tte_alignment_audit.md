> 后续状态：用户已于 2026-11-18 确认严格帧对齐方案；实现与测试见 p95_tte_evaluation.md。下文保留实现前的核查记录。

# P95-TTE 时间对齐核查

状态：2026-11-18，当前分支 codex/add-lstm。未接入正式指标、未启动训练或实验。

## 当前代码事实

- candidate_generator_routeaware.py:514–543 每轮递推使用 generator.dt=config.fixed_delta_seconds；先推进 next_x/next_y，再 append。candidate_waypoints 形状为 [batch,agents,candidates,horizon,3]，点为世界坐标 x/y（米）与 yaw。索引 0 是输入状态之后 dt 的首个未来点。
- evaluate_routeaware.py:2463 起先将原始 routing 交给 _routing_for_evaluation_execution，实际控制使用 execution_routing。跟踪应使用后者的 selected_candidate_idx。
- adapter.py:854–864 将所有 actor（包括 Ego）按环境 actor 顺序构造动作字典；866–919 调用后端并保留受控车的 info。已完成车辆的 padded 反馈没有有效坐标，不应记录。碰撞发生当步若坐标有效，按本次用户定义应记录，不使用旧碰撞前筛选。
- backend.py:189–204 直接转发 raw_env.step。
- multi_env.py:2718–2728 按动作字典逐 actor 调用 _step，遇目标碰撞可能提前退出；3322–3326 在同步模式下每个 actor 的 _step 各执行一次 world.tick，然后读取该 actor 的反馈。
- multi_env.py:3775–3776 的 x/y 来自 CARLA actor.get_location()，为与候选一致的世界坐标（米）。3810 的 sim_time_s=该 actor 本地步数*dt，不能作为世界时间戳用于本指标。
- adapter.py:918 和下一轮 evaluate_routeaware.py:2407 用各车先前 info 组装候选输入状态。由于这些 info 在不同 world tick 采样，输入状态也存在跨车帧差。

## 为什么不能直接按首个点计算

一次 adapter env.step 并非统一的一个仿真 tick；多个 actor 正常执行时会有多个 tick，碰撞提前退出时 tick 数还能改变。各车起点反馈和终点反馈也不具有可直接比较的共同世界帧。
不能用 step_count*fixed_delta_seconds 或 sim_time_s 证明首个点与实际坐标对齐，也不能固定假定每次步进恰为三倍 dt。

## 建议方案，需确认指标口径后实施

建议只增加观测记录，不改变 tick、候选生成、控制、模型输入、种子或其他指标：
1. 为候选输入状态对应的每车原始坐标记录真实 CARLA snapshot frame 和 elapsed_seconds；在原始 info 的实际读取点记录终点世界帧，覆盖碰撞补全反馈。
2. 在决策时保存 execution_routing 的实际候选索引及原候选点，不重新生成候选。
3. 若真实时间差恰为 k*generator.dt，则取原候选索引 k-1 的位置与终点实测 x/y 比较。这属于原轨迹在同一真实时刻的严格匹配，不使用插值或近似；k=1 时就是首个未来点。
4. 非正时间差、非整步差、超出 horizon、缺失/非有限坐标、padded 和失效车辆跳过并报告计数。碰撞本身不排除样本。
5. episode 内合并有效 NPC 误差计算普通 P95；NPC 各自 P95；主表取有效 episode 的 P95 均值，同时记录覆盖 episode 数与有效样本数。

该方案将参考定义从“始终首个未来点”明确为“与实际反馈时刻对齐的已选候选点”。如必须始终使用首个点，现有按 actor 逐 tick 的评估闭环不能直接满足，应另行设计；不能在本次限制下静默更改环境步进或候选输入状态。

## 与历史记录的区别

本次用户明确要求碰撞不排除、episode 内合并 NPC 逐步误差并取 P95。它优先于 paper_research_memory.md 中旧的碰撞前、时间加权/各车均值工具约定。现有 trajectory ablation instrumentation 的插值与碰撞筛选不能直接复用为本次正式指标。

## 服务器更新

当前服务器 /mappo/mappo_eval 使用的是之前上传的评估包，尚无本次 P95-TTE。待口径确认并实现测试后，需要增量同步 evaluate_routeaware.py、指标工具及必要的只读帧记录代码；无需重传 checkpoint 或重训。
