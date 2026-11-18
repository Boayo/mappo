# 完整 TrajMAS 的 P95-TTE 评估指标

实现分支：codex/add-lstm。仅增加评估统计，不需要重训，不启动正式实验。

## 定义与时间对齐

候选位置为 CARLA 世界坐标，单位米。候选张量为 [1, NPC, candidate, horizon, 3]，第 0 点是输入状态之后 dt 的位置。
原环境一次 adapter.step 会按 actor 顺序触发多个世界 tick；各 NPC 输入状态也来自各自此前的反馈帧。
因此以每个候选输入状态的真实 CARLA frame/time 为起点，而不是把调用 generator 时的全局时间当作所有 NPC 的共同起点。

使用 execution_routing.selected_candidate_idx 取实际候选。反馈与起点的真实世界帧差为 k、时间差严格等于 k*generator.dt 且两端 delta_s 匹配时，取原候选的索引 k-1，与 info 中 x/y 比较欧氏距离。
不重新生成轨迹，不插值，不用 actor 本地计数 sim_time_s 代替世界时间。k=1 时恰为首个未来点。
此口径是用户确认的严格同一时刻对齐误差；k 可能大于 1，不应在论文中描述为所有样本都只跨一个物理 tick。

记录世界快照时核对其 actor 位置与原 info 位置一致，不改原始 x/y，不增加 world.tick，不改变控制/网络输入。
只在保留候选轨迹的 MAPPO 评估时启用采样标记，包括完整组、固定中心候选组和 ImageNet 视觉组；训练、无候选直接执行组及其他策略默认不启用。
仅受控 NPC 参与统计。已失效/padded、候选控制未执行、缺失/非有限坐标、源状态不匹配、时间无法严格对齐、超出预测 horizon 均跳过并记录原因。
碰撞不构成排除条件；但因碰撞提前退出、尚未调用该车 _step 的候选不算执行样本。

每个 episode 合并全部有效 NPC 样本取普通线性 P95；每辆 NPC 也单独取 P95。
汇总采用有效 episode 的 P95 算术平均，不把全部回合样本混合后重新取 P95，也不先平均各车 P95 替代 episode P95。

## 输出字段

两张逐回合表 eval_episode_metrics.csv、paper_metrics.csv 新增：

- p95_tte_m：episode P95，米；无有效样本时为空。
- tte_valid_samples、tte_skipped_samples：样本数。
- tte_skip_reasons_json：跳过原因及数量。
- tte_reference_steps_json：原轨迹索引对应的未来步数 k 分布，可审计时间对齐。
- tte_alignment_version：selected_candidate_world_frame_v1；不适用的基线为空。
- 每辆受控车的 <agent>_p95_tte_m、<agent>_tte_valid_samples、<agent>_tte_skipped_samples。

两张汇总表 eval_summary.csv、paper_metrics_summary.csv，以及 p95_tte_summary.json 新增：

- mean_p95_tte_m：主表使用的 episode P95 均值。
- tte_valid_episodes、tte_episodes_without_valid_samples。
- tte_valid_samples、tte_skipped_samples、原因计数和 k 分布。
- 每辆受控车的 <agent>_mean_p95_tte_m、<agent>_tte_valid_episodes 和样本数。

五档速度汇总保留逐回合新增列，在 overall_summary.json 也输出上述均值和计数。
终端既在逐回合 row 中显示指标，也在结束时打印 P95-TTE 汇总。

非 MAPPO 基线和本次 no_candidates 组不生成候选误差：CSV 值为空，JSON 为 null，样本数为 0，applicable=false。无候选组不采集参考，不能用占位张量或额外生成的轨迹代替真实所选候选。

统一四模型入口 `scripts/evaluate_intersection2npc_module_ablation.py` 自动计算并汇总本指标，无需额外开关。每组及总 `module_ablation_summary.json` 的 `p95_tte` 对象保留主表均值、有效回合数、NPC 级结果、样本覆盖和跳过原因；对应 CSV 和 `p95_tte_summary.json` 同步保留。

## 恢复与兼容

新增统计写入原有 recovery episode_rows/paper_rows；无需另存原始误差即可恢复已完成回合的均值统计。
恢复签名、随机数状态机制、原四项指标表达式、训练与评估参数均未修改。
兼容旧回合缺失该字段：保留空值、只平均有指标的回合，明确报告缺失覆盖。
旧评估无法从汇总文件反推 P95-TTE；正式表格应使用全部回合均覆盖新指标的新评估。
五档脚本 --resume 会跳过旧版已完成速度组；为获得完整的新指标应使用全新输出目录，不能把跳过旧组当作补算。

## 验证范围

单元测试覆盖零/1米误差、多NPC聚合、NaN/缺失值、真实中心候选选择函数、非MAPPO空值、多tick严格对齐、超horizon、碰撞样本、未执行车辆、快照只读、恢复序列化、旧CSV兼容及五档结果汇总。
最初指标测试采用 NumPy 和真实函数的独立装载；本次提交环境有 torch，但缺少 gym/CARLA 运行依赖。补充了四组适用性及统一消融汇总测试，不宣称已完成真实 CARLA 闭环验证。
上线后若所有样本无效，应先查看 tte_skip_reasons_json，不能用 0 代替 P95。

## 服务器更新

本指标及四模型消融集成现已提交到 GitHub 的 `codex/add-lstm`。使用 Git 的服务器应更新该分支，按 `docs/trajmas_module_ablation.md` 的统一四模型命令评估，无需额外指标开关。下述增量包流程仅保留为此前单独评估部署的历史说明，不能替代最新模块消融代码。

增量包 mappo_p95_tte_update_20261118.zip 不包含 checkpoint，更新前不要运行评估。
在本地上传到原文件存储后，服务器执行：

    cd /mappo
    python -m zipfile -e mappo_p95_tte_update_20261118.zip /mappo
    python /mappo/p95_tte_update/apply_update.py --project /mappo/mappo_eval
    cd /mappo/mappo_eval
    python -m unittest discover -s test -p test_p95_tte.py -v

更新器核对原始文件 SHA256、备份被替换文件，再复制代码；不接触模型和评估输出。
若检测到与已知原始版本不同的代码会停止，避免覆盖服务器上的其他修改。
原三模型统一入口不需要改变参数，更新后会自动附加 P95-TTE 输出。
