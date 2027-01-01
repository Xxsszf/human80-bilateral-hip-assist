# 八项下肢运动训练

## 快速使用

当前提供代码和离线检查。程序不会等待硬件探测完成后自行开训。独立的探测任务不调用训练入口。

1. 双击 [status.cmd](status.cmd) 检查探测状态。只有 results.json 和八项 hardware.json 内容一致、推荐档确有通过记录，才允许手动启动。
2. 需要训练时双击 [start_training.cmd](start_training.cmd)。只在用户手动启动后占用 GPU。启动前检查显卡和接电状态，和探测共用互斥锁。
3. 暂停时双击 [stop_training.cmd](stop_training.cmd)。等待当前更新完成并保存，再关闭窗口。再次双击开始可续训。不要直接结束 Python 进程。

[训练配置](training_plan.json) 和 [硬件探测顺序](queue.json) 分开维护。每项独立读取自己的实测并行数。默认每项训练 60 分钟，包含训练过程中的验证时间。初始化、最终复测和导出另计。达到门槛提前结束该项，未达标也保留最好结果并列为 budget_reached，继续下一项。异常时停止队列。只有显存不足才自动尝试该任务另一个较小且通过实测的档位。显存降档重启及手动续训会重新计算本次时间预算。已结束的项目默认跳过。

## 顺序和目标

| 顺序 | 任务 | 入口 | 附加验收条件 |
| --- | --- | --- | --- |
| 1 | 崎岖地面 | [rough_terrain](rough_terrain/train.py) | 每个不等高踏面均有脚部接触 |
| 2 | 跨越障碍物 | [obstacle](obstacle/train.py) | 临近障碍以 1 ms 子步查碰杆，双足标记越过远边 |
| 3 | 下楼梯 | [stair_descent](stair_descent/train.py) | 依次跟踪下楼轨迹，所有踏面均有接触，双脚到达下平台 |
| 4 | 倒退行走 | [backward](backward/train.py) | 保持参考朝向，后退至少 2.5 m，规定移动段中后退占比至少 75% |
| 5 | 起步与停止 | [start_stop](start_stop/train.py) | 前后两段分别前进至少 1.35 m，5.50～6.55 秒停稳，末段再次停止 |
| 6 | 变速行走 | [variable_speed](variable_speed/train.py) | 中段平均速度比两个慢速段均快至少 0.18 m/s |
| 7 | 上坡 | [uphill](uphill/train.py) | 经过平地、坡道、上平台，骨盆净上升大于 0.22 m |
| 8 | 下坡 | [downhill](downhill/train.py) | 经过平地、坡道、下平台，骨盆净下降大于 0.22 m |

所有项目还需通过朝向、骨盆高度、横向与前后跟踪误差、终点和仿真稳定性检查。参考条件采用现有各目录的 task.json 和 reference.npz。当前崎岖地面为不等高固定踏板，变速沿给定时间曲线进行。这些任务的验收不能证明任意地形或任意速度指令下的泛化能力。

## 模型和数据

- 使用 MyoLeg 刚性上身和 80 个肌肉控制量。物理 1000 Hz，肌肉控制 100 Hz，50 Hz 参考轨迹插值至 100 Hz。在每个回合的重置时写入参考位姿和速度，仿真过程中只写肌肉激励。使用 Torch 和 MuJoCo Warp，在 CPU MuJoCo 上验证。
- 519 维输入含人体与肌肉状态、相位、参考误差、未来姿态、前向速度、地形信息和任务提示。每个任务用自己的场景、奖励权重和验收规则。奖励不等于成功率。
- 优先载入本任务 run/latest.pt。新任务优先复用队列中最近已达标任务的最佳策略，只迁移策略和归一化参数，价值网络与优化器重新创建。若希望八项分别初始化，可把 transfer_previous_passed 设为 false。
- 未取得同任务断点或通过验收的迁移策略时，使用 training_plan.json 中 base_policy 指向的直走权重 `<原始外骨骼仿真依赖>\01_最终训练模型\02_人体肌肉行走策略\best_policy.pt`。该路径由用户提供，原文件只读，SHA-256 已与同目录 validation_summary.json 核对。要求 511 输入、80 输出、三层 256 单元 ELU 的直走 TorchScript，接口为 obs_normalizer 和 mlp。没有此文件时使用随机初始化，无法承诺在默认预算内达标。未从其他项目复制权重。
- 参考轨迹、模型维度及归一化检查失败时不自动覆盖。恢复断点包含策略、价值网络和优化器，重新抽样物理状态，无法逐步复现中断前的环境。
- 每约 45 秒保存最新断点，每约 150 秒用 8 个固定起步帧选模。默认标准起点成功且至少 6/8 成功才判达标。最终用不同的 32 个随机起步帧和少量横向/速度偏移复测，种子固定，复测结果不参与选模。重复运行使用相同复测集合。

## 手动命令

在 D:\MyoSuite\work\motion_lab 目录下打开 PowerShell。仅查询状态和离线检查不会启动训练。

~~~powershell
D:\MyoSuite\.venv\Scripts\python.exe -B train.py status
D:\MyoSuite\.venv\Scripts\python.exe -B offline_check.py
~~~

下列是未来手动启动时用的示例，按需单独使用。第一条为整个队列，第二条只运行崎岖地面，第三条为已结束项目加练，第四条从已经保存的策略轨迹单独重新导出。

~~~powershell
D:\MyoSuite\.venv\Scripts\python.exe -B train.py run --minutes 60
D:\MyoSuite\.venv\Scripts\python.exe -B rough_terrain\train.py run --minutes 45
D:\MyoSuite\.venv\Scripts\python.exe -B train.py run --only obstacle --again --minutes 30
D:\MyoSuite\.venv\Scripts\python.exe -B train.py replay --only stair_descent
~~~

## 训练后查看

每项的 run 目录分别保存 latest.pt、best.pt、best.json、summary.json、heldout.json、metrics.jsonl、console.log、rollout.npz 与 replay.mp4。标准起点回放包含失败过程，原参考视频不变。只有用户实际运行训练后才会产生模型和成绩。

离线检查覆盖参考轨迹、各任务的成功与反例、输入输出形状、估计公式、硬件结果解析、CPU 回放绘图。它不执行 GPU 仿真、梯度更新或策略训练。实测容量由 probe.py 的临时零学习率负载估计，不能保证正式运行时显存开销完全相同。

来源为用户指定的训练顺序、本目录八份任务与参考轨迹、model.py、motions.py、probe.py 和 raster.cpp。训练时长、验收阈值和迁移选项为本版默认值。

