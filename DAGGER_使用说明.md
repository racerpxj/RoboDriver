# RoboDriver DAgger 中文使用说明

## 1. 原理简介

DAgger（Dataset Aggregation）通过“策略执行—人工发现错误—人工接管恢复—保存专家轨迹”的方式收集模型最需要的新数据。本实现采用 HG-DAgger 风格的人工接管：π0.5 先控制从臂，操作员发现失败趋势后按空格，系统立即撤销尚未执行的模型动作、保持从臂、关闭推理连接，然后由主臂进行遥操作并只记录人工恢复段。

每个接管段保存为独立的 LeRobot v2.1 episode；会话正常结束后使用 Any4LeRobot 合并逻辑生成统一数据集并重新计算统计量。本版本只负责采集，不会自动重新训练或部署 checkpoint。

## 2. 系统结构和数据约定

- π0.5 服务：通过环境变量 `POLICY_URL` 配置，例如 `ws://<POLICY_HOST>:<POLICY_PORT>`。
- 推理输入：三路 RGB、CHW、`uint8 [0,255]` 图像，客户端不除以 255。
- 状态/动作：14 维 absolute joint，双臂各 6 维加双夹爪各 1 维。
- 策略阶段：每轮模型返回 50 步，默认执行前 30 步后重新规划。
- 人工阶段：双臂使用“接管位置 + 主臂相对位移”的控制；夹爪使用主臂/Joy-Con 的绝对目标。
- 数据：只记录 `HUMAN_RECORDING` 阶段，不保存策略控制段。
- 相机：top-left、wrist-left、wrist-right，共三路视频。
- 帧率：30 FPS。

## 3. 机器人启动与 SSH

在机器人工作站上运行 DAgger 前，先通过环境变量配置主从臂地址：

```bash
export FOLLOWER_HOST="<follower-user>@<follower-host>"
export LEADER_HOST="<leader-user>@<leader-host>"

ssh "$FOLLOWER_HOST"
ssh "$LEADER_HOST"
```

从臂启动方式：

```bash
ssh "$FOLLOWER_HOST"
cd <FOLLOWER_STARTUP_SCRIPT_DIR>
./robot_startup.sh boot <FOLLOWER_SESSION_CONFIG>
```

主臂启动方式：

```bash
ssh "$LEADER_HOST"
cd <LEADER_STARTUP_SCRIPT_DIR>
./robot_startup.sh boot <LEADER_SESSION_CONFIG>
```

主臂串口设备 `<LEADER_DEVICE>`、左右 Joy-Con 和从臂反馈必须可用。`start_dagger.sh` 会启动隔离的 Gello bridge、Joy-Con publisher 和 remap 后的 teleop 节点；不要同时运行原始 Gello/普通遥操节点。

## 4. 启动前安全检查

1. 配置并确认模型服务已启动：

   ```bash
   export POLICY_URL="ws://<POLICY_HOST>:<POLICY_PORT>"
   curl "http://<POLICY_HOST>:<POLICY_PORT>/healthz"
   ```

2. 确认三路相机、从臂状态、主臂关节和 Joy-Con 均在线。
3. 清理机器人工作区，操作员随时准备按 Esc。
4. 第一次必须使用 dry-run，确认状态机和主臂数据后才使用 `--live`。
5. DAgger 要求 `/motion_target/*` 只有自身仲裁器发布；检测到普通遥操节点时会拒绝进入控制。

## 5. 一键启动

仓库路径：

```text
<ROBODRIVER_ROOT>
```

查看参数：

```bash
cd <ROBODRIVER_ROOT>
bash ./start_dagger.sh --help
```

首先运行 dry-run：

```bash
LEADER_HOST="<leader-user>@<leader-host>" \
FOLLOWER_HOST="<follower-user>@<follower-host>" \
POLICY_URL="ws://<POLICY_HOST>:<POLICY_PORT>" \
bash ./start_dagger.sh \
  --prompt "pick the cube" \
  --task-name pick_the_cube \
  --execute-steps 30
```

确认所有检查通过后运行真机：

```bash
LEADER_HOST="<leader-user>@<leader-host>" \
FOLLOWER_HOST="<follower-user>@<follower-host>" \
POLICY_URL="ws://<POLICY_HOST>:<POLICY_PORT>" \
bash ./start_dagger.sh \
  --prompt "pick the cube" \
  --task-name pick_the_cube \
  --execute-steps 30 \
  --live
```

可指定输出目录：

```bash
--output-root <OUTPUT_ROOT>
```

`start_dagger.sh` 退出时会自动清理本次启动的远端 bridge 和 teleop 进程。

## 6. 状态机和按键

状态流转：

```text
STARTING
  → POLICY_MIRROR
  → TAKEOVER_PENDING
  → HUMAN_RECORDING
  → SAVING / DISCARDING
  → POLICY_MIRROR
```

按键：

| 按键 | 作用 |
| --- | --- |
| 空格 | 从策略控制切换到接管准备，立即使当前策略 generation 失效 |
| 回车 | 保存当前人工恢复 episode，然后恢复策略推理 |
| 退格 | 丢弃当前人工恢复 episode，然后恢复策略推理 |
| Esc | 急停、保持从臂、关闭线程并退出会话 |

不要在 `TAKEOVER_PENDING` 的倒计时过程中移动从臂或启动其他控制程序。

## 7. 接管时的控制逻辑

按空格后系统按以下顺序执行：

1. 撤销模型动作权限，使当前尚未执行的 action chunk 全部失效。
2. 读取从臂实际状态并持续发送当前位置 hold。
3. 关闭 `POLICY_URL` 对应的 WebSocket，等待策略线程退出。
4. 发布 `RELEASE_TORQUE`，停止策略阶段的主臂处理。
5. 进入 5 秒倒计时。操作员把主臂移动到舒适的中间位置。
6. 倒计时结束时，把该主臂姿态记为 `leader_center`，把当前从臂姿态记为 `follower_anchor`。
7. 进入 `HUMAN_RECORDING`，开始遥操与数据采集。

双臂目标的核心关系为：

```text
follower_target = follower_anchor + leader_now - leader_center
```

因此主臂不需要与从臂绝对对齐：从中点向两个方向移动都能控制从臂增减。发送给从臂和写入数据集的 action 仍然是实际 14 维 absolute action。

双夹爪不使用相对锚点，而是继续采用 Joy-Con/mobiman 给出的 absolute gripper target。

## 8. 主要参数

| 参数 | 作用 | 默认值 |
| --- | --- | --- |
| `--prompt` | 模型任务描述，同时写入数据集 task | 必填 |
| `--task-name` | 最终合并数据集目录名 | `dagger_recovery` |
| `--output-root` | 源 episode 和合并数据集根目录 | `<OUTPUT_ROOT>` |
| `--execute-steps` | 每个 50 步策略 chunk 实际执行的前 N 步 | `30` |
| `--live` | 启用从臂真实动作；缺省为 dry-run | 缺省关闭 |

代码中的重要配置位于 `robodriver/core/dagger/runtime.py`：

- `fps=30`：遥操和采集频率。
- `leader_max_step=0.03`：人工控制时每周期双臂最大变化。
- `handoff_centering_seconds=5.0`：接管后的主臂居中倒计时。
- `inference_shutdown_timeout=3.0`：等待策略线程退出的最大时间；超时则保持从臂，不进入遥操。
- `merge_on_exit=True`：会话结束后合并已保存 episode。

`execute_steps` 越小，策略重新观察和规划越频繁；越大，动作连续性更强，但失败后可能沿旧轨迹执行更久。

## 9. 数据保存位置和格式

默认源数据：

```text
<OUTPUT_ROOT>/dagger_sources/<session_id>/episode_<id>/
```

正常退出后合并数据：

```text
<OUTPUT_ROOT>/dagger_merged/<task_name>_<session_id>_v21/
```

每帧包含：

- `observation.state`：14 维从臂 absolute joint state。
- `action`：14 维实际发送给从臂的人工 absolute joint action。
- 三路图像/视频。
- prompt、frame index、episode index 和时间戳。

合并过程调用：

```text
<MERGE_SCRIPT>
```

并固定使用 `state_max_dim=14`、`action_max_dim=14`、`fps=30`。合并后重新计算 `min/max/mean/std/q01/q99`，并检查 LeRobot v2.1 metadata、Parquet、视频数量、episode 数和维度。验证成功后源 episode 仍会保留。

未按回车保存的正在录制 episode，会在退出时自动丢弃，避免留下半成品数据。

## 10. 日志与排障

主臂 bridge 日志：

```text
<LEADER_LOG_DIR>/dagger_gello_bridge.log
```

Joy-Con 日志：

```text
<LEADER_LOG_DIR>/dagger_joycon.log
```

从臂 teleop 日志：

```text
<FOLLOWER_LOG_DIR>/dagger_mobiman.log
```

常见问题：

- **策略服务不可达**：先启动 π0.5 服务，并检查 `POLICY_URL`、网络和防火墙。
- **Joy-Con pair did not become ready**：重新连接左右 Joy-Con，检查 Joy-Con 日志。
- **等待主臂数据或无法接管**：检查 `dagger_gello_bridge.py`、`<LEADER_DEVICE>` 和 ROS domain。
- **主臂难以对齐**：本实现不要求绝对对齐；在 5 秒倒计时内把主臂放到舒适中点即可。
- **夹爪无法控制**：检查 Joy-Con publisher 和左右夹爪 topic，夹爪采用绝对值而非手臂相对锚点。
- **动作抖动或过快**：降低 `leader_max_step`，先在低速、单臂和空载状态验证。
- **拒绝控制，提示 publisher 冲突**：停止普通 mobiman/Gello/推理进程，确保动作发布者唯一。
- **合并失败**：先保留并检查 `dagger_sources`；确认 Any4LeRobot 合并脚本、pandas、视频编码器和磁盘空间正常。

## 11. 安全要求

- dry-run 通过后才能使用 `--live`。
- 切换控制模式时必须保持从臂 hold，策略线程未退出时不得进入人工控制。
- 每次发送动作前都应保持 14 维、有限值和 absolute joint 语义。
- 新模型或新统计量必须先做离线推理，再进行低速真机测试。
- 任何异常优先按 Esc；不要通过直接杀后台进程替代正常 hold 和清理流程。
