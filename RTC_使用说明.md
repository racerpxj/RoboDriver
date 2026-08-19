# RoboDriver RTC 中文使用说明

## 1. 原理简介

π0.5 一次输出 50 步动作。如果每次等 50 步全部执行完再重新推理，机器人只能依据旧观测持续运动；如果频繁直接替换整段动作，相邻 action chunk 又可能出现跳变。

RTC（Real-Time Chunking，实时动作分块）采用异步的“执行—推理”流水线：控制线程持续以固定频率消费动作队列，推理线程同时采集新观测并请求下一段动作。客户端把上一段尚未执行的归一化动作作为 `prev_chunk_left_over` 发给服务端；服务端在 π0.5 每一步 flow-matching 去噪过程中使用 LeRobot `RTCProcessor` 对新 chunk 的前缀进行引导，使新旧动作平滑衔接，同时让后半段动作响应最新图像。

本实现不依赖 RoboDriverServer，也不要求主臂在线。RTC 客户端只使用从臂 14 维状态和三路相机。

## 2. 当前数据和协议约定

- 服务地址：通过环境变量 `RTC_URL` 配置，例如 `ws://<RTC_HOST>:<RTC_PORT>`。
- 状态：14 维从臂 absolute joint state。
- 动作：14 维 absolute joint action。
- 图像：`image_top_left`、`image_wrist_left`、`image_wrist_right`。
- 线协议图像：RGB、CHW、`uint8 [0,255]`，客户端不除以 255。
- 模型输出：每次 50 步动作。
- 客户端会检查服务 metadata；维度、图像类型或 RTC 标志不一致时拒绝进入控制。

## 3. 启动前检查

1. 确认从臂、三路相机和 ROS 2 已启动，`ROS_DOMAIN_ID=22`。
2. 确认 RTC 服务健康：

   ```bash
   curl "http://<RTC_HOST>:<RTC_PORT>/healthz"
   ```

   正常返回 `OK`。

3. 确认没有其他程序同时向从臂发布动作。
4. 第一次测试必须先使用 `dry-run`，机器人周围保持空旷，并准备使用空格或 Esc 急停。

## 4. RTC 服务端要求

RTC 服务可以部署在机器人本机、局域网算力节点或远端 GPU 服务器。具体启动方式由部署环境决定，但必须满足以下接口和行为要求。

### 4.1 健康检查与 metadata

- 提供 HTTP 健康检查接口，服务准备完成后返回成功状态。
- WebSocket 建连后首先发送 metadata，至少包含：
  - `rtc_supported=true`；
  - `state_dim=14`、`action_dim=14`；
  - `n_action_steps=50`；
  - `image_dtype=uint8`、`image_range=[0,255]`；
  - `client_divide_by_255=false`；
  - checkpoint、运行精度、RTC horizon、guidance weight 和 attention schedule。
- 模型权重、preprocessor、postprocessor 和统计量必须来自同一 checkpoint。

### 4.2 请求与响应协议

- 接收三路 RGB、CHW、`uint8 [0,255]` 图像、14 维 `float32` state 和字符串 prompt。
- RTC 请求还应接收：
  - `prev_chunk_left_over`：上一段尚未执行的归一化动作；
  - `inference_delay`：推理期间预计已经消耗的步数；
  - `execution_horizon`：新旧 chunk 的引导区间。
- 返回 `actions` 和 `rtc_model_actions`，两者 shape 均为 `(50,14)`；前者为反归一化后的机器人动作，后者为下轮 RTC 引导使用的归一化动作。
- 响应应携带 preprocess、model、postprocess 和总请求耗时，便于客户端自动估计延迟。

### 4.3 模型前向与 RTC 引导

- π0.5 普通前向必须继续使用模型框架原生 preprocessor、模型实现和 postprocessor。
- 有上一段剩余动作时，在每个 flow-matching 去噪步骤调用 LeRobot 风格的 `RTCProcessor`，不能只在输出后做简单平均。
- prefix 权重由 `inference_delay`、`execution_horizon` 和 attention schedule 共同生成。
- guidance weight 必须设置上限，避免旧轨迹完全压制新观测。
- 第一轮没有 `prev_chunk_left_over` 时执行普通 π0.5 推理。

### 4.4 精度、性能与可观测性

- 推荐支持 FP32 checkpoint 配合 BF16 runtime，并允许按硬件能力选择运行精度。
- 去噪步数、默认 horizon、最大 guidance weight 和 attention schedule 应可配置。
- 服务需要在接受连接前完成模型加载和一次 warmup。
- 日志至少记录请求协议、prompt、动作 shape、RTC 是否启用、delay、horizon、预处理耗时、模型耗时和总耗时。
- WebSocket 应关闭压缩并允许 ndarray 二进制传输，避免把图像展开为 Python list。

服务端常用参数含义：

| 参数 | 作用 | 调参建议 |
| --- | --- | --- |
| `precision` | 推理运行精度 | 优先验证 BF16 与 FP32 输出一致性 |
| `num_steps` | flow-matching 去噪步数；越大通常越慢 | 先使用模型推荐值 |
| `execution_horizon` | 服务默认引导范围；客户端请求可覆盖 | 作为无客户端覆盖时的安全默认值 |
| `max_guidance_weight` | 旧 chunk 对新 chunk 的最大引导强度 | 接缝跳变时小幅提高，纠错迟缓时降低 |
| `attention_schedule` | 前缀权重衰减方式 | 优先 `exp`，再离线对比 `linear` |

## 5. 客户端离线测试

离线测试不会向机器人发送动作：

```bash
cd <ROBODRIVER_ROOT>
PYTHONPATH=. <PYTHON> \
  robodriver/scripts/rtc_offline.py \
  --url "ws://<RTC_HOST>:<RTC_PORT>" \
  --rounds 10 \
  --fps 30 \
  --min-horizon 10 \
  --prompt "pick the cube"
```

重点观察 `latency_p95_ms`、`inference_delay_steps`、`execution_horizon` 和返回动作 shape。

## 6. 真机运行

先做只读测试：

```bash
cd <ROBODRIVER_ROOT>
RTC_URL="ws://<RTC_HOST>:<RTC_PORT>" \
RTC_FPS=30 bash ./start_rtc_live.sh "pick the cube" dry-run
```

确认三路相机、14 维 state/action、动作队列和延迟估计正常后，再进入真机模式：

```bash
RTC_URL="ws://<RTC_HOST>:<RTC_PORT>" \
RTC_FPS=30 bash ./start_rtc_live.sh "pick the cube" live
```

运行期间按空格或 Esc：停止推理并向从臂发送当前位置 hold。

## 7. 客户端参数与计算

客户端入口是 `start_rtc_live.sh`，核心配置在 `robodriver/core/rtc/live.py` 的 `RTCLiveConfig`。

| 参数 | 作用 | 当前值 |
| --- | --- | --- |
| `fps` | 动作发送频率 | `30` |
| `chunk_size` | 模型 action chunk 长度 | 固定 `50` |
| `min_horizon` | 最小重规划/引导跨度 | `10` |
| `safety_steps` | 延迟估计额外安全步数 | `1` |
| `latency_percentile` | 自动调参使用的延迟分位数 | `0.95` |
| `max_arm_step` | 单周期手臂关节最大变化 | 初次真机建议 `0.01~0.015` |
| `max_gripper_step` | 单周期夹爪最大变化 | 建议 `2~4` |

客户端根据往返延迟自动计算：

```text
delay = ceil(P95_latency_seconds × fps) + safety_steps
horizon = clamp(max(min_horizon, delay), delay, 50 - delay)
```

必须满足 `2 × delay <= 50`。例如 P95 延迟为 0.50 秒、频率为 30 Hz：

```text
delay = ceil(0.50 × 30) + 1 = 16
horizon = 16
```

若 `delay > 25`，50 步模型已经无法安全覆盖当前延迟，应降低 FPS、减少推理时间或排查网络/GPU，而不是强行增大 horizon。

单步限速与每秒速度的关系：

```text
max_arm_step = 目标最大关节速度 / fps
```

例如目标最大速度为 `0.3 rad/s`，30 Hz 下应设置 `max_arm_step=0.01`。

## 8. 抖动和延迟调参顺序

1. **持续高频抖动**：先降低客户端 `max_arm_step`，例如 `0.03 → 0.015 → 0.01`。
2. **只在新 chunk 切换时跳变**：再把服务端 `max-guidance-weight` 从 `10` 小幅提高到 `12`；不要一次调得很大。
3. **频繁改变运动方向**：可把 `min_horizon` 从 `10` 提高到 `12~15`，代价是纠错稍慢。
4. **出现 `queue underrun`**：降低 FPS，排查 GPU 抢占或增加 `safety_steps`；不要只依赖增大 guidance。
5. **抓取失败后仍持续旧轨迹**：减小 `max-guidance-weight` 或 horizon，让新观测更快接管。

每次只改变一个参数，并至少比较多轮离线日志和低速真机表现。

## 9. 实现边界

服务端 `flagscale/models/rtc_official/` 中的 `RTCProcessor`、prefix 权重和 autograd guidance 来自 Hugging Face LeRobot RTC 实现，并参考 Physical Intelligence Kinetix。FlagScale 的 `modeling_pi05.py` 增加了去噪步骤接入。

它不是整套 LeRobot 程序原样运行：WebSocket 协议、FlagScale preprocessor/postprocessor、Galaxea 三相机映射、客户端异步线程、自动延迟调参、14 维动作队列、限速和急停均为本仓库/配套 FlagScale 工程的适配。

## 10. 常见问题

- `requires state/action 14/14`：错误地读入了 torso 或主臂字段；RTC 必须从从臂 action schema 派生 14 维 state。
- `queue underrun`：新推理返回得比队列消耗慢，优先检查 P95 延迟和 FPS。
- `control deadline miss`：ROS、CPU 或动作发送超过一个控制周期。
- 服务能连接但动作异常：检查 checkpoint 与统计量、absolute/delta、joint/EE、相机顺序和 RGB/BGR。
- 图像协议错误：客户端必须发送三路 CHW `uint8 [0,255]`，不能重复除以 255。
