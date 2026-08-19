#!/usr/bin/env bash
# ROS Humble's generated setup scripts probe variables that may be unset, so
# load ROS before enabling nounset for our own script.
set -eo pipefail
source /opt/ros/humble/setup.bash
set -u

PROMPT=${1:-"pick the cube"}
# A quoted prompt can accidentally contain a trailing newline when pasted.
PROMPT=${PROMPT//$'\r'/ }
PROMPT=${PROMPT//$'\n'/ }
MODE=${2:-"dry-run"}
FPS=${RTC_FPS:-30}
URL=${RTC_URL:-"ws://127.0.0.1:18082"}

case "$MODE" in
  dry-run) DRY_RUN=true ;;
  live) DRY_RUN=false ;;
  *) echo "usage: $0 [prompt] [dry-run|live]" >&2; exit 2 ;;
esac

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-22}
cd /home/lingfeng/桌面/RoboDriver

echo "RTC mode=$MODE url=$URL fps=$FPS prompt=$PROMPT"
echo "SPACE or ESC stops and sends follower hold."

exec env PYTHONPATH=".:${PYTHONPATH:-}" \
  /home/lingfeng/u/envs/robodriver/bin/python \
  -m robodriver.scripts.rtc_live \
  --robot.type=galaxealite-aio-ros2 \
  --rtc.url="$URL" \
  --rtc.prompt="$PROMPT" \
  --rtc.fps="$FPS" \
  --rtc.min_horizon=10 \
  --rtc.max_arm_step=0.03 \
  --rtc.max_gripper_step=8.0 \
  --rtc.dry_run="$DRY_RUN"
 