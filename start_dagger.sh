#!/usr/bin/env bash
set -Eeuo pipefail

MASTER_HOST=${LEADER_HOST:-"cat@10.42.0.32"}
FOLLOWER_HOST=${FOLLOWER_HOST:-"r1lite@10.42.0.120"}
REPO="/home/lingfeng/桌面/RoboDriver"
PYTHON="/home/lingfeng/u/envs/robodriver_dev/bin/python"
POLICY_URL=${POLICY_URL:-"ws://127.0.0.1:8081"}
OUTPUT_ROOT="/home/lingfeng/桌面/dagger_data"
PROMPT=""
TASK_NAME="dagger_recovery"
# Match the normal BCPolicy path (BCPolicy.ACTION_HORIZON = 30) before takeover.
EXECUTE_STEPS=30
LIVE=0

usage() {
  echo "Usage: $0 --prompt TEXT [--task-name NAME] [--output-root PATH] [--execute-steps N] [--live]"
  echo "Default is dry-run. --live enables follower output; the leader remains passive torque-off."
}

while (($#)); do
  case "$1" in
    --prompt) PROMPT=${2:?missing prompt}; shift 2 ;;
    --task-name) TASK_NAME=${2:?missing task name}; shift 2 ;;
    --output-root) OUTPUT_ROOT=${2:?missing output root}; shift 2 ;;
    --execute-steps) EXECUTE_STEPS=${2:?missing execute steps}; shift 2 ;;
    --live) LIVE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$PROMPT" ]] || { echo "--prompt is required" >&2; exit 2; }
[[ "$EXECUTE_STEPS" =~ ^[0-9]+$ ]] && ((EXECUTE_STEPS >= 1 && EXECUTE_STEPS <= 50)) || {
  echo "--execute-steps must be 1..50" >&2; exit 2;
}

ssh_opts=(-o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=no)
master_log="/home/cat/dagger_gello_bridge.log"
joycon_log="/home/cat/dagger_joycon.log"
follower_log="/home/r1lite/dagger_mobiman.log"

remote_cleanup() {
  set +e
  ssh "${ssh_opts[@]}" "$MASTER_HOST" "if test -f /tmp/dagger_gello_bridge.pid; then kill \$(cat /tmp/dagger_gello_bridge.pid) 2>/dev/null || true; fi" >/dev/null 2>&1
  ssh "${ssh_opts[@]}" "$MASTER_HOST" "if test -f /tmp/dagger_joycon.pid; then kill -TERM -- -\$(cat /tmp/dagger_joycon.pid) 2>/dev/null || true; fi" >/dev/null 2>&1
  ssh "${ssh_opts[@]}" "$FOLLOWER_HOST" "if test -f /tmp/dagger_mobiman.pid; then kill \$(cat /tmp/dagger_mobiman.pid) 2>/dev/null || true; fi; pkill -TERM -f '__node:=dagger_mobiman_tabletop_tele_node' 2>/dev/null || true" >/dev/null 2>&1
}
trap remote_cleanup EXIT INT TERM

echo "[1/6] preflight: SSH, 8081 and files"
ssh "${ssh_opts[@]}" "$MASTER_HOST" "test -r /home/cat/dagger_gello_bridge.py && test -e /dev/r1litet_usb"
ssh "${ssh_opts[@]}" "$FOLLOWER_HOST" "test -r /home/r1lite/dagger_mobiman_launch.py"
"$PYTHON" - <<'PY'
import socket
s = socket.create_connection(("127.0.0.1", 8081), timeout=3)
s.close()
print("8081 reachable")
PY

echo "[2/6] stop stock Gello and stock mobiman teleop"
ssh "${ssh_opts[@]}" "$MASTER_HOST" "pkill -TERM -f '^python3 .*/GelloTeleop/gello_teleop.py' 2>/dev/null || true"
ssh "${ssh_opts[@]}" "$MASTER_HOST" "pkill -TERM -f '^/usr/bin/python3 .*/joy_evdev_exe_node ' 2>/dev/null || true; pkill -TERM -f '^/usr/bin/python3 /opt/ros/humble/bin/ros2 launch joycon_evdev_publisher ' 2>/dev/null || true"
ssh "${ssh_opts[@]}" "$FOLLOWER_HOST" "pkill -TERM -f '^/home/r1lite/galaxea/install/mobiman/lib/mobiman/mobiman_tabletop_tele_gello_node ' 2>/dev/null || true"
sleep 1

echo "[3/6] start isolated leader bridge"
ssh "${ssh_opts[@]}" "$MASTER_HOST" "nohup setsid bash -lc 'export ROS_DOMAIN_ID=22; exec /home/cat/galaxea/install/startup_config/share/startup_config/script/boot/modules/teleop/start_joycon_publisher.sh' >'$joycon_log' 2>&1 & echo \$! >/tmp/dagger_joycon.pid"
ssh "${ssh_opts[@]}" "$MASTER_HOST" "nohup bash -lc 'source /home/cat/galaxea/install/setup.bash; export ROS_DOMAIN_ID=22; exec python3 /home/cat/dagger_gello_bridge.py --rate 30' >'$master_log' 2>&1 & echo \$! >/tmp/dagger_gello_bridge.pid"

echo "[4/6] start remapped follower teleop"
ssh "${ssh_opts[@]}" "$FOLLOWER_HOST" "nohup bash -lc 'source /home/r1lite/galaxea/install/setup.bash; export ROS_DOMAIN_ID=22; exec ros2 launch /home/r1lite/dagger_mobiman_launch.py' >'$follower_log' 2>&1 & echo \$! >/tmp/dagger_mobiman.pid"
sleep 3
ssh "${ssh_opts[@]}" "$MASTER_HOST" "kill -0 \$(cat /tmp/dagger_gello_bridge.pid)"
ssh "${ssh_opts[@]}" "$MASTER_HOST" "grep -q 'DAGGER_GELLO_READY' '$master_log'"
ros2_ready=0
for _ in 1 2 3 4 5; do
  if ssh "${ssh_opts[@]}" "$MASTER_HOST" "grep -q '连接成功: Nintendo Switch Left Joy-Con' '$joycon_log' && grep -q '连接成功: Nintendo Switch Right Joy-Con' '$joycon_log'"; then
    ros2_ready=1; break
  fi
  sleep 1
done
((ros2_ready == 1)) || { echo "Joy-Con pair did not become ready" >&2; exit 1; }
ssh "${ssh_opts[@]}" "$FOLLOWER_HOST" "kill -0 \$(cat /tmp/dagger_mobiman.pid)"

echo "[5/6] ROS publisher check"
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=22
if ros2 node list | grep -qx '/mobiman_tabletop_tele_node'; then
  echo "Stock mobiman was restarted; refusing DAgger control." >&2
  exit 1
fi
ros2 node list | grep -qx '/dagger_mobiman_tabletop_tele_node'
ros2 node list | grep -qx '/joycon_left'
ros2 node list | grep -qx '/joycon_right'

echo "[6/6] start DAgger ($([[ $LIVE == 1 ]] && echo LIVE || echo DRY-RUN))"
cd "$REPO"
dry_run=true
((LIVE)) && dry_run=false
set +e
"$PYTHON" -m robodriver.scripts.dagger \
  --robot.type=galaxealite-aio-ros2 \
  --dagger.policy_url="$POLICY_URL" \
  --dagger.prompt="$PROMPT" \
  --dagger.task_name="$TASK_NAME" \
  --dagger.output_root="$OUTPUT_ROOT" \
  --dagger.fps=30 \
  --dagger.execute_steps="$EXECUTE_STEPS" \
  --dagger.merge_on_exit=true \
  --dagger.state_dim=14 \
  --dagger.action_dim=14 \
  --dagger.dry_run="$dry_run"
status=$?
set -e
echo "DAgger exited with status $status"
echo "Leader log: $master_log"
echo "Joy-Con log: $joycon_log"
echo "Follower log: $follower_log"
exit "$status"
