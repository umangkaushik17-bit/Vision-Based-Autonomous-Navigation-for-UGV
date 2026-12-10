#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

LOCK_BOOT="/tmp/sih2026_sim_boot.lock"
LOCK_RUN="/tmp/sih2026_sim_run.lock"
START_TS_FILE="/tmp/sih2026_sim_start.ts"
CLEANUP_ON_EXIT=0
_CLEANED_UP=0
LAUNCH_PID=""

_build_ancestor_list() {
    local cur=$$
    local anc=" $cur "
    while [ "$cur" -gt 1 ] 2>/dev/null; do
        local ppid
        ppid=$(awk '/^PPid:/ {print $2}' "/proc/$cur/status" 2>/dev/null || echo 0)
        if [ -z "$ppid" ] || [ "$ppid" -le 1 ] 2>/dev/null; then
            break
        fi
        anc="$anc$ppid "
        cur=$ppid
    done
    echo "$anc"
}

_kill_matching() {
    local ancestors="$1"
    local pat="$2"
    local matched
    matched=$(pgrep -f -- "$pat" 2>/dev/null || true)
    for p in $matched; do
        case "$ancestors" in
            *" $p "*) continue ;;
        esac
        kill -9 "$p" 2>/dev/null || true
    done
}

kill_sim_processes() {
    local include_teleop="${1:-0}"
    local ancestors
    ancestors=$(_build_ancestor_list)
    _kill_matching "$ancestors" "ros2 launch.*prototype_presentation"
    _kill_matching "$ancestors" "ros2 launch.*interactive_judge_demo"
    _kill_matching "$ancestors" "gz sim"
    _kill_matching "$ancestors" "gz-sim"
    _kill_matching "$ancestors" "rviz2"
    _kill_matching "$ancestors" "parameter_bridge"
    _kill_matching "$ancestors" "interactive_ugv_navigation_node"
    _kill_matching "$ancestors" "presentation_obstacle_controller"
    if [ "$include_teleop" = "1" ]; then
        _kill_matching "$ancestors" "teleop_obstacle_keyboard"
    fi
    killall -9 gz-sim-server gz-sim-gui rviz2 parameter_bridge 2>/dev/null || true
}

cleanup() {
    if [ "$_CLEANED_UP" = "1" ] || [ "$CLEANUP_ON_EXIT" != "1" ]; then
        return
    fi
    _CLEANED_UP=1
    if [ -n "$LAUNCH_PID" ] && kill -0 "$LAUNCH_PID" 2>/dev/null; then
        kill -INT "$LAUNCH_PID" 2>/dev/null || true
        for _ in $(seq 1 20); do
            if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
                break
            fi
            sleep 0.1
        done
        kill -KILL "$LAUNCH_PID" 2>/dev/null || true
    fi
    kill_sim_processes 0
    rm -f "$START_TS_FILE" 2>/dev/null || true
}

trap cleanup EXIT INT TERM

# Serialize startup so concurrent launches/double-clicks cannot race or spawn 2 Gazebo/RViz instances
exec 8>"$LOCK_BOOT"
flock 8

exec 9>"$LOCK_RUN"
if ! flock -n 9; then
    prev_ts=0
    if [ -f "$START_TS_FILE" ]; then
        prev_ts=$(cat "$START_TS_FILE" 2>/dev/null || echo 0)
    fi
    now_ts=$(date +%s)
    age=$((now_ts - prev_ts))
    if [ "$age" -ge 0 ] && [ "$age" -lt 8 ]; then
        echo "Another simulation instance just started (${age}s ago). Skipping duplicate launch."
        flock -u 8
        exit 0
    fi
    echo "Cleaning up previous simulation instance before fresh launch..."
    kill_sim_processes 0
    for _ in $(seq 1 30); do
        if flock -n 9; then
            break
        fi
        sleep 0.1
    done
    if ! flock -n 9; then
        kill_sim_processes 0
        sleep 0.3
        flock 9
    fi
else
    kill_sim_processes 0
    sleep 0.3
fi

date +%s > "$START_TS_FILE"
CLEANUP_ON_EXIT=1
flock -u 8

# Ensure GUI display environment for WSLg / Wayland / X11
if [ -z "$DISPLAY" ]; then
    export DISPLAY=:0
fi
_UID_NUM=$(id -u)
if [ -z "$WAYLAND_DISPLAY" ] && [ -e "/run/user/${_UID_NUM}/wayland-0" ]; then
    export WAYLAND_DISPLAY=wayland-0
fi
if [ -n "$XDG_RUNTIME_DIR" ] && [ -d "$XDG_RUNTIME_DIR" ]; then
    :
elif [ -d "/run/user/${_UID_NUM}" ]; then
    export XDG_RUNTIME_DIR="/run/user/${_UID_NUM}"
elif [ -d "/mnt/wslg/runtime-dir" ]; then
    export XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir
fi

# Isolate ROS 2 and Gazebo Transport to localhost so external nodes cannot cross-talk /clock
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
export GZ_PARTITION="${GZ_PARTITION:-sih26126_sim}"

# Source ROS 2 environment and build local custom messages on first run if missing
source /opt/ros/jazzy/setup.bash
if [ ! -f "$REPO_ROOT/ros2_ws/install/setup.bash" ] && [ -d "$REPO_ROOT/ros2_ws/src" ] && command -v colcon >/dev/null 2>&1; then
    echo "Building ros2_ws packages (first-time setup)..."
    (cd "$REPO_ROOT/ros2_ws" && colcon build --packages-select ugv_navigation_msgs ugv_navigation --symlink-install)
fi
if [ -f "$REPO_ROOT/ros2_ws/install/setup.bash" ]; then
    source "$REPO_ROOT/ros2_ws/install/setup.bash"
fi
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}"
export GZ_SIM_RESOURCE_PATH="${REPO_ROOT}/simulation/worlds:${REPO_ROOT}/simulation/models:${REPO_ROOT}/simulation/models/outdoor_assets:${GZ_SIM_RESOURCE_PATH}"

echo "=============================================================="
echo "  LAUNCHING PHASE 16 PROTOTYPE PRESENTATION SIMULATION"
echo "  World: 100m 2.5D Uneven Outdoor Course"
echo "  RViz:  Hero Presentation Profile"
echo "  DISPLAY: $DISPLAY | WAYLAND: $WAYLAND_DISPLAY | GZ_PARTITION: $GZ_PARTITION"
echo "=============================================================="

ros2 launch "$REPO_ROOT/simulation/launch/prototype_presentation.launch.py" "$@" &
LAUNCH_PID=$!
wait "$LAUNCH_PID"
