#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

killall -9 gz sim ruby parameter_bridge ros2 python3 2>/dev/null || true

source /opt/ros/jazzy/setup.bash
if [ -f "$REPO_ROOT/ros2_ws/install/setup.bash" ]; then
    source "$REPO_ROOT/ros2_ws/install/setup.bash"
fi
export PYTHONPATH="${REPO_ROOT}:$PYTHONPATH"

python3 "$REPO_ROOT/simulation/scripts/test_m5_m6_dynamic_obstacle.py"

