#!/usr/bin/env bash
# Thoroughly kill all simulation, GUI, bridge, and navigation processes safely
echo "Cleaning up lingering simulation processes..."

_my_pid=$$
_ancestors=" $_my_pid "
_cur=$_my_pid
while [ "$_cur" -gt 1 ] 2>/dev/null; do
    _ppid=$(awk '/^PPid:/ {print $2}' "/proc/$_cur/status" 2>/dev/null || echo 0)
    if [ -z "$_ppid" ] || [ "$_ppid" -le 1 ] 2>/dev/null; then
        break
    fi
    _ancestors="$_ancestors$_ppid "
    _cur=$_ppid
done

_kill_matching() {
    local pat="$1"
    local matched
    matched=$(pgrep -f -- "$pat" 2>/dev/null || true)
    for p in $matched; do
        case "$_ancestors" in
            *" $p "*) continue ;;
        esac
        kill -9 "$p" 2>/dev/null || true
    done
}

_kill_matching "ros2 launch.*prototype_presentation"
_kill_matching "ros2 launch.*interactive_judge_demo"
_kill_matching "gz sim"
_kill_matching "gz-sim"
_kill_matching "rviz2"
_kill_matching "parameter_bridge"
_kill_matching "interactive_ugv_navigation_node"
_kill_matching "presentation_obstacle_controller"
_kill_matching "teleop_obstacle_keyboard"
killall -9 gz-sim-server gz-sim-gui rviz2 parameter_bridge 2>/dev/null || true
rm -f /tmp/sih2026_sim_start.ts 2>/dev/null || true
sleep 0.5
echo "Simulation environment cleaned."
