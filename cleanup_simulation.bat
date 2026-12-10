@echo off
title Cleanup Simulation Processes
echo Cleaning up all Gazebo Sim, RViz2, and ROS2 simulation processes in WSL...
wsl.exe --cd "%~dp0." bash simulation/scripts/cleanup_simulation.sh
echo Cleanup complete.
timeout /t 3
