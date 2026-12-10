@echo off
title Phase 14.7 UGV Simulation (Interactive WASD Dynamic Obstacle)
echo ==============================================================
echo   PHASE 14.7: INTERACTIVE UGV SIMULATION (WASD TELEOP MODE)
echo   Starting Dynamic Obstacle WASD Keyboard Window...
echo   Starting Gazebo Sim, Hero RViz2, and Autonomous Navigation...
echo ==============================================================
timeout /t 1 >nul
start "Dynamic Obstacle WASD Controller" cmd.exe /c ""%~dp0teleop_obstacle.bat""
wsl.exe --cd "%~dp0." bash -l simulation/scripts/launch_presentation.sh enable_dynamic_obstacle:=false
pause
