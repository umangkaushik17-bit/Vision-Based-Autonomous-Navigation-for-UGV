@echo off
title DEMO-01 Interactive UGV Demonstration
echo ==============================================================
echo   DEMO-01: INTERACTIVE UGV JUDGE DEMONSTRATION
echo   Starting Gazebo Sim Harmonic, RViz2 HUD, and Navigation...
echo ==============================================================
wsl.exe --cd "%~dp0." bash -l simulation/scripts/launch_demo.sh %*
pause
