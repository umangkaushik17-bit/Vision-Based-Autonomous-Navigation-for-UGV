@echo off
title Phase 14.7 Prototype Presentation Simulation (100m Outdoor Course)
echo ==============================================================
echo   PHASE 14.7: UGV PROTOTYPE PRESENTATION (100m COURSE)
echo   Starting Gazebo Sim Harmonic, Hero RViz2, and Navigation...
echo ==============================================================
wsl.exe --cd "%~dp0." bash -l simulation/scripts/launch_presentation.sh %*
pause
