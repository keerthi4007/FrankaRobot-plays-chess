@echo off
rem Chess robot. Close any open Isaac Sim window first, then double-click this file.
cd /d "%~dp0"
set OMNI_KIT_ACCEPT_EULA=YES
set "SCENE=%~dp0..\chess_scene_robot.usda"
if not "%~1"=="" set "SCENE=%~1"
echo Starting Isaac Sim with "%SCENE%" ... this takes 1-3 minutes.
"C:\Users\suhas.hathwar\isaac\venv312\Scripts\python.exe" -u chess_robot.py --scene "%SCENE%" 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath run_log.txt"
pause
