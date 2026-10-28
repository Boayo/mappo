@echo off
setlocal
set "ROOT=D:\multi-carla-master"
set "PYTHONPATH=%ROOT%\src;%PYTHONPATH%"
set "OUTDIR=%ROOT%\ray_results\AMACollision-Hetero-Retrained\fixed-seed-1\stage1"

where python >nul 2>nul
if errorlevel 1 goto missing_python
if not defined CARLA_SERVER set /p "CARLA_SERVER=Enter the full path to CarlaUE4.exe: "
if not exist "%CARLA_SERVER%" goto missing_carla

cd /d "%ROOT%"
echo Stage 1: corl2017 cooperative reward, fixed training seed 1, 280k timesteps.
python "%ROOT%\src\macad_gym\agents\train\MADARL_intersection_2npc_hetero_train.py" ^
  --stage 1 --stop-timesteps 280000 --output-dir "%OUTDIR%"
goto finished

:missing_python
echo ERROR: Python is not available on PATH. Activate the macad-gym environment first.
goto failed
:missing_carla
echo ERROR: CARLA_SERVER does not point to an existing CarlaUE4.exe.
goto failed
:finished
echo Stage 1 finished. Results: "%OUTDIR%"
:failed
pause
endlocal
