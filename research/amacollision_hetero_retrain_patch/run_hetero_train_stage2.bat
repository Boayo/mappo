@echo off
setlocal
set "ROOT=D:\multi-carla-master"
set "PYTHONPATH=%ROOT%\src;%PYTHONPATH%"
set "OUTROOT=%ROOT%\ray_results\AMACollision-Hetero-Retrained\fixed-seed-1"
set "META=%OUTROOT%\stage1\final_checkpoint.json"
set "OUTDIR=%OUTROOT%\stage2"
set "CHECKPOINT="

where python >nul 2>nul
if errorlevel 1 goto missing_python
if not defined CARLA_SERVER set /p "CARLA_SERVER=Enter the full path to CarlaUE4.exe: "
if not exist "%CARLA_SERVER%" goto missing_carla
if not exist "%META%" goto missing_checkpoint
for /f "delims=" %%C in ('python "%ROOT%\resolve_checkpoint.py" "%META%"') do set "CHECKPOINT=%%C"
if not defined CHECKPOINT goto missing_checkpoint

cd /d "%ROOT%"
echo Stage 2: madarl adversarial reward, fixed training seed 1.
echo Restoring: "%CHECKPOINT%"
python "%ROOT%\src\macad_gym\agents\train\MADARL_intersection_2npc_hetero_train.py" ^
  --stage 2 --resume-checkpoint "%CHECKPOINT%" ^
  --stop-timesteps 800000 --resume-base-timesteps 280000 ^
  --output-dir "%OUTDIR%"
goto finished

:missing_python
echo ERROR: Python is not available on PATH. Activate the macad-gym environment first.
goto failed
:missing_carla
echo ERROR: CARLA_SERVER does not point to an existing CarlaUE4.exe.
goto failed
:missing_checkpoint
echo ERROR: Stage-1 checkpoint metadata was not found or is invalid: "%META%"
goto failed
:finished
echo Stage 2 finished. Results: "%OUTDIR%"
:failed
pause
endlocal
