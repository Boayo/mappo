@echo off
setlocal
set "ROOT=D:\multi-carla-master"
set "PYTHONPATH=%ROOT%\src;%PYTHONPATH%"
set "OUTROOT=%ROOT%\ray_results\AMACollision-Hetero-Retrained\fixed-seed-1"
set "META=%OUTROOT%\stage2\final_checkpoint.json"
set "MANIFEST=%ROOT%\evaluation_manifest.csv"
set "OUTDIR=%OUTROOT%\evaluation_800k"
set "CHECKPOINT="

where python >nul 2>nul
if errorlevel 1 goto missing_python
if not defined CARLA_SERVER set /p "CARLA_SERVER=Enter the full path to CarlaUE4.exe: "
if not exist "%CARLA_SERVER%" goto missing_carla
if not exist "%META%" goto missing_checkpoint
if not exist "%MANIFEST%" goto missing_manifest
for /f "delims=" %%C in ('python "%ROOT%\resolve_checkpoint.py" "%META%"') do set "CHECKPOINT=%%C"
if not defined CHECKPOINT goto missing_checkpoint

cd /d "%ROOT%"
echo Evaluating the fixed-seed-1 stage-2 checkpoint on 500 fixed cases.
python "%ROOT%\src\macad_gym\agents\inference\evaluate_hetero_retrained.py" ^
  --checkpoint "%CHECKPOINT%" --manifest "%MANIFEST%" ^
  --output-dir "%OUTDIR%" --training-seed 1
goto finished

:missing_python
echo ERROR: Python is not available on PATH. Activate the macad-gym environment first.
goto failed
:missing_carla
echo ERROR: CARLA_SERVER does not point to an existing CarlaUE4.exe.
goto failed
:missing_checkpoint
echo ERROR: Stage-2 checkpoint metadata was not found or is invalid: "%META%"
goto failed
:missing_manifest
echo ERROR: Fixed manifest was not found: "%MANIFEST%"
goto failed
:finished
echo Evaluation finished. Results: "%OUTDIR%"
:failed
pause
endlocal
