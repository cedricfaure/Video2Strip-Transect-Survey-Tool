@echo off
REM Drag a GoPro video onto this file to build its strip mosaic.
if "%~1"=="" (
  echo Drag a video file onto this icon, or run: make_strip.bat VIDEO.MP4
  pause
  exit /b
)
python "%~dp0transect_strip.py" %*
pause
