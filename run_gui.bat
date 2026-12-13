@echo off
REM Double-click to open the strip mosaic window.
python "%~dp0transect_gui.py"
if errorlevel 1 pause
