@echo off
pushd "%~dp0"
"%~dp0runtime\python.exe" -E -s -B -m src.app.main
if errorlevel 1 pause
popd
