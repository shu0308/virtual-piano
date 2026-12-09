@echo off
rem Launch the game. All arguments are passed through to Python,
rem e.g. Start-Piano.bat --selfcheck   or   Start-Piano.bat --free
pushd "%~dp0"
"%~dp0runtime\python.exe" -E -s -B -m src.app.main %*
if errorlevel 1 pause
popd
