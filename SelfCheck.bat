@echo off
rem Run the startup self-check and keep the window open so the table can be read.
rem Same visibility as Start-Piano.bat: errors are never hidden by a closing window.
pushd "%~dp0"
"%~dp0runtime\python.exe" -E -s -B -m src.app.main --selfcheck %*
echo.
pause
popd
