@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "ROOT=%~dp0"
if not exist "%ROOT%scripts\train_paper_contact.py" set "ROOT=%USERPROFILE%\OneDrive\文档\ChatGPT\gangqin\virtual-piano-integration\"
if not exist "%ROOT%scripts\train_paper_contact.py" goto missing
if not exist "%ROOT%models\hand_landmarker.task" goto missing
pushd "%ROOT%" || goto missing
set "PY=D:\ShuLocalData\.venv\Scripts\python.exe"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist "runtime\python.exe" set "PY=runtime\python.exe"
if not exist "%PY%" set "PY=python"
set "CHECK="
if /i "%~1"=="--check" set "CHECK=--help"
echo 拇指采集  ^|  请等待摄像头预览出现，首次加载可能需要一分钟。
echo 请让一只手入镜，确认黄色方框跟着拇指尖移动。
echo 在预览窗口按 T 采集贴纸，按 H 采集悬停。每次倒计时 3 秒后，自动连拍 5 秒。
echo 等数字停止增加，再换动作或换手。按 Q 退出。
echo 样本目录  %CD%\models\contact_samples_thumb
"%PY%" -E -s -X utf8 -B -u -m scripts.train_paper_contact collect --finger thumb --seconds 5 --data models/contact_samples_thumb %CHECK%
set "RESULT=%errorlevel%"
popd
if not defined CHECK pause
exit /b %RESULT%
:missing
echo 找不到项目脚本或手部模型，请将此文件放在 virtual-piano-integration 文件夹中。
if /i not "%~1"=="--check" pause
exit /b 1
