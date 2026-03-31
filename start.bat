@echo off
chcp 65001 > nul
echo ============================================
echo    RAG知识库系统启动中... (昇思NPU版)
echo ============================================
echo.

:: 设置环境变量
set MS_MODE=GRAPH
set DEVICE_TARGET=Ascend
set DEVICE_ID=0

:: 激活虚拟环境
call venv\Scripts\activate.bat

:: 启动应用
cd app
python main.py

pause