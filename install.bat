@echo off
chcp 65001 > nul
echo ============================================
echo    RAG知识库系统 - 华为昇思NPU版
echo    Windows一键安装脚本
echo ============================================
echo.

:: 检查Python
python --version > nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到Python，请先安装Python 3.10+
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [1/6] 检测到Python:
python --version
echo.

:: 检查NPU驱动
echo [2/6] 检查NPU环境...
where npu-smi > nul 2>&1
if errorlevel 1 (
    echo [警告] 未检测到npu-smi命令
    echo 请确保已安装华为昇腾驱动
    echo 下载地址: https://www.hiascend.com/software/cann
    echo 继续安装（将使用CPU模式）...
) else (
    echo ✅ 检测到NPU环境
    npu-smi info
)
echo.

:: 创建虚拟环境
if not exist "venv" (
    echo [3/6] 创建虚拟环境...
    python -m venv venv
) else (
    echo [3/6] 虚拟环境已存在
)
echo.

:: 激活虚拟环境
echo [4/6] 激活虚拟环境...
call venv\Scripts\activate.bat
echo.

:: 安装MindSpore
echo [5/6] 安装MindSpore...
echo 选择安装版本:
echo   1. CPU版本 (通用)
echo   2. GPU版本 (NVIDIA)
echo   3. Ascend版本 (华为NPU)
echo.
set /p choice="请选择 (1/2/3): "

if "%choice%"=="1" (
    pip install mindspore -i https://pypi.tuna.tsinghua.edu.cn/simple
)
if "%choice%"=="2" (
    pip install mindspore-gpu -i https://pypi.tuna.tsinghua.edu.cn/simple
)
if "%choice%"=="3" (
    pip install mindspore-ascend -i https://pypi.tuna.tsinghua.edu.cn/simple
)
echo.

:: 安装其他依赖
echo [6/6] 安装其他依赖...
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo [错误] 依赖安装失败
    pause
    exit /b 1
)
echo.

:: 创建必要目录
if not exist "data\docs" mkdir data\docs
if not exist "data\index" mkdir data\index
if not exist "models" mkdir models

echo ============================================
echo    安装完成！
echo ============================================
echo.
echo 下一步：
echo 1. 安装华为昇腾驱动（如需NPU加速）
echo    https://www.hiascend.com/software/cann
echo.
echo 2. 下载模型文件到 models/ 目录
echo    - 推荐使用sentence-transformers模型
echo.
echo 3. 双击 start.bat 启动系统
echo.
pause