@echo off
echo ========================================
echo 语义分析综合测试平台 - 启动脚本
echo ========================================
echo.

echo [1/3] 检查 Python 环境...
python --version
if errorlevel 1 (
    echo ERROR: Python 未安装或未添加到 PATH
    pause
    exit /b 1
)

echo.
echo [2/3] 安装依赖包...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: 依赖安装失败
    pause
    exit /b 1
)

echo.
echo [3/3] 启动 Streamlit 应用...
echo 应用启动后，请访问 http://localhost:8501
echo 按 Ctrl+C 停止服务
echo.
python -m streamlit run semantic_analysis_lab.py

pause
