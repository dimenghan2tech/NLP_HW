@echo off
echo ========================================
echo 语义分析综合测试平台 - 安装脚本
echo ========================================
echo.

echo [1/2] 安装依赖包...
python -m pip install streamlit numpy pandas scikit-learn gensim plotly nltk
echo.

echo [2/2] 安装成功！正在启动...
echo.
python -m streamlit run semantic_analysis_lab.py --server.port 8501

pause
