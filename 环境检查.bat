@echo off
echo ========================================
echo 环境检查脚本
echo ========================================

echo.
echo [1] 检查 Python 版本...
python --version
echo.

echo [2] 检查已安装的相关包...
echo 正在检查 streamlit...
python -c "import streamlit; print('Streamlit 版本:', streamlit.__version__)"
echo.

echo 正在检查关键依赖...
python -c "import numpy; print('NumPy 版本:', numpy.__version__)"
python -c "import pandas; print('Pandas 版本:', pandas.__version__)"
python -c "import sklearn; print('Scikit-learn 版本:', sklearn.__version__)"
python -c "import gensim; print('Gensim 版本:', gensim.__version__)"
echo.

echo [3] 尝试启动 Streamlit...
echo 如果上面版本检查都成功，请运行:
echo python -m streamlit run semantic_analysis_lab.py
echo.

pause
