@echo off
echo ========================================
echo Semantic Analysis Lab - Setup Script
echo ========================================
echo.

echo [1/2] Installing dependencies...
python -m pip install streamlit numpy pandas scikit-learn gensim plotly nltk
echo.

echo [2/2] Starting Streamlit app...
echo Please open http://localhost:8501 in your browser
echo.
python -m streamlit run semantic_analysis_lab.py --server.port 8501

pause
