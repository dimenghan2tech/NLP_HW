import subprocess
import sys

print("="*50)
print("Environment Check Script")
print("="*50)

packages = ["streamlit", "numpy", "pandas", "sklearn", "gensim", "plotly", "nltk"]

for pkg in packages:
    try:
        if pkg == "sklearn":
            import sklearn
            print(f"OK: sklearn {sklearn.__version__}")
        else:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "unknown")
            print(f"OK: {pkg} {ver}")
    except ImportError:
        print(f"MISSING: {pkg}")

print("\n" + "="*50)
print("Starting Streamlit app...")
print("Open http://localhost:8501 in your browser")
print("="*50)

python = sys.executable
subprocess.run([python, "-m", "streamlit", "run", "semantic_analysis_lab.py", "--server.port", "8501"])
