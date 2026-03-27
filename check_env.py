import sys
print("Python version:", sys.version)

packages = ["streamlit", "numpy", "pandas", "sklearn", "gensim", "plotly", "nltk"]
for pkg in packages:
    try:
        mod = __import__(pkg)
        ver = getattr(mod, "__version__", "unknown")
        print(f"✓ {pkg}: {ver}")
    except ImportError:
        print(f"✗ {pkg}: NOT INSTALLED")
