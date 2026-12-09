"""
Streamlit Web App launcher from root workspace:
    streamlit run app.py
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.join(BASE_DIR, "2-pdf extractor")

sys.path.insert(0, MODULE_DIR)
os.chdir(MODULE_DIR)

# Execute 2-pdf extractor/app.py
with open(os.path.join(MODULE_DIR, "app.py"), "r", encoding="utf-8") as f:
    code = f.read()
    exec(code, globals())
