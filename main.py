"""
Main entry point for DOC Parser.
Can be executed directly from root workspace:
    python main.py
"""

import os
import sys

# Change directory to 2-pdf extractor where virtual environment and assets reside
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.join(BASE_DIR, "2-pdf extractor")

sys.path.insert(0, MODULE_DIR)
os.chdir(MODULE_DIR)

from main import main

if __name__ == "__main__":
    main()
