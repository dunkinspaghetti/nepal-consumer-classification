"""Wrapper script pointing to run_all_acts.py to eliminate code duplication."""
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from run_all_acts import main

if __name__ == "__main__":
    main()
