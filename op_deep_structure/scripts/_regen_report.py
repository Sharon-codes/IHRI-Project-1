"""
_regen_report.py - Regenerate the HTML report only (skips slow data processing).
Requires Phase 4 to have run at least once so that edges_responds_to.csv exists.
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from pathlib import Path
import pandas as pd

# Patch sys path so we can import from 03_analysis_pandas
import importlib.util, types

# Load the script as a module
script = Path(__file__).resolve().parent / "03_analysis_pandas.py"
spec = importlib.util.spec_from_file_location("analysis", script)
mod  = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)   # This runs main() — we only want to call generate_html_report
