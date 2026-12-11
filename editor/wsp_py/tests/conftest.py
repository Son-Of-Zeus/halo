import os
import sys

# repo root on path so `import editor.wsp_py` works when pytest is run from anywhere
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
