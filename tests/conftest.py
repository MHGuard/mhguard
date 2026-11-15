"""Make src/ importable for the tests (public release: the research repository's historical-red gate is not shipped)."""
import os, sys
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
