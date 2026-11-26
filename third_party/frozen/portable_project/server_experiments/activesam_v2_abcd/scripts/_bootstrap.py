from pathlib import Path
import sys

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
SRC = BUNDLE_ROOT / "src"
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
if str(BUNDLE_ROOT) not in sys.path: sys.path.insert(0, str(BUNDLE_ROOT))
