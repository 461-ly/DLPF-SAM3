from pathlib import Path
import os,sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
BUNDLE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BUNDLE/"src"))
sys.path.insert(0,str(BUNDLE))
