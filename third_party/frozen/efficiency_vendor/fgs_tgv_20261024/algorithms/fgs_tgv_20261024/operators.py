"""Minimal dependency shim for the unchanged pure chain.

Only cv2 is exposed. The original FGS evaluation file is an AST input; it is
never imported and none of its evaluation/GT/framework code is executed.
The original operators.py OpenCV deployment settings are retained.
Linux obtains cv2 from the existing first-run linux_deps via the group factory;
this shim bundles no Python environment or binary dependency.
"""
import cv2

if cv2.__version__ != "4.13.0" or not hasattr(cv2, "ximgproc"):
    raise RuntimeError("FGS_TGV_REQUIRES_EXISTING_OPENCV_CONTRIB_4_13_0")
cv2.setNumThreads(4)
cv2.ocl.setUseOpenCL(False)
