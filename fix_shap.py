# fix_shap.py
import numpy as np
import sys

# Fix SHAP compatibility with NumPy 2.0
if not hasattr(np, 'obj2sctype'):
    np.obj2sctype = lambda obj: np.dtype(obj).type

# Now import SHAP
import shap