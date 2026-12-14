"""Pytest configuration for KromaWarisan."""

import sys

import torch

# Work around PyTorch 2.x Windows oneDNN/MKLDNN CPU conv2d access violation in unit tests.
if sys.platform == "win32":
    torch.backends.mkldnn.enabled = False
