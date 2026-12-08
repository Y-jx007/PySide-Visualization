# -*- coding: utf-8 -*-
"""Thin array-ops layer so the coupled solver can run on NumPy or torch.

Only the operations the propagator and the couplings actually need live here:
FFT/IFFT, elementwise exp/conj, zeros_like, |a|^2 sum, and numpy export.  The
coupling models receive an `ops` object and must not import numpy themselves.

This is deliberately not a general array library; when nls.py adopts it, the
same two classes cover both solvers.
"""
from __future__ import annotations

import numpy as np


class NumpyOps:
    name = "numpy"
    complex_dtype = np.complex128

    def fft2(self, a):
        return np.fft.fft2(a)

    def ifft2(self, a):
        return np.fft.ifft2(a)

    def exp(self, a):
        return np.exp(a)

    def conj(self, a):
        return np.conj(a)

    def zeros_like(self, a):
        return np.zeros_like(a)

    def abs2_sum(self, a):
        return float(np.sum(np.abs(a) ** 2))

    def to_complex(self, a):
        return np.asarray(a, dtype=np.complex128)

    def from_numpy(self, a):
        return np.asarray(a, dtype=np.complex128)

    def to_numpy(self, a):
        return np.asarray(a)

    def is_complex(self, a):
        return np.iscomplexobj(a)

    def synchronize(self):
        return None


class TorchOps:
    name = "torch"

    def __init__(self, torch, device):
        self.torch = torch
        self.device = torch.device(device)
        self.complex_dtype = torch.complex128

    def fft2(self, a):
        return self.torch.fft.fft2(a)

    def ifft2(self, a):
        return self.torch.fft.ifft2(a)

    def exp(self, a):
        return self.torch.exp(a)

    def conj(self, a):
        return a.conj()

    def zeros_like(self, a):
        return self.torch.zeros_like(a)

    def abs2_sum(self, a):
        return float(self.torch.sum(self.torch.abs(a) ** 2).item())

    def to_complex(self, a):
        return a.to(self.complex_dtype)

    def from_numpy(self, a):
        return self.torch.as_tensor(a, dtype=self.complex_dtype, device=self.device)

    def to_numpy(self, a):
        return a.detach().cpu().numpy()

    def is_complex(self, a):
        return self.torch.is_complex(a)

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
