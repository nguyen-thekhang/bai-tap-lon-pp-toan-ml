"""Chương 3 – Giải tích ma trận.

Cần cài đặt (xem chapters/ch3_matrix_calculus/spec.md):
    numerical_gradient (forward, central), numerical_jacobian, numerical_hessian, bảng đạo hàm giải tích (≥ 8 hàm), taylor_1, taylor_2

Danh sách hàm bị cấm: flow/RULES.md §4. Được import hàm tự cài của chương trước.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
