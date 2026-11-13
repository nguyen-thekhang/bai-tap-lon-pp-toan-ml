"""Chương 5 – Các bài toán tối ưu.

Cần cài đặt (xem chapters/ch5_optimization/spec.md):
    is_convex_sampling, is_convex_hessian, gradient_descent (fixed, decay, backtracking, momentum), newton, lagrange_equality, LP/QP models (cvxopt/linprog), projected_gradient / frank_wolfe (nâng cao)

Danh sách hàm bị cấm: flow/RULES.md §4. Được import hàm tự cài của chương trước.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
