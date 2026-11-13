"""Chương 2 – Không gian vector, ánh xạ tuyến tính.

Cần cài đặt (xem chapters/ch2_vector_spaces/spec.md):
    is_linearly_independent, rank_of_vectors, extract_basis, norm_2, norm_inf, norm_p, norm_frobenius, change_of_basis_matrix, gram_schmidt, kernel_basis, image_basis, char_poly, eigenspace, orthogonal_diagonalize, sylvester_positive_definite, cholesky

Danh sách hàm bị cấm: flow/RULES.md §4. Được import hàm tự cài của chương trước.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
