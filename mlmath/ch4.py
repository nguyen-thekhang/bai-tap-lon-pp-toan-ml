"""Chương 4 – Tổ hợp và xác suất (tự học).

Cần cài đặt (xem chapters/ch4_probability/spec.md):
    perm, arrange, comb (log-gamma), total_probability, bayes, binom_pmf, poisson_pmf, normal_pdf/cdf, uniform/exp sampler (biến đổi ngược), discrete_stats (EX, DX, Mod, Med), joint_table_stats, sample_mvn (dùng cholesky Ch2)

Danh sách hàm bị cấm: flow/RULES.md §4. Được import hàm tự cài của chương trước.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
