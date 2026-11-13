"""Chương 6 – Đặc trưng mẫu và phương pháp ước lượng.

Cần cài đặt (xem chapters/ch6_estimation/spec.md):
    sample_mean, sample_var (S², S′²), grouped_stats, sample_cov, ci_mean (z, t), ci_proportion, ci_variance, coverage_simulation, ols_simple, ols_normal_equation, mle_normal, mle_mvn, mle_categorical, mle_poisson/exp/binom, map_beta_bernoulli

Danh sách hàm bị cấm: flow/RULES.md §4. Được import hàm tự cài của chương trước.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
