"""Test tĩnh (ast): mlmath/ch3.py không dùng thư viện/hàm bị cấm (flow/RULES.md §4, [Pilot-01]).

Test so giá trị KHÔNG phát hiện được việc gọi np.linalg.* hay sympy, vì kết quả vẫn đúng.
"""
import ast
from pathlib import Path

FORBIDDEN_MODULES = {"sympy", "jax", "torch", "scipy", "sklearn"}
SRC = Path(__file__).resolve().parents[3] / "mlmath" / "ch3.py"


def find_violations(source: str) -> list[str]:
    bad = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            bad += [a.name for a in node.names if a.name.split(".")[0] in FORBIDDEN_MODULES]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_MODULES:
                bad.append(node.module)
        elif isinstance(node, ast.Attribute):
            # np.linalg.<gì đó>  (chuỗi Attribute: np -> linalg -> tên hàm)
            inner = node.value
            if isinstance(inner, ast.Attribute) and inner.attr == "linalg":
                bad.append(f"np.linalg.{node.attr}")
    return bad


def test_ch3_source_has_no_forbidden_operations():
    assert find_violations(SRC.read_text(encoding="utf-8")) == []


def test_checker_detects_violations():
    """Đối chứng: bộ kiểm tra phải bắt được mã vi phạm (tránh test 'cho có')."""
    assert find_violations("import numpy as np\ny = np.linalg.inv(A)") == ["np.linalg.inv"]
    assert find_violations("import sympy\n") == ["sympy"]
    assert find_violations("from torch import autograd\n") == ["torch"]
    assert find_violations("import numpy as np\ny = np.sum(A)") == []
