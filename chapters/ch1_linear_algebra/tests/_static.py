"""Kiểm tra tĩnh dùng chung cho test Chương 1: mã nguồn không dùng toán tử/hàm bị cấm (quy tắc [Pilot-01])."""
import ast
import inspect
import textwrap

# flow/RULES.md mục 4, Chương 1
FORBIDDEN_CALLS = {"dot", "matmul", "einsum", "tensordot", "inner", "vdot",
                   "inv", "det", "solve", "matrix_rank", "matrix_power"}


def forbidden_uses(*funcs) -> list[str]:
    """Danh sách vi phạm (toán tử @, lời gọi hàm bị cấm, truy cập np.linalg) trong mã nguồn các hàm."""
    found = []
    for f in funcs:
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                found.append(f"{f.__name__}: toán tử @")
            if isinstance(node, ast.Attribute) and node.attr == "linalg":
                found.append(f"{f.__name__}: np.linalg")
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                if name in FORBIDDEN_CALLS:
                    found.append(f"{f.__name__}: gọi {name}")
    return found
