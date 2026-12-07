"""Kiểm tra tĩnh dùng chung cho test Chương 1: mã nguồn không dùng toán tử/hàm bị cấm (quy tắc [Pilot-01])."""
import ast
import inspect
import textwrap

from mlmath import ch1

# flow/RULES.md mục 4, Chương 1
FORBIDDEN_CALLS = {"dot", "matmul", "einsum", "tensordot", "inner", "vdot",
                   "inv", "det", "solve", "matrix_rank", "matrix_power"}

# Hàm tự cài của chính module được phép gọi theo tên trần, ví dụ matrix_power gọi matmul của nhóm.
# Gọi qua thuộc tính (np.matmul, np.linalg.inv, A.dot) vẫn bị cấm.
OWN_FUNCTIONS = {name for name, obj in vars(ch1).items()
                 if inspect.isfunction(obj) and obj.__module__ == ch1.__name__}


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
                if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_CALLS:
                    found.append(f"{f.__name__}: gọi .{node.func.attr}")
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS - OWN_FUNCTIONS:
                    found.append(f"{f.__name__}: gọi {node.func.id}")
    return found
