# 03. Làm một hàm từ A đến Z

> ⚠ Nội bộ – xoá trước khi nộp.

Ví dụ xuyên suốt: **`inverse_gj`** (Chương 1, nghịch đảo ma trận bằng Gauss–Jordan). Chương khác làm y hệt, chỉ thay
tên hàm, danh sách hàm bị cấm và oracle (bảng ở mục cuối).

Đi theo đúng 9 bước của [flow/flow.md](../flow/flow.md). Không được bỏ qua 5 cổng chất lượng (GATE).

```text
0 nhánh → 1 spec [GATE 1] → 2 test đỏ [GATE 2] → 3 prompt → 4 sinh mã → 5 hiểu [GATE 3]
        → 6 kiểm chứng [GATE 4] → 7 gỡ lỗi → 8 làm sạch → 9 phản tư [GATE 5] → PR
```

---

## Bước 0. Tạo nhánh

```bash
git switch main && git pull
git switch -c khang/ch1-inverse
```

## Bước 1. Spec (GATE 1) – người viết, không phải AI

Thêm một mục vào `chapters/ch1_linear_algebra/spec.md` theo [flow/spec_template.md](../flow/spec_template.md).
Ví dụ dưới chỉ để minh hoạ cách điền. **Spec thật do người phụ trách chốt.**

```markdown
## Spec: inverse_gj

**Mục tiêu:** tính A⁻¹ bằng khử Gauss–Jordan trên ma trận ghép [A | I].

**Công thức:** biến đổi sơ cấp hàng đưa [A | I] → [I | A⁻¹]. Ở cột k chọn pivot từng phần
p = argmax_{i ≥ k} |M[i, k]|, đổi hàng k ↔ p, chia hàng k cho M[k, k], khử cột k ở mọi hàng i ≠ k.

**Đầu vào:**
- `A`: ArrayLike, shape (n, n), n ≥ 1, số thực
- `tol`: float, mặc định 1e-12. Nếu |pivot| < tol thì coi là suy biến

**Đầu ra:** np.ndarray, shape (n, n), dtype float64

**Ràng buộc:** không dùng `@`, `np.dot`, `np.matmul`, `np.linalg.*`. Không sửa `A`.

**Raises:** `ValueError` khi A không 2 chiều, không vuông, hoặc suy biến (|pivot| < tol)

**Trường hợp biên:**
1. Pivot đầu bằng 0 nhưng A khả nghịch, ví dụ [[0, 1], [1, 0]]: phải đổi hàng
2. n = 1
3. A suy biến, ví dụ [[1, 2], [2, 4]]: ValueError

**Oracle:** tính tay [[4, 7], [2, 6]]⁻¹ = (1/10)·[[6, −7], [−2, 4]]; `np.linalg.inv`; tính chất A·A⁻¹ = I

**Định nghĩa xong:** sai số ≤ 1e-8 so với `np.linalg.inv` trên ma trận ngẫu nhiên điều kiện tốt; giải thích được
vì sao cần pivot từng phần.
```

**Tự kiểm GATE 1:** có công thức, shape, dtype, Raises, ≥ 2 trường hợp biên, oracle, danh sách hàm bị cấm chưa?

```bash
git add chapters/ch1_linear_algebra/spec.md
git commit -m "ch1: add spec for inverse_gj"
```

## Bước 2. Test trước, thấy đỏ (GATE 2) – người viết

### 2a. Thêm hàm giả (stub) để test đỏ đúng lý do

Cuối `mlmath/ch1.py`:

```python
def inverse_gj(A: ArrayLike, tol: float = 1e-12) -> np.ndarray:
    """(chưa cài) Nghịch đảo ma trận bằng Gauss–Jordan. Xem spec."""
    raise NotImplementedError
```

Có stub thì từng test sẽ fail riêng với `NotImplementedError`, dễ đọc hơn một lỗi `ImportError` chung cho cả file.

### 2b. Viết file test

Tạo `chapters/ch1_linear_algebra/tests/test_inverse_gj.py`. File dưới đây **đã chạy thử**: đỏ với stub, xanh với
một bản cài đúng. Copy làm khuôn cho hàm của bạn.

```python
"""Test cho mlmath.ch1.inverse_gj – viết TRƯỚC khi sinh mã (GATE 2)."""
import ast
import inspect
import textwrap

import numpy as np
import pytest

from mlmath import ch1
from mlmath.ch1 import inverse_gj, matmul

ATOL = 1e-10


# ---------- 1. Tính tay ----------
def test_hand_computed_2x2():
    # A = [[4, 7], [2, 6]], det A = 4·6 − 7·2 = 10, A⁻¹ = (1/10)·[[6, −7], [−2, 4]]
    A = [[4.0, 7.0], [2.0, 6.0]]
    expected = np.array([[0.6, -0.7], [-0.2, 0.4]])
    np.testing.assert_allclose(inverse_gj(A), expected, atol=ATOL)


# ---------- 2. Oracle thư viện (chỉ dùng trong test) ----------
@pytest.mark.parametrize("n", [3, 5, 8])
def test_matches_numpy_oracle(n):
    rng = np.random.default_rng(42 + n)
    A = rng.normal(size=(n, n)) + n * np.eye(n)  # cộng n·I để chắc khả nghịch, số điều kiện vừa phải
    np.testing.assert_allclose(inverse_gj(A), np.linalg.inv(A), atol=1e-8)


# ---------- 3. Tính chất toán học ----------
def test_product_with_inverse_is_identity():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4)) + 4 * np.eye(4)
    np.testing.assert_allclose(matmul(A, inverse_gj(A)), np.eye(4), atol=1e-8)


# ---------- 4. Trường hợp biên ----------
def test_zero_first_pivot_needs_row_swap():
    P = [[0.0, 1.0], [1.0, 0.0]]  # ma trận hoán vị: P⁻¹ = P
    np.testing.assert_allclose(inverse_gj(P), P, atol=ATOL)


def test_one_by_one():
    np.testing.assert_allclose(inverse_gj([[5.0]]), [[0.2]], atol=ATOL)


def test_singular_raises():
    with pytest.raises(ValueError):
        inverse_gj([[1.0, 2.0], [2.0, 4.0]])  # hàng 2 = 2 × hàng 1


def test_non_square_raises():
    with pytest.raises(ValueError):
        inverse_gj(np.ones((2, 3)))


def test_input_not_modified():
    A = np.array([[4.0, 7.0], [2.0, 6.0]])
    A_before = A.copy()
    inverse_gj(A)
    np.testing.assert_array_equal(A, A_before)


# ---------- 5. Kiểm tra tĩnh: không lén dùng hàm bị cấm ([Pilot-01]) ----------
FORBIDDEN = {"inv", "solve", "det", "matrix_rank", "matrix_power",
             "dot", "matmul", "einsum", "tensordot", "inner"}


def test_no_forbidden_operations_in_source():
    tree = ast.parse(textwrap.dedent(inspect.getsource(ch1.inverse_gj)))
    for node in ast.walk(tree):
        assert not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult)), \
            "inverse_gj dùng toán tử @"
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            assert name not in FORBIDDEN, f"inverse_gj gọi hàm bị cấm: {name}"
```

Đối chiếu với yêu cầu của [flow/RULES.md](../flow/RULES.md) mục 5:

| Yêu cầu | Test tương ứng |
|---|---|
| ≥ 1 tính tay | `test_hand_computed_2x2` |
| ≥ 1 oracle thư viện | `test_matches_numpy_oracle` |
| ≥ 1 tính chất toán học | `test_product_with_inverse_is_identity` |
| ≥ 2 trường hợp biên | đổi hàng, n = 1, suy biến, không vuông |
| Không sửa input | `test_input_not_modified` |
| Không dùng hàm bị cấm | `test_no_forbidden_operations_in_source` |
| Ngẫu nhiên có seed | `default_rng(42 + n)`, `default_rng(0)` |

> 💡 **Bài học khi chạy thử:** bỏ dòng đổi hàng khỏi bản cài đúng thì **chỉ** `test_zero_first_pivot_needs_row_swap`
> bắt được lỗi. Ma trận ngẫu nhiên cộng n·I thì pivot luôn nằm sẵn trên đường chéo, nên test oracle vẫn xanh.
> Nghĩa là **test biên không phải để cho đủ số lượng**. Nhiều khi chỉ test biên mới bắt được lỗi.

> Hàm của bạn gọi hàm tự cài có tên trùng tên bị cấm (vd. `inverse_gj` gọi `matmul` của Ch1)? Bỏ tên đó khỏi
> `FORBIDDEN` **của test đó** và ghi chú lý do ngay bên cạnh.

### 2c. Chạy và xác nhận đỏ đúng lý do

```bash
pytest chapters/ch1_linear_algebra/tests/test_inverse_gj.py
```

```text
FAILED ...::test_hand_computed_2x2 - NotImplementedError
...
10 failed, 1 passed
```

- Đỏ vì `NotImplementedError` là **đúng**: test đã sẵn sàng bắt lỗi. Riêng test `ast` xanh vì stub không gọi hàm bị cấm.
- Đỏ vì `SyntaxError`, `NameError`, sai đường dẫn import là **test sai**. Sửa test trước đã.

```bash
git add mlmath/ch1.py chapters/ch1_linear_algebra/tests/test_inverse_gj.py
git commit -m "ch1: add failing tests for inverse_gj (oracle np.linalg.inv)"
```

## Bước 3. Prompt – người viết

Dùng template **T1** trong [flow/prompt_templates.md](../flow/prompt_templates.md). Dán **spec ở bước 1** và
**file test ở bước 2**. Cách mở AI và cách ghi log xem [04-dung-ai-dung-cach.md](04-dung-ai-dung-cach.md).

Trước khi gửi, kiểm tra prompt đã có: danh sách hàm bị cấm; câu “chỉ viết hàm `inverse_gj`, không sửa test”;
yêu cầu nhắc lại công thức và shape trước khi viết mã.

## Bước 4. Sinh mã – AI

- AI viết đè lên stub trong `mlmath/ch1.py`. **Mỗi lần một hàm.**
- Xem AI đã đổi những gì:
  ```bash
  git diff
  ```
  Chỉ được thay đổi hàm `inverse_gj` và hàm phụ private (tên bắt đầu bằng `_`). AI **sửa file test** hoặc **sửa
  hàm khác** thì **từ chối**, chạy `git restore <file>` cho file đó, rồi nhắc lại trong prompt.
- Ghi ngay mục `[Ch1-xx]` vào `PROMPT_LOG.md` (cách ghi: file 04, mục 4).

## Bước 5. Hiểu mã (GATE 3) – người

Test xanh **chưa** có nghĩa là bạn hiểu. Vấn đáp chiếm 50% điểm.

1. Đọc từng dòng, đối chiếu với công thức trong spec. Chỗ nào chưa rõ thì dùng template **T2** nhờ AI giải thích.
2. Chạy tay ví dụ 2×2: thêm tạm `print(M)` sau mỗi bước, so với lời giải trên giấy, xong thì xoá `print`.
3. Tự trả lời bằng lời của mình:
   - Bỏ dòng đổi hàng thì sao? (test nào sẽ đỏ?)
   - Vì sao so `abs(pivot) < tol` chứ không phải `pivot == 0`?
   - Vì sao phải `np.array(A, dtype=float, copy=True)`?
   - Độ phức tạp là bao nhiêu, vì sao?
4. Viết lời giải thích vào docstring hoặc `chapters/ch1_linear_algebra/analysis.md`.
5. Giải thích lại cho **người phản biện** (lúc review PR, file 05).

## Bước 6. Kiểm chứng (GATE 4) – máy và người

```bash
pytest                       # TOÀN BỘ repo, không chỉ file của mình
```

- Phải xanh hết, kể cả test của chương khác (có thể bạn vô tình sửa hàm dùng chung).
- Dán dòng kết quả cuối (vd. `30 passed in 1.2s`) vào mục `PROMPT_LOG.md`.
- *(Nên làm)* **Thử phá mã:** sửa tạm một dòng quan trọng (đổi dấu, bỏ đổi hàng, đổi `<` thành `<=`), chạy test,
  phải có test đỏ, rồi `git restore mlmath/ch1.py`. Nếu phá rồi mà test vẫn xanh hết thì bộ test còn thiếu, thêm test.
  Cách làm tự động xem `flow/pilot_mutation_check.py`.

```bash
git add mlmath/ch1.py PROMPT_LOG.md
git commit -m "ch1: implement inverse_gj with partial pivoting (PROMPT_LOG Ch1-03)"
```

## Bước 7. Gỡ lỗi (khi test đỏ sau khi đã sinh mã)

1. Đọc thông báo lỗi: test nào, giá trị nhận được, giá trị mong đợi.
2. Tìm **input nhỏ nhất** còn tái hiện được lỗi (thường là 2×2).
3. Hỏi: lỗi ở **mã**, ở **test** (đáp án tính tay sai?), hay ở **spec** (mơ hồ)? Sửa đúng chỗ. Spec mơ hồ thì quay
   lại bước 1.
4. Nhờ AI thì dùng template **T3**: dán lỗi, input nhỏ nhất, kết quả mong đợi. Đừng chỉ gõ “sửa đi”.
5. Ghi nguyên nhân gốc vào `PROMPT_LOG.md`. Mục AI sai là mục **có giá trị nhất** cho báo cáo phản tư.

## Bước 8. Làm sạch

Template **T4**: docstring đủ (công thức, Parameters kèm shape, Returns, Raises, độ phức tạp, ví dụ), tên biến bám
ký hiệu toán, hàm ≤ ~40 dòng. **Chạy lại `pytest` sau khi sửa.**

```bash
git commit -am "ch1: refactor inverse_gj docstring and helper"
```

## Bước 9. Phản tư (GATE 5)

- Tick [flow/checklist.md](../flow/checklist.md) mục 1. Thiếu ô nào là chưa xong.
- `analysis.md`: AI sai ở đâu, prompt nào hiệu quả, trả lời câu phản biện của chương.
- AI lặp lại cùng một lỗi? Đề xuất thêm quy tắc vào `flow/RULES.md` mục 7, qua một PR `docs/...`.
- Mở PR: [05-pull-request-va-review.md](05-pull-request-va-review.md).

---

## Phụ lục A. Oracle và tính chất gợi ý theo chương

| Chương | Oracle thư viện (**chỉ trong test**) | Tính chất toán học hay dùng |
|---|---|---|
| 1 | `np.matmul`, `np.linalg.inv/det/matrix_rank` | A·A⁻¹ = I; det(AB) = det A·det B; rank A = rank Aᵀ |
| 2 | `np.linalg.qr/eigh/cholesky/norm` | QᵀQ = I; A = LLᵀ; Av = λv; P⁻¹AP chéo |
| 3 | `sympy.diff`, công thức đóng | ∇(aᵀx) = a; ∇(xᵀAx) = (A + Aᵀ)x (**dùng A không đối xứng**); sai phân trung tâm có sai số ~δ² |
| 4 | `scipy.stats.*`, `math.comb` | Σ PMF = 1; CDF tăng; Monte Carlo có seed hội tụ theo 1/√N |
| 5 | `scipy.optimize.linprog/minimize` | ‖∇f(x*)‖ ≈ 0; thỏa mọi ràng buộc; thế vị Δᵢⱼ ≥ 0; loss giảm theo vòng lặp |
| 6 | `np.var/std/cov` (ghi rõ `ddof`), `np.polyfit`, `np.linalg.lstsq`, `scipy.stats.*.fit` | MLE → giá trị thật khi n lớn; độ phủ khoảng tin cậy ≈ γ |

Danh sách hàm bị cấm từng chương (để điền `FORBIDDEN`): [flow/RULES.md](../flow/RULES.md) mục 4.

## Phụ lục B. Chọn `atol` / `rtol`

| Loại so sánh | Gợi ý |
|---|---|
| Ví dụ tính tay nhỏ, số đẹp | `atol=1e-10` |
| Ma trận ngẫu nhiên điều kiện tốt, so với NumPy | `atol=1e-8` |
| Gradient số với sai phân trung tâm, δ ≈ 1e-5 | sai số tương đối `< 1e-6` |
| Mô phỏng Monte Carlo N mẫu, xác suất p | `abs(p_hat - p) < 4 * sqrt(p*(1-p)/N)` (4 độ lệch chuẩn) |
| Kết quả phải đúng tuyệt đối (số nguyên, đếm tổ hợp) | `==` được, vì không phải số thực |

Dùng `np.testing.assert_allclose(actual, expected, atol=..., rtol=...)` thay cho `assert np.allclose(...)`: khi fail,
nó in ra phần tử nào lệch và lệch bao nhiêu.

## Phụ lục C. Lệnh `pytest` hay dùng

| Lệnh | Tác dụng |
|---|---|
| `pytest` | Chạy mọi test |
| `pytest chapters/ch3_matrix_calculus` | Chỉ một chương |
| `pytest -k gradient` | Chỉ các test có chữ `gradient` trong tên |
| `pytest -x` | Dừng ở test fail đầu tiên |
| `pytest --lf` | Chỉ chạy lại các test vừa fail |
| `pytest -v` | Hiện tên từng test |
| `pytest -m "not slow"` | Bỏ test đánh dấu `@pytest.mark.slow` (mô phỏng lớn) |
