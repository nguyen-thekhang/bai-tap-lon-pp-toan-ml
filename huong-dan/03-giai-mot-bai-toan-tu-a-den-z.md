# 03. Giải một bài toán từ A đến Z

> ⚠ Nội bộ – xoá trước khi nộp.

Ví dụ xuyên suốt: **tìm ma trận nghịch đảo bằng Gauss–Jordan** (Chương 1, một mục “Cài đặt bắt buộc”). Bài khác làm y
hệt: chỉ thay đề, danh sách hàm bị cấm và oracle (bảng ở phụ lục A).

Đi đúng 9 bước của [flow/flow.md](../flow/flow.md): **phân tích → hướng giải → code → kết quả → test**. Mọi thứ của
một bài ghi vào **một hồ sơ** theo [flow/bai_toan_template.md](../flow/bai_toan_template.md). Không bỏ qua cổng nào.

```text
0 nhánh → 1 đề → 2 AI phân tích [GATE 1] → 3 AI hướng giải + chốt đáp án [GATE 2]
        → 4 AI viết code → 5 hiểu code [GATE 3] → 6 chạy ra kết quả → 7 test [GATE 4]
        → 8 gỡ lỗi (nếu cần) → 9 phản tư [GATE 5] → PR
```

**Vì sao không bảo AI “giải bài này” luôn?** Vì như vậy AI tự chọn công thức thay cho mình, nhóm không biết AI hiểu đề
đúng hay sai, và không có gì để trình bày. Điều được chấm là **quy trình** và việc nhóm kiểm tra AI ở từng bước.

---

## Bước 0. Tạo nhánh và hồ sơ

```bash
git switch main && git pull
git switch -c khang/ch1-nghich-dao
mkdir -p chapters/ch1_linear_algebra/bai
cp flow/bai_toan_template.md chapters/ch1_linear_algebra/bai/nghich_dao_gj.md
```

Mở file vừa copy, xoá phần hướng dẫn ở đầu, chỉ giữ khung 9 mục.

## Bước 1. Đề bài – người

Chép nguyên văn vào mục 1 của hồ sơ:

> Cài đặt hàm tìm ma trận nghịch đảo bằng phương pháp Gauss–Jordan, không dùng `np.linalg`. Áp dụng tìm A⁻¹ với
> A = [[0, 1, 2], [1, 0, 3], [4, −3, 8]].

## Bước 2. AI phân tích bài toán (GATE 1)

Mở AI (cách mở và đưa `RULES.md`: file [04](04-dung-ai-dung-cach.md)), dùng template **T0** trong
[flow/prompt_templates.md](../flow/prompt_templates.md). **Chưa cho viết code, chưa cho ra đáp án.**

Câu trả lời tốt sẽ có các ý sau (ví dụ minh hoạ):

- **Dạng toán:** tìm nghịch đảo của ma trận vuông, thuộc Chương 1 (ma trận – định thức).
- **Công thức:** biến đổi sơ cấp hàng trên ma trận ghép [A | I] cho tới khi được [I | A⁻¹]. A khả nghịch ⇔ det A ≠ 0.
- **Đại lượng:** A shape (n, n); I là ma trận đơn vị (n, n); ma trận ghép M shape (n, 2n).
- **Điểm đặc biệt của đề:** a₁₁ = 0, nên ở cột đầu **phải đổi hàng** trước khi chia.
- **Phần suy đoán:** đề không nói xử lý thế nào khi A suy biến, cần nhóm quyết định (gợi ý: `raise ValueError`).

**Người kiểm tra với bài giảng** rồi điền bảng đối chiếu trong hồ sơ. Ví dụ:

| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú |
|---|---|---|---|
| Phương pháp | Gauss–Jordan trên [A \| I] | Đúng | slide Chương 1 |
| det A | “det A = 2” | **Sai**: tính lại được −2 | AI sai dấu; không ảnh hưởng hướng giải nhưng phải ghi lại |
| Pivot | Không nhắc đổi hàng | **Thiếu** | a₁₁ = 0, phải hỏi lại |

Phát hiện AI sai hay thiếu ở bước này **rất có giá trị**: ghi vào `PROMPT_LOG.md` và mục 9 của hồ sơ.

## Bước 3. AI phân tích hướng giải, nhóm chốt đáp án đối chiếu (GATE 2)

Dán phần phân tích đã sửa vào template **T0b**. Ví dụ hướng giải được chốt:

1. Kiểm tra A là ma trận 2 chiều, vuông; nếu không thì `ValueError`.
2. Tạo M = [A | I] (bản sao, không sửa A).
3. Với mỗi cột k = 0 … n − 1: chọn pivot p = argmax_{i ≥ k} |M[i, k]|; nếu |M[p, k]| < tol thì A suy biến,
   `ValueError`; đổi hàng k ↔ p; chia hàng k cho M[k, k]; khử cột k ở mọi hàng i ≠ k.
4. Trả về nửa phải của M.

- **Hàm cần tự cài:** `mlmath.ch1.inverse_gj(A, tol=1e-12) -> np.ndarray`, shape (n, n).
- **Bị cấm:** `@`, `np.dot`, `np.matmul`, `np.linalg.*` (xem [flow/RULES.md](../flow/RULES.md) mục 4).
- **Spec:** ghi vào `chapters/ch1_linear_algebra/spec.md` theo [flow/spec_template.md](../flow/spec_template.md).

**Đáp án đối chiếu – chốt bây giờ, TRƯỚC khi có code** (mục 3 của hồ sơ):

| # | Nguồn | Input | Kết quả kỳ vọng | Sai số |
|---|---|---|---|---|
| 1 | Tính tay | [[4, 7], [2, 6]] | det = 10, A⁻¹ = (1/10)·[[6, −7], [−2, 4]] | 1e-10 |
| 2 | Thư viện oracle | ma trận ngẫu nhiên n = 3, 5, 8 (seed cố định) | bằng `np.linalg.inv` | 1e-8 |
| 3 | Tính chất | A ngẫu nhiên 4×4 | A·A⁻¹ = I (dùng `matmul` tự cài) | 1e-8 |
| 4 | Biên: đổi hàng | [[0, 1], [1, 0]] | chính nó | 1e-10 |
| 5 | Biên: n = 1 | [[5]] | [[0.2]] | 1e-10 |
| 6 | Biên: suy biến | [[1, 2], [2, 4]] | `ValueError` | |
| 7 | Biên: không vuông | ma trận 2×3 | `ValueError` | |
| 8 | Số liệu đề | A = [[0, 1, 2], [1, 0, 3], [4, −3, 8]] | [[−4.5, 7, −1.5], [−2, 4, −1], [1.5, −2, 0.5]] (giải tay hoặc `np.linalg.inv`) | 1e-10 |

```bash
git add chapters/ch1_linear_algebra/bai/nghich_dao_gj.md chapters/ch1_linear_algebra/spec.md PROMPT_LOG.md
git commit -m "ch1: add analysis and solution plan for bai nghich_dao_gj (PROMPT_LOG Ch1-01, Ch1-02)"
```

Commit này đứng **trước** commit code: đó là bằng chứng nhóm phân tích và chốt đáp án trước khi có code.

## Bước 4. AI viết code

Template **T1**: dán hướng giải, spec và vài đáp án đối chiếu. **Mỗi lần một hàm.**

- AI viết `inverse_gj` vào `mlmath/ch1.py`.
- Xem AI đã đổi gì: `git diff`. Chỉ được thay đổi hàm `inverse_gj` và hàm phụ private (tên bắt đầu bằng `_`). AI sửa
  hàm khác thì **từ chối**, chạy `git restore <file>`, nhắc lại trong prompt.
- So code với hướng giải: mỗi bước 1–4 ở trên nằm ở khối nào? AI có tự thêm bước lạ (vd. gọi `np.linalg.inv` “để
  kiểm tra”) không?
- Ghi ngay mục `[Ch1-03]` vào `PROMPT_LOG.md` (cách ghi: file 04, mục 4).

## Bước 5. Hiểu code (GATE 3) – người

Test xanh **chưa** có nghĩa là bạn hiểu. Vấn đáp chiếm 50% điểm.

1. Đọc từng khối, đối chiếu với hướng giải. Chỗ nào chưa rõ thì dùng template **T2**.
2. Chạy tay ví dụ 2×2: thêm tạm `print(M)` sau mỗi bước, so với lời giải trên giấy, xong thì xoá `print`.
3. Tự trả lời bằng lời của mình:
   - Bỏ dòng đổi hàng thì sao? (bài trong đề sẽ ra gì?)
   - Vì sao so `abs(pivot) < tol` chứ không phải `pivot == 0`?
   - Vì sao phải `np.array(A, dtype=float, copy=True)`?
   - Độ phức tạp là bao nhiêu, vì sao?
4. Ghi vào mục 5 của hồ sơ. Giải thích lại cho **người phản biện** khi review PR (file 05).

## Bước 6. Chạy ra kết quả trên số liệu đề

Script giải bài để cạnh hồ sơ, `chapters/ch1_linear_algebra/bai/nghich_dao_gj.py`:

```python
"""Bài: tìm ma trận nghịch đảo bằng Gauss–Jordan (Chương 1)."""
import numpy as np

from mlmath.ch1 import inverse_gj, matmul

A = np.array([[0.0, 1.0, 2.0],
              [1.0, 0.0, 3.0],
              [4.0, -3.0, 8.0]])

A_inv = inverse_gj(A)
print("A^-1 =")
print(A_inv)
print("Kiem tra A * A^-1 (lam tron 12 chu so):")
print(np.round(matmul(A, A_inv), 12))
```

Chạy từ **thư mục gốc** repo, dùng `-m` để Python tìm được `mlmath`:

```bash
python -m chapters.ch1_linear_algebra.bai.nghich_dao_gj
```

```text
A^-1 =
[[-4.5  7.  -1.5]
 [-2.   4.  -1. ]
 [ 1.5 -2.   0.5]]
Kiem tra A * A^-1 (lam tron 12 chu so):
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
```

Dán kết quả vào mục 6 của hồ sơ và **diễn giải**: A khả nghịch (det A = −2 ≠ 0); thuật toán đã phải đổi hàng ở cột
đầu vì a₁₁ = 0; kết quả khớp đáp án đối chiếu số 8.

```bash
git add mlmath/ch1.py chapters/ch1_linear_algebra/bai/ PROMPT_LOG.md
git commit -m "ch1: implement inverse_gj with partial pivoting (PROMPT_LOG Ch1-03)"
```

## Bước 7. Test kết quả (GATE 4)

Biến **từng dòng** của bảng đáp án đối chiếu ở bước 3 thành một test. Tạo
`chapters/ch1_linear_algebra/tests/test_inverse_gj.py`. File dưới đây **đã chạy thử**: xanh với một bản cài đúng, và
đỏ khi chưa có code. Copy làm khuôn cho bài của bạn.

```python
"""Test cho mlmath.ch1.inverse_gj – đáp án đối chiếu chốt ở bước 3 (GATE 2), chạy ở bước 7."""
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

Đối chiếu với bảng đáp án ở bước 3 và [flow/RULES.md](../flow/RULES.md) mục 5:

| Yêu cầu | Test tương ứng |
|---|---|
| Đáp án 1 – tính tay | `test_hand_computed_2x2` |
| Đáp án 2 – oracle thư viện | `test_matches_numpy_oracle` |
| Đáp án 3 – tính chất toán học | `test_product_with_inverse_is_identity` |
| Đáp án 4–7 – trường hợp biên | đổi hàng, n = 1, suy biến, không vuông |
| Không sửa input | `test_input_not_modified` |
| Không dùng hàm bị cấm | `test_no_forbidden_operations_in_source` |
| Ngẫu nhiên có seed | `default_rng(42 + n)`, `default_rng(0)` |

> Đáp án 8 (số liệu đề) thêm thành một test nữa theo cùng mẫu `test_hand_computed_2x2`.

```bash
pytest                       # TOÀN BỘ repo, không chỉ file của mình
```

- Phải xanh hết, kể cả test của chương khác (có thể bạn vô tình sửa hàm dùng chung).
- Dán dòng kết quả cuối (vd. `30 passed in 1.2s`) vào mục 7 của hồ sơ và vào `PROMPT_LOG.md`.

> 💡 **Bài học khi chạy thử:** bỏ dòng đổi hàng khỏi bản cài đúng thì **chỉ** `test_zero_first_pivot_needs_row_swap`
> bắt được lỗi. Ma trận ngẫu nhiên cộng n·I thì pivot luôn nằm sẵn trên đường chéo, nên test oracle vẫn xanh.
> Nghĩa là **test biên không phải để cho đủ số lượng**. Nhiều khi chỉ test biên mới bắt được lỗi.

> Hàm của bạn gọi hàm tự cài có tên trùng tên bị cấm (vd. gọi `matmul` của Ch1)? Bỏ tên đó khỏi `FORBIDDEN` **của
> test đó** và ghi chú lý do ngay bên cạnh.

*(Nên làm)* **Thử phá code:** sửa tạm một dòng quan trọng (đổi dấu, bỏ đổi hàng, đổi `<` thành `<=`), chạy test, phải
có test đỏ, rồi `git restore mlmath/ch1.py`. Phá rồi mà test vẫn xanh hết thì bộ test còn thiếu. Cách làm tự động xem
`flow/pilot_mutation_check.py`.

```bash
git add chapters/ch1_linear_algebra/tests/test_inverse_gj.py chapters/ch1_linear_algebra/bai/nghich_dao_gj.md
git commit -m "ch1: add tests for inverse_gj (oracle np.linalg.inv)"
```

## Bước 8. Gỡ lỗi (khi test đỏ hoặc kết quả lệch đáp án)

1. Đọc thông báo lỗi: test nào, giá trị nhận được, giá trị mong đợi.
2. Tìm **input nhỏ nhất** còn tái hiện được lỗi (thường là 2×2).
3. Xác định lỗi thuộc bước nào và **quay về đúng bước đó**:
   - **code** sai so với hướng giải: về bước 4;
   - **hướng giải** thiếu (vd. quên đổi hàng): về bước 3;
   - **phân tích** sai (vd. nhầm dạng toán, sai công thức): về bước 2;
   - **đáp án đối chiếu** tính tay sai: sửa bảng ở bước 3, ghi rõ lý do.
4. Nhờ AI thì dùng template **T3**: dán lỗi, input nhỏ nhất, kết quả mong đợi. Đừng chỉ gõ “sửa đi”.
5. Ghi vào mục 8 của hồ sơ và `PROMPT_LOG.md`. Mục AI sai là mục **có giá trị nhất** cho báo cáo phản tư.

## Bước 9. Phản tư (GATE 5)

- Điền mục 9 của hồ sơ: AI đúng/sai ở **bước nào** (phân tích, hướng giải, code)? Nếu bảo AI “giải bài này” ngay từ
  đầu thì nhóm sẽ bỏ sót điều gì?
- Tick [flow/checklist.md](../flow/checklist.md). Thiếu ô nào là chưa xong.
- `analysis.md` của chương: tổng hợp từ các hồ sơ bài, trả lời câu phản biện.
- AI lặp lại cùng một lỗi? Đề xuất thêm quy tắc vào `flow/RULES.md` mục 7, qua một PR `docs/...`.
- Làm sạch code nếu cần (template **T4**), **chạy lại `pytest`** sau khi sửa.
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
