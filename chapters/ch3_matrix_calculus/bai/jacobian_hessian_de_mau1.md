# Gradient, Hessian (đề mẫu 1) và Jacobian bằng số

**Chương:** 3 · **Loại:** đề mẫu
**Người làm:** Quốc Trí (phamquoctri-vsc) · **Người phản biện:** (điền) · **Công cụ AI:** Claude Sonnet 5.5 (giao diện claude.ai, ghi theo thông tin phiên bản hiển thị trong cuộc trò chuyện; nếu bạn đã đổi model giữa chừng, sửa lại cho đúng) · **Mã prompt:** [Ch3-02], [Ch3-04]

> **Lưu ý hồ sơ (bổ sung 04/12/2026):** hồ sơ này được dựng lại từ `spec.md`, mã, test và script hiện có; mục 2–3 **không phải transcript nguyên văn** của lúc làm. Mã `mlmath/ch3.py` được sinh bằng Claude trước khi viết test và spec, nên đáp án ở mục 3 được hệ thống hóa **sau** khi code đã tồn tại, không phải chốt trước code như GATE 2 yêu cầu. Người làm cần đối chiếu bài giảng gốc và xác nhận phần hiểu mã bằng lời của mình (mục 5).

## 1. Đề bài
f(x₁, x₂) = x₁² − 2x₁x₂ + 2x₂²: tính gradient và Hessian, kiểm tra bằng số. (Cài đặt bắt buộc: Jacobian và Hessian bằng số cho hàm nhiều biến.)

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** xem [Ch3-02], [Ch3-04] trong PROMPT_LOG.md

**AI trả lời (tóm tắt các ý chính):** *(dựng lại)*
- Dạng toán / kiến thức: Đạo hàm bậc 1, bậc 2 của hàm n biến; Jacobian của hàm vector.
- Đại lượng, ký hiệu, shape: x ∈ R², ∇f shape (2,), H shape (2,2); Jacobian f: Rⁿ→Rᵐ shape (m, n).
- Mô hình / công thức: ∇f = (2x₁ − 2x₂, −2x₁ + 4x₂); H = [[2,−2],[−2,4]]. Hessian số: [f(++) − f(+−) − f(−+) + f(−−)]/(4δ²).
- Giả định, điểm đặc biệt của đề: f thuộc lớp C² nên H đối xứng; δ của Hessian = 1e-4 (chia δ² khuếch đại sai số làm tròn).

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| ∇f = (2x₁ − 2x₂, −2x₁ + 4x₂), H = [[2, −2], [−2, 4]] | như trên | Đúng | VD 7, tr. 7 (cùng hàm f) |
| H đối xứng | như trên | Đúng | Lưu ý (2), tr. 7 |
| Jacobian của g(x, y, z) = (x + z, y − z) | [[1, 0, 1], [0, 1, −1]] | Đúng, khác quy ước | VD 11, tr. 9–10 ghi ∇g dạng 3×2, là chuyển vị |
| Hessian số [f(++) − f(+−) − f(−+) + f(−−)]/(4δ²) | như trên | Thiếu trên slide | slide chỉ nêu áp dụng (3.18) cho từng biến (3.7.2b, tr. 16); công thức Hessian số do nhóm bổ sung |
| Shape / quy ước | gradient shape (n,), Jacobian shape (m, n) | Khác quy ước | Slide định nghĩa ∇f của f: Rᵐ → Rⁿ là ma trận m×n với phần tử ∂fⱼ/∂xᵢ (3.9, tr. 8), tức là Jacobian của nhóm chuyển vị. Hai cách cho cùng nội dung; khi so với slide phải chuyển vị |

*Cột đối chiếu do Anh Hoàng điền thay ngày 10/12/2026 theo slide `Math_for_ML_chapter3_4.pdf` (số trang của file PDF), PROMPT_LOG [C2-03]; Quốc Trí kiểm lại khi qua GATE 1.*

**Phân tích đã chốt:** như mục "AI trả lời" ở trên, sau khi người làm đối chiếu bài giảng.

## 3. Hướng giải (template T0b) · GATE 2
**Các bước giải:**
1. Tính tay ∇f và H.
2. Gọi `numerical_gradient`, `numerical_hessian` tại x = (1.5, −0.5).
3. So sánh, kiểm tra H đối xứng và xác định dương (Sylvester: 2 > 0, det = 4 > 0).
4. Jacobian của g(x,y,z) = (x+z, y−z).

**Hàm cần tự cài:** `numerical_hessian(f, x, delta=1e-4)` `(n,)`→`(n,n)`; `numerical_jacobian(f, x, delta=1e-5)` `(n,)`→`(m,n)`
**Thư viện:** được dùng `numpy` (phép toán phần tử, `np.sum`, `np.sqrt`…) · bị cấm `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` trong phần cài đặt (RULES §4).

**Spec chốt:** xem `chapters/ch3_matrix_calculus/spec.md`.

**Đáp án đối chiếu (hệ thống hóa sau khi có code, xem lưu ý đầu hồ sơ):**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | x=(1.5,−0.5) | ∇f=(4,−5) | 1e-6 |
| 2 | Tính tay | bất kỳ x | H=[[2,−2],[−2,4]] | atol 1e-5 |
| 3 | Tính chất | H | H = Hᵀ | — |
| 4 | Tính tay | g=(x+z,y−z) | J=[[1,0,1],[0,1,−1]] | atol 1e-8 |

## 4. Code (template T1)
- Hàm: `mlmath/ch3.py::numerical_hessian`, `numerical_jacobian`
- Script giải bài: `chapters/ch3_matrix_calculus/bai/jacobian_hessian_de_mau1.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch về công thức (đã kiểm bằng test và tính tay). 

## 5. Hiểu code · GATE 3
Bản nháp: vòng lặp chỉ chạy j ≥ i rồi gán đối xứng `H[i,j] = H[j,i]` để giảm một nửa số lần gọi f. Jacobian xếp mỗi đạo hàm riêng theo biến j thành cột j, nên hàng i là gradient của fᵢ.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch3_matrix_calculus/bai/jacobian_hessian_de_mau1.py`:
```text
gradient số : [ 4. -5.] | tính tay: [ 4. -5.] | sai số tương đối: 4.5e-12
Hessian số  :
 [[ 2. -2.]
 [-2.  4.]] 
sai số tương đối vs [[2,-2],[-2,4]]: 3.6e-09
đối xứng: True
định thức con chính (từ Hessian số): 2.0000, 4.0000
Jacobian g=(x+z, y−z):
 [[ 1.  0.  1.]
 [ 0.  1. -1.]]
```

**Diễn giải:** Hessian của f là hằng số và xác định dương nên f là hàm lồi chặt, có một cực tiểu toàn cục; đây là kết quả dùng cho Ch5.

## 7. Test kết quả · GATE 4
- File: `chapters/ch3_matrix_calculus/tests/`
- `test_ch3_examples.py::test_sample1_grad_hessian`
- `test_ch3_numerical.py::test_hessian_lecture_example`, `test_jacobian_known`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một test ở trên.
- Kết quả `pytest` (toàn repo, 04/12/2026): `200 passed`

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào** của quy trình (phân tích / hướng giải / code)? Công thức toán đúng ngay lần đầu; chỗ sai nằm ở bước **code**, vì AI chưa biết quy tắc nhóm (RULES §4: `np.linalg.*` chỉ làm oracle) và tên hàm theo khung nhóm. Xem [Ch3-03].
- Prompt nào hiệu quả, prompt nào không? Hiệu quả: dán nguyên `RULES.md`, `spec_template.md`, `checklist.md` của nhóm vào prompt rồi yêu cầu sửa theo ([Ch3-04]). Kém hiệu quả: yêu cầu "làm hết" khi chưa đưa quy tắc nhóm ([Ch3-02], [Ch3-03]).
- Nếu bảo AI “giải bài này” ngay từ đầu thì sẽ bỏ sót điều gì? Đã xảy ra: bỏ sót quy tắc §4, quy ước tên hàm của nhóm, test tĩnh `ast`, và thứ tự phân tích → hướng giải → code (GATE 1, 2).
- Cần thêm quy tắc vào RULES.md không? Có, đã thêm vào `flow/RULES.md` mục 7: luôn dán RULES vào đầu phiên và chạy test `ast` cho mọi hàm tự cài.
