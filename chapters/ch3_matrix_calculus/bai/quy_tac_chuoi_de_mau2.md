# Quy tắc chuỗi (đề mẫu 2)

**Chương:** 3 · **Loại:** đề mẫu
**Người làm:** Quốc Trí (phamquoctri-vsc) · **Người phản biện:** (điền) · **Công cụ AI:** Claude Sonnet 5.5 (giao diện claude.ai, ghi theo thông tin phiên bản hiển thị trong cuộc trò chuyện; nếu bạn đã đổi model giữa chừng, sửa lại cho đúng) · **Mã prompt:** [Ch3-02], [Ch3-05]

> **Lưu ý hồ sơ (bổ sung 04/12/2026):** hồ sơ này được dựng lại từ `spec.md`, mã, test và script hiện có; mục 2–3 **không phải transcript nguyên văn** của lúc làm. Mã `mlmath/ch3.py` được sinh bằng Claude trước khi viết test và spec, nên đáp án ở mục 3 được hệ thống hóa **sau** khi code đã tồn tại, không phải chốt trước code như GATE 2 yêu cầu. Người làm cần đối chiếu bài giảng gốc và xác nhận phần hiểu mã bằng lời của mình (mục 5).

## 1. Đề bài
Cho f(x, y, z) = (y, z, x)ᵀ và g(x, y, z) = (x + z, y − z)ᵀ: tính ∇ₓg(f(x)) bằng quy tắc chuỗi.

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** xem [Ch3-02], [Ch3-05] trong PROMPT_LOG.md

**AI trả lời (tóm tắt các ý chính):** *(dựng lại)*
- Dạng toán / kiến thức: Đạo hàm hàm hợp vector.
- Đại lượng, ký hiệu, shape: Jf shape (3,3), Jg shape (2,3), J(g∘f) shape (2,3).
- Mô hình / công thức: J(g∘f)(x) = Jg(f(x))·Jf(x); Jf = [[0,1,0],[0,0,1],[1,0,0]], Jg = [[1,0,1],[0,1,−1]].
- Giả định, điểm đặc biệt của đề: Quy ước Jacobian shape (m,n), nên nhân từ ngoài vào trong (Jg trước, Jf sau).

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| J(g∘f)(x) = Jg(f(x))·Jf(x) | như trên | Đúng, khác quy ước | (3.13), tr. 9 viết ∇u = ∇f·∇g theo quy ước gradient (chuyển vị) |
| Đề và đáp án | f = (y, z, x), g = (x + z, y − z); [[1, 1, 0], [−1, 0, 1]] | Đúng | VD 11, tr. 9–10; slide ra [[1, −1], [1, 0], [0, 1]], là chuyển vị. Chạy numerical_jacobian cho g∘f ra đúng [[1, 1, 0], [−1, 0, 1]] |
| Shape / quy ước | gradient shape (n,), Jacobian shape (m, n) | Khác quy ước | Slide định nghĩa ∇f của f: Rᵐ → Rⁿ là ma trận m×n với phần tử ∂fⱼ/∂xᵢ (3.9, tr. 8), tức là Jacobian của nhóm chuyển vị. Hai cách cho cùng nội dung; khi so với slide phải chuyển vị |

*Cột đối chiếu do Anh Hoàng điền thay ngày 10/12/2026 theo slide `Math_for_ML_chapter3_4.pdf` (số trang của file PDF), PROMPT_LOG [C2-03]; Quốc Trí kiểm lại khi qua GATE 1.*

**Phân tích đã chốt:** như mục "AI trả lời" ở trên, sau khi người làm đối chiếu bài giảng.

## 3. Hướng giải (template T0b) · GATE 2
**Các bước giải:**
1. Tính Jf tại x và Jg tại f(x) bằng số.
2. Nhân Jg·Jf.
3. So với Jacobian trực tiếp của g∘f và với đáp án tính tay [[1,1,0],[−1,0,1]].

**Hàm cần tự cài:** `numerical_jacobian`
**Thư viện:** được dùng `numpy` (phép toán phần tử, `np.sum`, `np.sqrt`…) · bị cấm `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` trong phần cài đặt (RULES §4).

**Spec chốt:** xem `chapters/ch3_matrix_calculus/spec.md`.

**Đáp án đối chiếu (hệ thống hóa sau khi có code, xem lưu ý đầu hồ sơ):**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | bất kỳ x | [[1,1,0],[−1,0,1]] | atol 1e-7 |
| 2 | Tính chất | J(g∘f) trực tiếp | bằng Jg·Jf | atol 1e-7 |
| 3 | Biên | Jf @ Jg | không hợp lệ về shape (3,3)×(2,3) | — |

## 4. Code (template T1)
- Hàm: `mlmath/ch3.py::numerical_jacobian`
- Script giải bài: `chapters/ch3_matrix_calculus/bai/quy_tac_chuoi_de_mau2.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch về công thức (đã kiểm bằng test và tính tay). 

## 5. Hiểu code · GATE 3
Bản nháp: shape ép buộc thứ tự nhân: Jg (2,3)·Jf (3,3) → (2,3). Đổi thứ tự thì không nhân được, đó là lý do phép nhân ma trận không giao hoán là điều kiện của quy tắc chuỗi.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch3_matrix_calculus/bai/quy_tac_chuoi_de_mau2.py`:
```text
Jf shape (3, 3) | Jg shape (2, 3) | Jg·Jf shape (2, 3)
Jg·Jf =
 [[ 1.  1.  0.]
 [-1.  0.  1.]]
sai số tương đối: quy tắc chuỗi vs tính tay 8.2e-12 | trực tiếp vs tính tay 4.6e-12
Jf·Jg không nhân được: (3, 3) × (2, 3)
```

**Diễn giải:** Quy tắc chuỗi là cơ chế của lan truyền ngược trong mạng nơ-ron (đạo hàm qua nhiều lớp).

## 7. Test kết quả · GATE 4
- File: `chapters/ch3_matrix_calculus/tests/`
- `test_ch3_examples.py::test_sample2_chain_rule`, `test_sample2_order_matters`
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
