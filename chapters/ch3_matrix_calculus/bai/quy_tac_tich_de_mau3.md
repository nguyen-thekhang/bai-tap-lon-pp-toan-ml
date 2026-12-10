# Quy tắc tích cho f(x)ᵀg(x) (đề mẫu 3)

**Chương:** 3 · **Loại:** đề mẫu
**Người làm:** Quốc Trí (phamquoctri-vsc) · **Người phản biện:** (điền) · **Công cụ AI:** Claude Sonnet 5.5 (giao diện claude.ai, ghi theo thông tin phiên bản hiển thị trong cuộc trò chuyện; nếu bạn đã đổi model giữa chừng, sửa lại cho đúng) · **Mã prompt:** [Ch3-02], [Ch3-05]

> **Lưu ý hồ sơ (bổ sung 04/12/2026):** hồ sơ này được dựng lại từ `spec.md`, mã, test và script hiện có; mục 2–3 **không phải transcript nguyên văn** của lúc làm. Mã `mlmath/ch3.py` được sinh bằng Claude trước khi viết test và spec, nên đáp án ở mục 3 được hệ thống hóa **sau** khi code đã tồn tại, không phải chốt trước code như GATE 2 yêu cầu. Người làm cần đối chiếu bài giảng gốc và xác nhận phần hiểu mã bằng lời của mình (mục 5).

## 1. Đề bài
Quy tắc tích cho f(x)ᵀ·g(x) với f, g là hàm vector. (Bài chọn: f(x) = Mx, g(x) = x∘x.)

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** xem [Ch3-02], [Ch3-05] trong PROMPT_LOG.md

**AI trả lời (tóm tắt các ý chính):** *(dựng lại)*
- Dạng toán / kiến thức: Đạo hàm của tích vô hướng hai hàm vector.
- Đại lượng, ký hiệu, shape: f, g: R³→R³; Jf, Jg shape (3,3); gradient shape (3,).
- Mô hình / công thức: ∇(fᵀg) = Jfᵀ·g + Jgᵀ·f. Với f = Mx, g = x∘x: Mᵀ(x∘x) + 2x∘(Mx).
- Giả định, điểm đặc biệt của đề: Thứ tự: Jacobian chuyển vị nhân hàm kia; không đổi chỗ các thừa số.

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| ∇(fᵀg) = Jfᵀg + Jgᵀf | như trên | Đúng | (3.11), tr. 9 viết ∇f·g + ∇g·f, trong đó ∇f của slide chính là Jfᵀ; slide lưu ý không giao hoán được thừa số |
| Đề | f = Mx, g = x∘x | Khác slide | VD 10, tr. 9 dùng f = (x, x + y, y), g = (x, x − y, y), đáp án (4x, 0). Chạy thử với hàm của slide tại (1,3; −0,7): công thức tích ra (5,2; 0), gradient số trực tiếp ra (5,2; 0) = (4x, 0) |
| Shape / quy ước | gradient shape (n,), Jacobian shape (m, n) | Khác quy ước | Slide định nghĩa ∇f của f: Rᵐ → Rⁿ là ma trận m×n với phần tử ∂fⱼ/∂xᵢ (3.9, tr. 8), tức là Jacobian của nhóm chuyển vị. Hai cách cho cùng nội dung; khi so với slide phải chuyển vị |

*Cột đối chiếu do Anh Hoàng điền thay ngày 10/12/2026 theo slide `Math_for_ML_chapter3_4.pdf` (số trang của file PDF), PROMPT_LOG [C2-03]; Quốc Trí kiểm lại khi qua GATE 1.*

**Phân tích đã chốt:** như mục "AI trả lời" ở trên, sau khi người làm đối chiếu bài giảng.

## 3. Hướng giải (template T0b) · GATE 2
**Các bước giải:**
1. Tính Jf, Jg bằng số tại x = (1,2,−1).
2. Áp quy tắc tích.
3. So với gradient số trực tiếp của fᵀg và đáp án tay (15, 2, 7).

**Hàm cần tự cài:** `numerical_jacobian`, `numerical_gradient`
**Thư viện:** được dùng `numpy` (phép toán phần tử, `np.sum`, `np.sqrt`…) · bị cấm `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` trong phần cài đặt (RULES §4).

**Spec chốt:** xem `chapters/ch3_matrix_calculus/spec.md`.

**Đáp án đối chiếu (hệ thống hóa sau khi có code, xem lưu ý đầu hồ sơ):**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | M=[[1,2,0],[0,1,3],[4,0,1]], x=(1,2,−1) | (15, 2, 7) | atol 1e-6 |
| 2 | Tính chất | gradient số trực tiếp | = quy tắc tích | atol 1e-6 |
| 3 | Biên | đổi thứ tự Jf·g | (9,7,5) ≠ (15,2,7) | — |

## 4. Code (template T1)
- Hàm: `mlmath/ch3.py::numerical_jacobian`, `numerical_gradient`
- Script giải bài: `chapters/ch3_matrix_calculus/bai/quy_tac_tich_de_mau3.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch về công thức (đã kiểm bằng test và tính tay). 

## 5. Hiểu code · GATE 3
Bản nháp: mỗi số hạng giữ nguyên thứ tự thừa số vì Jf là (3,3) tác động lên g. Hoán vị thành g·Jfᵀ cho kết quả khác (9,7,5), minh họa phép nhân ma trận không giao hoán.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch3_matrix_calculus/bai/quy_tac_tich_de_mau3.py`:
```text
quy tắc tích : [15.  2.  7.] 
trực tiếp    : [15.  2.  7.] 
tính tay     : [15.  2.  7.]
sai số tương đối: quy tắc vs tay 1.8e-12 | trực tiếp vs tay 1.0e-11
đổi thứ tự (g·Jfᵀ) sai shape/giá trị: [9. 7. 5.] ≠ [15.  2.  7.]
```

**Diễn giải:** Dạng fᵀg gặp ở hàm mất mát bình phương: ‖Ax−b‖² = rᵀr với r = Ax−b.

## 7. Test kết quả · GATE 4
- File: `chapters/ch3_matrix_calculus/tests/`
- `test_ch3_examples.py::test_sample3_product_rule`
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
