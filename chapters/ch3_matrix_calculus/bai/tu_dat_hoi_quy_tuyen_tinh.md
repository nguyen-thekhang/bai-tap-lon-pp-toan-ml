# Tự đặt (ứng dụng ML): gradient và Hessian của hồi quy tuyến tính

**Chương:** 3 · **Loại:** tự đặt (ứng dụng ML)
**Người làm:** Quốc Trí (phamquoctri-vsc) · **Người phản biện:** (điền) · **Công cụ AI:** Claude Sonnet 5.5 (giao diện claude.ai, ghi theo thông tin phiên bản hiển thị trong cuộc trò chuyện; nếu bạn đã đổi model giữa chừng, sửa lại cho đúng) · **Mã prompt:** [Ch3-02], [Ch3-05]

> **Lưu ý hồ sơ (bổ sung 04/12/2026):** hồ sơ này được dựng lại từ `spec.md`, mã, test và script hiện có; mục 2–3 **không phải transcript nguyên văn** của lúc làm. Mã `mlmath/ch3.py` được sinh bằng Claude trước khi viết test và spec, nên đáp án ở mục 3 được hệ thống hóa **sau** khi code đã tồn tại, không phải chốt trước code như GATE 2 yêu cầu. Người làm cần đối chiếu bài giảng gốc và xác nhận phần hiểu mã bằng lời của mình (mục 5).

## 1. Đề bài
Dữ liệu (xᵢ, yᵢ) = (0,1), (1,3), (2,2), (3,5), mô hình y ≈ w₀ + w₁x. Tính gradient và Hessian của L(w) = ‖Xw − y‖² (có thể thêm chính quy hóa λ‖w‖²), tìm w* tại gradient bằng 0 và xác nhận Hessian xác định dương.

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** xem [Ch3-02], [Ch3-05] trong PROMPT_LOG.md

**AI trả lời (tóm tắt các ý chính):** *(dựng lại)*
- Dạng toán / kiến thức: Hàm mất mát bình phương tối thiểu (hồi quy tuyến tính).
- Đại lượng, ký hiệu, shape: X shape (4,2), y shape (4,), w shape (2,), ∇L shape (2,), H shape (2,2).
- Mô hình / công thức: ∇L = 2Xᵀ(Xw − y) + 2λw; H = 2XᵀX + 2λI. Phương trình chuẩn (XᵀX)w = Xᵀy ⇒ w* = (1.1, 1.1).
- Giả định, điểm đặc biệt của đề: X đủ hạng cột nên H xác định dương.

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| ∇L = 2Xᵀ(Xw − y) + 2λw | như trên | Đúng | 3.6.4, tr. 11 cho phần 2Xᵀ(Xw − y); phần 2λw từ ‖w‖² → 2w (bảng tr. 14) |
| H = 2XᵀX + 2λI xác định dương khi X đủ hạng cột | như trên | Đúng | Hessian và điều kiện cực tiểu: tr. 5; tiêu chuẩn Sylvester: Math_for_ML_chapter1_2.pdf, tr. 46 |

*Cột đối chiếu do Anh Hoàng điền thay ngày 10/12/2026 theo slide `Math_for_ML_chapter3_4.pdf` (số trang của file PDF), PROMPT_LOG [C2-03]; Quốc Trí kiểm lại khi qua GATE 1.*

**Phân tích đã chốt:** như mục "AI trả lời" ở trên, sau khi người làm đối chiếu bài giảng.

## 3. Hướng giải (template T0b) · GATE 2
**Các bước giải:**
1. Tính tay XᵀX = [[4,6],[6,14]], Xᵀy = (11,22) ⇒ w* = (1.1,1.1); H = [[8,12],[12,28]].
2. Kiểm gradient tại w* ≈ 0, Hessian số = giải tích.
3. Sylvester: 8 > 0 và det = 80 > 0 ⇒ xác định dương.
4. Thêm λ = 0.5.

**Hàm cần tự cài:** `loss_linreg`, `grad_linreg`, `hess_linreg`; kiểm tra Sylvester bằng `leading_principal_minors` và `sylvester_positive_definite(A, tol=1e-12) -> bool` của Ch2 (Khang thay cho `ch3._det` ngày 11/12/2026).
**Thư viện:** được dùng `numpy` (phép toán phần tử, `np.sum`, `np.sqrt`…) · bị cấm `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` trong phần cài đặt (RULES §4).

**Spec chốt:** xem `chapters/ch3_matrix_calculus/spec.md`.

**Đáp án đối chiếu (hệ thống hóa sau khi có code, xem lưu ý đầu hồ sơ):**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | dữ liệu đề | w* = (1.1, 1.1); H = [[8,12],[12,28]] | 1e-12 |
| 2 | Tính chất | H | định thức con chính 8, 80 > 0 | — |
| 3 | Đạo hàm số | w ngẫu nhiên | rel < 1e-6 | — |
| 4 | Biên | shape không khớp | ValueError | — |

## 4. Code (template T1)
- Hàm: `mlmath/ch3.py::loss_linreg`, `grad_linreg`, `hess_linreg`
- Script giải bài: `chapters/ch3_matrix_calculus/bai/tu_dat_hoi_quy_tuyen_tinh.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch về công thức (đã kiểm bằng test và tính tay). 

## 5. Hiểu code · GATE 3
Bản nháp: gradient bằng 0 chính là phương trình chuẩn của Ch1 (XᵀX)w = Xᵀy. Hessian 2XᵀX không phụ thuộc w và xác định dương nên L lồi chặt, chỉ có một cực tiểu và nó là toàn cục. Thêm λ cộng 2λ vào đường chéo, làm H xác định dương ngay cả khi X thiếu hạng.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch3_matrix_calculus/bai/tu_dat_hoi_quy_tuyen_tinh.py`:
```text
gradient giải tích tại w* = [1.77635684e-15 3.55271368e-15] (mong đợi 0)
gradient số tại w*       = [ 0. -0.]
Hessian giải tích 2XᵀX =
 [[ 8. 12.]
 [12. 28.]] 
Hessian số:
 [[ 8. 12.]
 [12. 28.]]
định thức con chính: [8.0, 80.0] → xác định dương: True
L(w*) = 2.6999999999999997 ; L(w*+(0.1, 0)) = 2.74 (lớn hơn: w* là cực tiểu)
với λ=0.5, Hessian = 2XᵀX + λ·2I:
 [[ 9. 12.]
 [12. 29.]]
```

**Diễn giải:** w* = (1.1, 1.1) là đường thẳng hồi quy ŷ = 1.1 + 1.1x. Hessian xác định dương là cơ sở để gradient descent và Newton ở Ch5 hội tụ về nghiệm này.

## 7. Test kết quả · GATE 4
- File: `chapters/ch3_matrix_calculus/tests/`
- `test_ch3_examples.py::test_custom_ml_linear_regression_hessian_pd`
- `test_ch3_hand_values.py::test_hand_linreg`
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
