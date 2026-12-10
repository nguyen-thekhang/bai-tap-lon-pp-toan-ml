# Tự đặt (ứng dụng ML, thêm): loss logistic, gradient, Hessian

**Chương:** 3 · **Loại:** tự đặt (ứng dụng ML)
**Người làm:** Quốc Trí (phamquoctri-vsc) · **Người phản biện:** (điền) · **Công cụ AI:** Claude Sonnet 5.5 (giao diện claude.ai, ghi theo thông tin phiên bản hiển thị trong cuộc trò chuyện; nếu bạn đã đổi model giữa chừng, sửa lại cho đúng) · **Mã prompt:** [Ch3-02], [Ch3-05]

> **Lưu ý hồ sơ (bổ sung 04/12/2026):** hồ sơ này được dựng lại từ `spec.md`, mã, test và script hiện có; mục 2–3 **không phải transcript nguyên văn** của lúc làm. Mã `mlmath/ch3.py` được sinh bằng Claude trước khi viết test và spec, nên đáp án ở mục 3 được hệ thống hóa **sau** khi code đã tồn tại, không phải chốt trước code như GATE 2 yêu cầu. Người làm cần đối chiếu bài giảng gốc và xác nhận phần hiểu mã bằng lời của mình (mục 5).

## 1. Đề bài
Dữ liệu 1 chiều x = (−2,−1,0,1,2,3), nhãn y = (0,0,1,0,1,1), thêm hệ số chặn. Tính loss, gradient, Hessian của loss logistic tại w = (0.1, 0.5) và kiểm tra bằng đạo hàm số; kiểm tra ổn định số học với điểm số 1000.

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** xem [Ch3-02], [Ch3-05] trong PROMPT_LOG.md

**AI trả lời (tóm tắt các ý chính):** *(dựng lại)*
- Dạng toán / kiến thức: Hàm mất mát entropy chéo của hồi quy logistic.
- Đại lượng, ký hiệu, shape: X shape (6,2), y shape (6,), w shape (2,); ∇L shape (2,), H shape (2,2).
- Mô hình / công thức: L = (1/n)Σ[log(1+e^zᵢ) − yᵢzᵢ]; ∇L = (1/n)Xᵀ(σ(Xw) − y); H = (1/n)Xᵀdiag(σ(1−σ))X.
- Giả định, điểm đặc biệt của đề: y ∈ {0,1}; dùng `logaddexp` và sigmoid tách nhánh dấu để tránh tràn số.

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| ∇L = (1/n)Xᵀ(σ(Xw) − y); H = (1/n)Xᵀdiag(σ(1 − σ))X | như trên | Không có trên slide | slide không có hồi quy logistic; công thức suy từ quy tắc chuỗi (3.13, tr. 9) và 3.6.2 (tr. 10), kiểm bằng đạo hàm số trong test |

*Cột đối chiếu do Anh Hoàng điền thay ngày 10/12/2026 theo slide `Math_for_ML_chapter3_4.pdf` (số trang của file PDF), PROMPT_LOG [C2-03]; Quốc Trí kiểm lại khi qua GATE 1.*

**Phân tích đã chốt:** như mục "AI trả lời" ở trên, sau khi người làm đối chiếu bài giảng.

## 3. Hướng giải (template T0b) · GATE 2
**Các bước giải:**
1. Suy công thức gradient và Hessian.
2. Cài `loss_logistic`, `grad_logistic`, `hess_logistic`, `sigmoid`.
3. So với đạo hàm số; kiểm tra Hessian xác định dương; thử z = 1000.

**Hàm cần tự cài:** `loss_logistic`, `grad_logistic`, `hess_logistic`, `sigmoid`
**Thư viện:** được dùng `numpy` (phép toán phần tử, `np.sum`, `np.sqrt`…) · bị cấm `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` trong phần cài đặt (RULES §4).

**Spec chốt:** xem `chapters/ch3_matrix_calculus/spec.md`.

**Đáp án đối chiếu (hệ thống hóa sau khi có code, xem lưu ý đầu hồ sơ):**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | w=0, X=[[1]], y=1 | L = ln 2, ∇L = −0.5, H = 0.25 | 1e-12 |
| 2 | Đạo hàm số | dữ liệu đề | rel < 1e-7 / 1e-5 | — |
| 3 | Tính chất | H | xác định dương | — |
| 4 | Biên | điểm số 1000 | loss hữu hạn | — |

## 4. Code (template T1)
- Hàm: `mlmath/ch3.py::loss_logistic` …
- Script giải bài: `chapters/ch3_matrix_calculus/bai/tu_dat_logistic.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch về công thức (đã kiểm bằng test và tính tay). 

## 5. Hiểu code · GATE 3
Bản nháp: ∇L = Xᵀ(σ − y)/n có dạng giống hồi quy tuyến tính, với sai số thay bằng σ − y. `logaddexp(0, z)` thay cho log(1+eᶻ) để không tràn khi z lớn.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch3_matrix_calculus/bai/tu_dat_logistic.py`:
```text
loss = 0.501215
gradient giải tích: [ 0.073879 -0.222864] | số: [ 0.073879 -0.222864] | sai số tương đối: 3.3e-11
Hessian giải tích:
 [[0.208509 0.061926]
 [0.061926 0.549733]] 
sai số tương đối vs số: 4.9e-09
định thức con chính: [0.208509, 0.11079] → xác định dương: True
ổn định số học: loss với điểm số 1000 = 0.0
```

**Diễn giải:** Gradient và Hessian này được Ch5 dùng cho gradient descent và Newton huấn luyện hồi quy logistic, và dùng trong pipeline tích hợp C1.

## 7. Test kết quả · GATE 4
- File: `chapters/ch3_matrix_calculus/tests/`
- `test_ch3_examples.py::test_custom_ml_logistic`, `test_logistic_stable_for_large_scores`
- `test_ch3_hand_values.py::test_hand_logistic_at_zero`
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
