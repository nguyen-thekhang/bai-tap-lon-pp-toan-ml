# Tự đặt (cơ bản): gradient của ‖AXB − C‖²_F với ma trận 3×3

**Chương:** 3 · **Loại:** tự đặt (cơ bản)
**Người làm:** Quốc Trí (phamquoctri-vsc) · **Người phản biện:** (điền) · **Công cụ AI:** Claude, phiên bản: (điền) · **Mã prompt:** [Ch3-xx] (điền từ PROMPT_LOG.md)

> **Lưu ý hồ sơ (bổ sung 04/12/2026):** hồ sơ này được dựng lại từ `spec.md`, mã, test và script hiện có; mục 2–3 **không phải transcript nguyên văn** của lúc làm. Mã `mlmath/ch3.py` được sinh bằng Claude trước khi viết test và spec, nên đáp án ở mục 3 được hệ thống hóa **sau** khi code đã tồn tại, không phải chốt trước code như GATE 2 yêu cầu. Người làm cần đối chiếu bài giảng gốc và xác nhận phần hiểu mã bằng lời của mình (mục 5).

## 1. Đề bài
Cho A = diag(1,2,3), B = I₃, C = 0, X = ma trận toàn số 1 (3×3). Tính ∇ₓf với f(X) = ‖AXB − C‖²_F và kiểm tra bằng đạo hàm số; thử thêm ma trận ngẫu nhiên (seed 7).

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** (điền mã [Ch3-xx] trong PROMPT_LOG.md)

**AI trả lời (tóm tắt các ý chính):** *(dựng lại)*
- Dạng toán / kiến thức: Đạo hàm hàm hợp nhiều lớp theo biến ma trận.
- Đại lượng, ký hiệu, shape: A,B,C,X shape (3,3); ∇f shape (3,3).
- Mô hình / công thức: ∇f = 2Aᵀ(AXB − C)Bᵀ.
- Giả định, điểm đặc biệt của đề: Các ma trận cùng cỡ 3×3.

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| Công thức | như trên | (điền sau khi đối chiếu slide) | (điền) |
| Shape / quy ước | như trên | (điền) | (điền) |

**Phân tích đã chốt:** như mục "AI trả lời" ở trên, sau khi người làm đối chiếu bài giảng.

## 3. Hướng giải (template T0b) · GATE 2
**Các bước giải:**
1. Tính tay: 2·A·A·X = 2·diag(1,4,9)·X.
2. Gọi `grad_composite` và `numerical_matrix_gradient`.
3. So với đáp án tay và ma trận ngẫu nhiên.

**Hàm cần tự cài:** `grad_composite`, `numerical_matrix_gradient`
**Thư viện:** được dùng `numpy` (phép toán phần tử, `np.sum`, `np.sqrt`…) · bị cấm `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` trong phần cài đặt (RULES §4).

**Spec chốt:** xem `chapters/ch3_matrix_calculus/spec.md`.

**Đáp án đối chiếu (hệ thống hóa sau khi có code, xem lưu ý đầu hồ sơ):**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | dữ liệu đề | [[2,2,2],[8,8,8],[18,18,18]] | 1e-12 |
| 2 | Đạo hàm số | ma trận ngẫu nhiên seed 7 | rel < 1e-5 | — |
| 3 | Biên | shape không khớp | ValueError | — |

## 4. Code (template T1)
- Hàm: `mlmath/ch3.py::grad_composite`
- Script giải bài: `chapters/ch3_matrix_calculus/bai/tu_dat_ham_hop_ma_tran.py`
- AI có sai lệch so với hướng giải không? (điền) 

## 5. Hiểu code · GATE 3
Bản nháp: quy tắc chuỗi theo ma trận: lớp ngoài cho 2(AXB − C), mỗi lần đi vào trong thì nhân Aᵀ bên trái và Bᵀ bên phải.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch3_matrix_calculus/bai/tu_dat_ham_hop_ma_tran.py`:
```text
giải tích:
 [[ 2.  2.  2.]
 [ 8.  8.  8.]
 [18. 18. 18.]] 
số:
 [[ 2.  2.  2.]
 [ 8.  8.  8.]
 [18. 18. 18.]]
sai số tương đối: giải tích vs tay 0.0e+00 | số vs tay 1.7e-11
ngẫu nhiên (seed 7): sai số tương đối 1.6e-11
```

**Diễn giải:** Cấu trúc AXB là dạng đơn giản của hai lớp tuyến tính liên tiếp trong mạng nơ-ron.

## 7. Test kết quả · GATE 4
- File: `chapters/ch3_matrix_calculus/tests/`
- `test_ch3_examples.py::test_custom_basic_composite_matrix`
- `test_ch3_hand_values.py::test_hand_composite`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một test ở trên.
- Kết quả `pytest`: (điền: `... passed`)

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào** của quy trình (phân tích / hướng giải / code)? (điền)
- Prompt nào hiệu quả, prompt nào không? (điền)
- Nếu bảo AI “giải bài này” ngay từ đầu thì sẽ bỏ sót điều gì? (điền)
- Cần thêm quy tắc vào RULES.md không? (điền)
