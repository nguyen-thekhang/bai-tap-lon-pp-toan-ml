# Tự đặt (cơ bản): gradient của ‖AXB − C‖²_F với ma trận 3×3

**Chương:** 3 · **Loại:** tự đặt (cơ bản)
**Người làm:** Quốc Trí (phamquoctri-vsc) · **Người phản biện:** (điền) · **Công cụ AI:** Claude Sonnet 5.5 (giao diện claude.ai, ghi theo thông tin phiên bản hiển thị trong cuộc trò chuyện; nếu bạn đã đổi model giữa chừng, sửa lại cho đúng) · **Mã prompt:** [Ch3-02], [Ch3-05]

> **Lưu ý hồ sơ (bổ sung 04/12/2026):** hồ sơ này được dựng lại từ `spec.md`, mã, test và script hiện có; mục 2–3 **không phải transcript nguyên văn** của lúc làm. Mã `mlmath/ch3.py` được sinh bằng Claude trước khi viết test và spec, nên đáp án ở mục 3 được hệ thống hóa **sau** khi code đã tồn tại, không phải chốt trước code như GATE 2 yêu cầu. Người làm cần đối chiếu bài giảng gốc và xác nhận phần hiểu mã bằng lời của mình (mục 5).

## 1. Đề bài
Cho A = diag(1,2,3), B = I₃, C = 0, X = ma trận toàn số 1 (3×3). Tính ∇ₓf với f(X) = ‖AXB − C‖²_F và kiểm tra bằng đạo hàm số; thử thêm ma trận ngẫu nhiên (seed 7).

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** xem [Ch3-02], [Ch3-05] trong PROMPT_LOG.md

**AI trả lời (tóm tắt các ý chính):** *(dựng lại)*
- Dạng toán / kiến thức: Đạo hàm hàm hợp nhiều lớp theo biến ma trận.
- Đại lượng, ký hiệu, shape: A,B,C,X shape (3,3); ∇f shape (3,3).
- Mô hình / công thức: ∇f = 2Aᵀ(AXB − C)Bᵀ.
- Giả định, điểm đặc biệt của đề: Các ma trận cùng cỡ 3×3.

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| ∇f = 2Aᵀ(AXB − C)Bᵀ | như trên | Đúng | slide có ‖AX − B‖²_F → 2Aᵀ(AX − B) (3.6.11, tr. 13); dạng có B bên phải suy từ quy tắc chuỗi (3.13, tr. 9) |

*Cột đối chiếu do Anh Hoàng điền thay ngày 10/12/2026 theo slide `Math_for_ML_chapter3_4.pdf` (số trang của file PDF), PROMPT_LOG [C2-03]; Quốc Trí kiểm lại khi qua GATE 1.*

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
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch về công thức (đã kiểm bằng test và tính tay). 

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
