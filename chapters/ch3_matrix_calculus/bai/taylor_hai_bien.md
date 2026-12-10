# Khai triển Taylor bậc 1 và 2 của hàm hai biến

**Chương:** 3 · **Loại:** cài đặt bắt buộc
**Người làm:** Quốc Trí (phamquoctri-vsc) · **Người phản biện:** (điền) · **Công cụ AI:** Claude Sonnet 5.5 (giao diện claude.ai, ghi theo thông tin phiên bản hiển thị trong cuộc trò chuyện; nếu bạn đã đổi model giữa chừng, sửa lại cho đúng) · **Mã prompt:** [Ch3-02], [Ch3-03], [Ch3-05]

> **Lưu ý hồ sơ (bổ sung 04/12/2026):** hồ sơ này được dựng lại từ `spec.md`, mã, test và script hiện có; mục 2–3 **không phải transcript nguyên văn** của lúc làm. Mã `mlmath/ch3.py` được sinh bằng Claude trước khi viết test và spec, nên đáp án ở mục 3 được hệ thống hóa **sau** khi code đã tồn tại, không phải chốt trước code như GATE 2 yêu cầu. Người làm cần đối chiếu bài giảng gốc và xác nhận phần hiểu mã bằng lời của mình (mục 5).

## 1. Đề bài
Khai triển Taylor bậc 1 và bậc 2 của hàm 2 biến; vẽ sai số xấp xỉ khi điểm tiến gần tâm khai triển. (Bài chọn: f(x, y) = eˣ sin y tại x₀ = (0.5, 0.8).)

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** xem [Ch3-02], [Ch3-03], [Ch3-05] trong PROMPT_LOG.md

**AI trả lời (tóm tắt các ý chính):** *(dựng lại)*
- Dạng toán / kiến thức: Xấp xỉ hàm nhiều biến.
- Đại lượng, ký hiệu, shape: x₀, x shape (2,); ∇f shape (2,); H shape (2,2).
- Mô hình / công thức: Bậc 1: f(x₀) + ∇fᵀd; bậc 2: thêm ½dᵀH d, d = x − x₀. Sai số O(‖d‖²) và O(‖d‖³).
- Giả định, điểm đặc biệt của đề: f đủ trơn (C³).

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| Bậc 1: f(x₀) + ∇fᵀd; bậc 2: thêm ½dᵀHd | như trên | Đúng | (3.19), (3.20), tr. 16 |
| Sai số O(‖d‖²) và O(‖d‖³) | như trên | Đúng, chặt hơn slide | slide ghi o(δ) và o(δ²) (tr. 16); bậc O(‖d‖²), O(‖d‖³) cần f thuộc C³ như giả định ở trên |

*Cột đối chiếu do Anh Hoàng điền thay ngày 10/12/2026 theo slide `Math_for_ML_chapter3_4.pdf` (số trang của file PDF), PROMPT_LOG [C2-03]; Quốc Trí kiểm lại khi qua GATE 1.*

**Phân tích đã chốt:** như mục "AI trả lời" ở trên, sau khi người làm đối chiếu bài giảng.

## 3. Hướng giải (template T0b) · GATE 2
**Các bước giải:**
1. Tính tay ∇f = eˣ(sin y, cos y), H = eˣ[[sin y, cos y],[cos y, −sin y]].
2. Tính `taylor_1`, `taylor_2` theo hướng d, t từ 1e-3 đến 1.
3. Vẽ log-log, ước lượng độ dốc.

**Hàm cần tự cài:** `mlmath.ch3.taylor_1(f, grad, x0, x)`, `taylor_2(f, grad, hess, x0, x)`
**Thư viện:** được dùng `numpy` (phép toán phần tử, `np.sum`, `np.sqrt`…) · bị cấm `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` trong phần cài đặt (RULES §4).

**Spec chốt:** xem `chapters/ch3_matrix_calculus/spec.md`.

**Đáp án đối chiếu (hệ thống hóa sau khi có code, xem lưu ý đầu hồ sơ):**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | f=x² tại 1, x=1.5 | 2.0 (bậc 1), 2.25 (bậc 2) | 1e-12 |
| 2 | Tính chất | eˣ sin y | độ dốc log-log ≈ 2 và ≈ 3 | — |
| 3 | Biên | x = x₀ | bằng f(x₀) | 1e-12 |

## 4. Code (template T1)
- Hàm: `mlmath/ch3.py::taylor_1`, `taylor_2`
- Script giải bài: `chapters/ch3_matrix_calculus/bai/taylor_hai_bien.py`
- AI có sai lệch so với hướng giải không? Công thức đúng; chỉ lệch **tên hàm** (`taylor_order1/2` thay vì `taylor_1/2` trong khung nhóm), phát hiện khi đọc khung `ch3.py` và sửa trước khi commit ([Ch3-03]). 

## 5. Hiểu code · GATE 3
Bản nháp: bậc 1 bỏ qua số hạng cong nên sai số tỷ lệ t²; thêm số hạng Hessian thì sai số còn t³, nên khi t giảm 10 lần sai số giảm 100 và 1000 lần.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch3_matrix_calculus/bai/taylor_hai_bien.py`:
```text
t        sai số bậc 1   sai số bậc 2
1.0e-03  2.29e-07      2.01e-10
1.1e-02  2.70e-05      2.56e-07
1.2e-01  3.48e-03      3.37e-04
1.0e+00  5.11e-01      2.83e-01
độ dốc log-log (t nhỏ): bậc 1 ≈ 2.01, bậc 2 ≈ 3.00
đã lưu taylor_error.png
```

![taylor_error.png](../figures/taylor_error.png)

**Diễn giải:** Taylor bậc 2 là cơ sở của phương pháp Newton (Ch5): xấp xỉ hàm mục tiêu bằng parabol tại điểm hiện tại.

## 7. Test kết quả · GATE 4
- File: `chapters/ch3_matrix_calculus/tests/`
- `test_ch3_taylor.py::test_taylor_orders`, `test_taylor_exact_at_center`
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
