# Gradient số bằng sai phân tiến và trung tâm; sai số theo δ

**Chương:** 3 · **Loại:** cài đặt bắt buộc
**Người làm:** Quốc Trí (phamquoctri-vsc) · **Người phản biện:** (điền) · **Công cụ AI:** Claude Sonnet 5.5 (giao diện claude.ai, ghi theo thông tin phiên bản hiển thị trong cuộc trò chuyện; nếu bạn đã đổi model giữa chừng, sửa lại cho đúng) · **Mã prompt:** [Ch3-01], [Ch3-02], [Ch3-04]

> **Lưu ý hồ sơ (bổ sung 04/12/2026):** hồ sơ này được dựng lại từ `spec.md`, mã, test và script hiện có; mục 2–3 **không phải transcript nguyên văn** của lúc làm. Mã `mlmath/ch3.py` được sinh bằng Claude trước khi viết test và spec, nên đáp án ở mục 3 được hệ thống hóa **sau** khi code đã tồn tại, không phải chốt trước code như GATE 2 yêu cầu. Người làm cần đối chiếu bài giảng gốc và xác nhận phần hiểu mã bằng lời của mình (mục 5).

## 1. Đề bài
Cài `numerical_gradient` bằng sai phân tiến và sai phân trung tâm; vẽ sai số theo δ trên thang log để thấy bậc o(δ) và o(δ²). Kiểm chứng: sai số tương đối gradient giải tích – số < 1e-6 (trung tâm, δ ≈ 1e-5), thử nhiều δ; dùng A không đối xứng khi test xᵀAx.

## 2. AI phân tích bài toán (template T0) · GATE 1
**Prompt:** xem [Ch3-01], [Ch3-02], [Ch3-04] trong PROMPT_LOG.md

**AI trả lời (tóm tắt các ý chính):** *(dựng lại)*
- Dạng toán / kiến thức: Xấp xỉ đạo hàm bằng sai phân hữu hạn (giải tích số, Chương 3).
- Đại lượng, ký hiệu, shape: f: Rⁿ→R, x shape (n,), gradient shape (n,) (vector cột), δ > 0.
- Mô hình / công thức: central: [f(x+δeᵢ) − f(x−δeᵢ)]/(2δ), sai số O(δ²); forward: [f(x+δeᵢ) − f(x)]/δ, sai số O(δ). Khai triển Taylor: hiệu hai điểm đối xứng triệt tiêu số hạng bậc chẵn.
- Giả định, điểm đặc biệt của đề: x là mảng 1 chiều float64; f trả số thực; không sửa x của người gọi.

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide số mấy) |
|---|---|---|---|
| Sai phân tiến [f(x + δeᵢ) − f(x)]/δ, sai số bậc δ | như trên | Đúng | (3.16), tr. 15 |
| Sai phân trung tâm [f(x + δeᵢ) − f(x − δeᵢ)]/(2δ), sai số bậc δ² | như trên | Đúng | (3.18), tr. 15; slide giải thích bằng hình cát tuyến PN, tr. 16 |
| Áp dụng cho từng biến của hàm nhiều biến | như trên | Đúng | 3.7.2b, tr. 16 |
| δ quá nhỏ làm sai số tăng lại | nêu ở mục 6 | Thiếu trên slide | slide chỉ nói “δ đủ bé”; hiện tượng sai số làm tròn do nhóm đo (Hình 3 trong báo cáo) |
| Shape / quy ước | gradient shape (n,), Jacobian shape (m, n) | Khác quy ước | Slide định nghĩa ∇f của f: Rᵐ → Rⁿ là ma trận m×n với phần tử ∂fⱼ/∂xᵢ (3.9, tr. 8), tức là Jacobian của nhóm chuyển vị. Hai cách cho cùng nội dung; khi so với slide phải chuyển vị |

*Cột đối chiếu do Anh Hoàng điền thay ngày 10/12/2026 theo slide `Math_for_ML_chapter3_4.pdf` (số trang của file PDF), PROMPT_LOG [C2-03]; Quốc Trí kiểm lại khi qua GATE 1.*

**Phân tích đã chốt:** như mục "AI trả lời" ở trên, sau khi người làm đối chiếu bài giảng.

## 3. Hướng giải (template T0b) · GATE 2
**Các bước giải:**
1. Sao chép x thành float64, báo `ValueError` nếu không 1 chiều.
2. Với mỗi i: cộng/trừ δ vào xᵢ, gọi f, tính hiệu chia (2δ) hoặc δ; khôi phục xᵢ.
3. Quét δ từ 1e-14 đến 1 và vẽ log-log sai số tương đối với cos(x) (đạo hàm đúng của Σ sin xᵢ).

**Hàm cần tự cài:** `mlmath.ch3.numerical_gradient(f, x, delta=1e-5, method='central')` · shape `(n,)` → `(n,)`
**Thư viện:** được dùng `numpy` (phép toán phần tử, `np.sum`, `np.sqrt`…) · bị cấm `sympy.diff`, `jax.grad`, `torch.autograd`, `np.linalg.*` trong phần cài đặt (RULES §4).

**Spec chốt:** xem `chapters/ch3_matrix_calculus/spec.md`.

**Đáp án đối chiếu (hệ thống hóa sau khi có code, xem lưu ý đầu hồ sơ):**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | f = x·x tại (1,2) | (2, 4) | 1e-6 |
| 2 | Công thức đóng | xᵀAx với A không đối xứng | (A+Aᵀ)x | rel < 1e-6 |
| 3 | Tính chất | Σ sin xᵢ, δ = 1e-5 | cos x; forward kém central ≥ 10 lần | rel < 1e-9 (central) |
| 4 | Biên | n = 1; x chứa 0; f trả int; x không bị sửa | đúng/không đổi | 1e-8 |

## 4. Code (template T1)
- Hàm: `mlmath/ch3.py::numerical_gradient` (commit ee39b4d; bản docstring/ValueError đầy đủ: điền hash)
- Script giải bài: `chapters/ch3_matrix_calculus/bai/numerical_gradient_delta.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch về công thức (đã kiểm bằng test và tính tay). 

## 5. Hiểu code · GATE 3
Bản nháp (người làm sửa lại bằng lời mình): `x[i] = old` ở cuối vòng lặp khôi phục tọa độ, nếu quên nhiễu của i dồn sang i+1 và gradient sai âm thầm. `f(x.copy())` để nếu f lỡ sửa đầu vào thì không phá x. Sai số tổng ≈ sai số xấp xỉ (∝ δ² hoặc δ) + sai số làm tròn (∝ ε/δ, ε≈1e-16), nên đồ thị có hình chữ V; đáy ở δ ≈ ε^(1/3) ≈ 6e-6 (trung tâm) và ≈ ε^(1/2) ≈ 1e-8 (tiến).

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch3_matrix_calculus/bai/numerical_gradient_delta.py`:
```text
δ          forward      central
1e-01     6.00e-02   1.67e-03
1e-03     6.05e-04   1.67e-07
1e-05     6.05e-06   2.03e-11
1e-08     1.51e-08   2.95e-09
1e-12     1.15e-04   1.42e-04
forward: δ tối ưu ≈ 1.8e-08, sai số nhỏ nhất 7.3e-09
central: δ tối ưu ≈ 5.6e-06, sai số nhỏ nhất 4.7e-12
đã lưu delta_error.png
```

![delta_error.png](../figures/delta_error.png)

**Diễn giải:** Với hàm trơn, dùng sai phân trung tâm, δ ≈ 1e-5 cho sai số ~1e-11; δ quá nhỏ (1e-12) làm sai số tăng lại lên ~1e-4 do làm tròn. Ch5 (GD, Newton) và Ch6 dùng hàm này nên chọn δ theo vùng đáy chữ V.

## 7. Test kết quả · GATE 4
- File: `chapters/ch3_matrix_calculus/tests/`
- `test_ch3_numerical.py::test_linear`, `test_quadratic_nonsymmetric`, `test_least_squares`, `test_sin_central_better_than_forward`, `test_does_not_mutate_input`, `test_edge_n1_zero_and_int_return`, `test_bad_shape_and_method`
- `test_ch3_no_forbidden.py` (test tĩnh `ast`)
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
