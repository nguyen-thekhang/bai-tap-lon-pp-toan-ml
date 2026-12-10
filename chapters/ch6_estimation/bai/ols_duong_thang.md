# Phương pháp bình phương tối thiểu cho f(x) = a + bx

**Chương:** 6 · **Loại:** đề mẫu (số liệu tự chọn) · **Nguồn:** VD1, slide tr. 22–23
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter5_6.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch6.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Từ n cặp quan sát (xᵢ, yᵢ), tìm f(x) = a + bx xấp xỉ Y(x) bằng phương pháp OLS. Slide chỉ cho công thức; nhóm chọn số liệu (1, 2), (2, 4), (3, 5) để tính tay.

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: cực tiểu tổng bình phương sai số, hệ phương trình chuẩn
- Đại lượng, ký hiệu: F(a, b) = Σ(a + bxᵢ − yᵢ)²
- Công thức: b = (mean(XY) − X̄·Ȳ)/(mean(X²) − X̄²); a = Ȳ − bX̄
- Giả định, điểm đặc biệt: các xᵢ không trùng hết nhau (nếu bằng nhau thì mẫu số 0)

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Hệ ∂F/∂a = ∂F/∂b = 0 và nghiệm (*) | như trên | Đúng | tr. 23 |
| (a, b) là cực tiểu duy nhất (A > 0, Δ > 0) | như trên | Đúng | tr. 23 |

## 3. Hướng giải (template T0b) · GATE 2
1. Tính tay a, b.
2. Gọi fit_line và ols_normal_equations (dùng inverse_gj của Ch1).
3. Kiểm tra F tăng khi lệch khỏi (a, b).

**Hàm dùng:** `fit_line`, `design_matrix_poly`, `ols_normal_equations`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | (1,2), (2,4), (3,5) | b = 1,5; a = 2/3 | 1e-12 |
| 2 | Thư viện | như trên | np.polyfit, np.linalg.lstsq | 1e-8 |

## 4. Code (template T1)
- Hàm: `fit_line`, `design_matrix_poly`, `ols_normal_equations`
- Script giải bài: `chapters/ch6_estimation/bai/ols_duong_thang.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `fit_line` dùng dạng tâm hoá b = Σ(x − x̄)(y − ȳ)/Σ(x − x̄)²; `ols_normal_equations` giải (XᵀX)w = Xᵀy bằng `inverse_gj` của Ch1 và báo lỗi khi XᵀX suy biến.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch6_estimation/bai/ols_duong_thang.py`:
```text
a = 0.666667 (2/3 = 0.666667), b = 1.500000
phương trình chuẩn (XᵀX)w = Xᵀy, w = [0.6667 1.5   ]
F(a, b) = 0.166667;  F(a + 0,1, b) = 0.196667;  F(a, b + 0,1) = 0.306667
```

**Diễn giải:** Đường hồi quy ŷ = 2/3 + 1,5x, tổng bình phương sai số nhỏ nhất bằng 1/6; dịch a hoặc b đi 0,1 đều làm F tăng.

## 7. Test kết quả · GATE 4
- File: `chapters/ch6_estimation/tests/test_ch6_bai.py`
- `test_ols_duong_thang` và `test_ch6.py::test_ols_vs_polyfit_and_lstsq`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Dùng X̄² thay cho mean(X²) trong mẫu số.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
