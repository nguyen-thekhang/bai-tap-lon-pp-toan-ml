# Ước lượng hợp lý cực đại cho phân phối chuẩn k chiều

**Chương:** 6 · **Loại:** đề mẫu · **Nguồn:** VD3, slide tr. 25
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter5_6.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch6.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Tìm ước lượng ML cho vector kỳ vọng μ và ma trận hiệp phương sai Λ của vector ngẫu nhiên có phân phối chuẩn k chiều; kiểm tra trên 5000 mẫu 3 chiều sinh từ μ = (1, −1, 2), Λ = LLᵀ.

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: MLE nhiều chiều, đạo hàm theo vector và ma trận (Ch3)
- Đại lượng, ký hiệu: Λ⁻¹ là ma trận chính xác; ∇_μ, ∇_{Λ⁻¹} của log L
- Công thức: μ̂ = X̄; Λ̂ = (1/n)Σ(Xᵢ − X̄)(Xᵢ − X̄)ᵀ
- Giả định, điểm đặc biệt: Λ̂ chia n nên bằng (n − 1)/n lần hiệp phương sai mẫu điều chỉnh

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Hệ (*) và nghiệm (**) | như trên | Đúng | tr. 25 |

## 3. Hướng giải (template T0b) · GATE 2
1. Sinh dữ liệu.
2. Tính μ̂, Λ̂ bằng mle_mvn.
3. So với Λ thật và với S′²·(n − 1)/n.

**Hàm dùng:** `mle_mvn`, `sample_mean_vector_and_cov`, `loglik_mvn`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính chất | n = 5000 | Λ̂ = (n − 1)/n·S′² | 1e-12 |
| 2 | Thư viện | mẫu | scipy.stats.multivariate_normal.logpdf cho log L | 1e-10 |

## 4. Code (template T1)
- Hàm: `mle_mvn`, `sample_mean_vector_and_cov`, `loglik_mvn`
- Script giải bài: `chapters/ch6_estimation/bai/mle_chuan_nhieu_chieu.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `mle_mvn` tâm hoá dữ liệu rồi lấy (1/n)·DᵀD; `loglik_mvn` tính log det bằng Cholesky (Ch2) và Λ⁻¹ bằng `inverse_gj` (Ch1).

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch6_estimation/bai/mle_chuan_nhieu_chieu.py`:
```text
μ̂ = [ 0.9973 -1.0128  2.0179]
Λ̂ =
 [[ 0.9973  0.509  -0.2922]
 [ 0.509   1.7147  0.3446]
 [-0.2922  0.3446  0.8801]]
Λ thật = L Lᵀ =
 [[ 1.    0.5  -0.3 ]
 [ 0.5   1.69  0.33]
 [-0.3   0.33  0.89]]
Λ̂ (MLE, chia n) = (n − 1)/n · S′²: True
```

**Diễn giải:** μ̂ và Λ̂ gần tham số thật (sai lệch lớn nhất cỡ 0,03). Đây là bước học tham số của bộ phân loại Gauss sinh.

## 7. Test kết quả · GATE 4
- File: `chapters/ch6_estimation/tests/test_ch6_bai.py`
- `test_mle_chuan_nhieu_chieu` và `test_ch6.py::test_loglik_mvn_vs_scipy`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Đạo hàm theo Λ thay vì Λ⁻¹ làm hệ phương trình phức tạp hơn nhiều.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
