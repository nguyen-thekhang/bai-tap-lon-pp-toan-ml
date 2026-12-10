# Ước lượng hợp lý cực đại cho phân phối chuẩn

**Chương:** 6 · **Loại:** đề mẫu · **Nguồn:** VD2, slide tr. 24
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter5_6.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch6.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Với mẫu ngẫu nhiên X₁, …, Xₙ của X ~ N(μ, σ²), tìm ước lượng ML cho μ và σ². Kiểm tra trên mẫu 200 giá trị sinh từ N(5, 2²).

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: phương pháp hợp lý cực đại, hệ phương trình hợp lý
- Đại lượng, ký hiệu: t = σ²; log L(μ, t) = −(n/2)log 2π − (n/2)log t − (1/2t)Σ(xᵢ − μ)²
- Công thức: μ̂ = X̄; σ̂² = S² = (1/n)Σ(xᵢ − X̄)²
- Giả định, điểm đặc biệt: σ̂² chia n (chệch), khác S′² chia n − 1

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Hệ phương trình hợp lý và nghiệm | như trên | Đúng | tr. 24 |

## 3. Hướng giải (template T0b) · GATE 2
1. Tính μ̂, σ̂² bằng mle_normal.
2. Đối chiếu scipy.stats.norm.fit.
3. Kiểm tra log L giảm khi lệch khỏi nghiệm.

**Hàm dùng:** `mle_normal`, `loglik_normal`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Thư viện | mẫu 200 giá trị | scipy.stats.norm.fit: (μ̂, σ̂) | 1e-9 |
| 2 | Tính chất | μ̂ ± 0,1; σ̂² ± 0,2 | log L nhỏ hơn | — |

## 4. Code (template T1)
- Hàm: `mle_normal`, `loglik_normal`
- Script giải bài: `chapters/ch6_estimation/bai/mle_chuan.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `mle_normal` trả (X̄, S²) với S² chia n; `loglik_normal` tính log L theo công thức trên slide.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch6_estimation/bai/mle_chuan.py`:
```text
μ̂ = 4.852675 (X̄ = 4.852675),  σ̂² = 3.418655 (S² chia n)
  log L(μ̂+0.1, σ̂²+0) − log L(μ̂, σ̂²) = -0.292513
  log L(μ̂-0.1, σ̂²+0) − log L(μ̂, σ̂²) = -0.292513
  log L(μ̂+0, σ̂²+0.2) − log L(μ̂, σ̂²) = -0.158606
  log L(μ̂+0, σ̂²-0.2) − log L(μ̂, σ̂²) = -0.185413
```

**Diễn giải:** μ̂ = X̄ = 4,85; σ̂² = 3,42 (gần 4 của tổng thể). Mọi điểm lệch khỏi (μ̂, σ̂²) đều cho log L nhỏ hơn.

## 7. Test kết quả · GATE 4
- File: `chapters/ch6_estimation/tests/test_ch6_bai.py`
- `test_mle_chuan` và `test_ch6.py::test_mle_normal_vs_scipy_fit`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Trả σ̂² chia n − 1 rồi gọi là MLE.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
