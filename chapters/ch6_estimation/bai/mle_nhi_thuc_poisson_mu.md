# Ước lượng hợp lý cực đại cho nhị thức, Poisson và mũ

**Chương:** 6 · **Loại:** bài tập trên slide · **Nguồn:** Bài tập, slide tr. 26
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter5_6.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch6.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Tìm ước lượng ML cho p của B(n, p), λ của phân phối Poisson và λ của phân phối mũ; kiểm tra trên mẫu 500 giá trị sinh từ B(10; 0,3), P(4), Exp(2,5).

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: MLE một tham số
- Đại lượng, ký hiệu: k mẫu, mỗi mẫu B(m, p)
- Công thức: p̂ = Σxᵢ/(k·m); λ̂_Poisson = X̄; λ̂_mũ = 1/X̄
- Giả định, điểm đặc biệt: log L lõm theo tham số nên nghiệm phương trình hợp lý là cực đại

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Đề bài tập | như trên | — | tr. 26 (slide không có lời giải; công thức tự lập theo VD2) |

## 3. Hướng giải (template T0b) · GATE 2
1. Lập log L, đạo hàm bằng 0.
2. Tính ước lượng trên mẫu.
3. Đối chiếu scipy.stats.expon.fit (floc = 0).

**Hàm dùng:** `mle_binomial_p`, `mle_poisson`, `mle_exponential`, `loglik_*`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | x = (3, 5, 4), m = 10 | p̂ = 0,4 | 1e-12 |
| 2 | Tính tay | x = (1, 2, 3, 6) | λ̂ = 3 | 1e-12 |
| 3 | Thư viện | x = (0,5; 1,5; 1) | 1/scale của expon.fit = 1 | 1e-9 |

## 4. Code (template T1)
- Hàm: `mle_binomial_p`, `mle_poisson`, `mle_exponential`, `loglik_*`
- Script giải bài: `chapters/ch6_estimation/bai/mle_nhi_thuc_poisson_mu.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: Ba hàm là công thức đóng; các hàm `loglik_*` dùng để kiểm tra nghiệm là cực đại.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch6_estimation/bai/mle_nhi_thuc_poisson_mu.py`:
```text
B(10, p):  p̂ = Σxᵢ/(k·m) = 0.2956 (thật 0,3)
Poisson:   λ̂ = X̄ = 3.9560 (thật 4)
Mũ:        λ̂ = 1/X̄ = 2.6762 (thật 2,5)
log L Poisson tại λ̂ ± 0,1 thấp hơn: True
```

**Diễn giải:** Ước lượng gần tham số thật (0,296; 3,96; 2,68) với 500 mẫu.

## 7. Test kết quả · GATE 4
- File: `chapters/ch6_estimation/tests/test_ch6_bai.py`
- `test_mle_nhi_thuc_poisson_mu` và `test_ch6.py::test_mle_discrete_families`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Nhầm λ của phân phối mũ với kỳ vọng (1/λ).
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
