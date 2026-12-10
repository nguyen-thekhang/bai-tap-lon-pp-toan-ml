# Tự đặt (ứng dụng ML): sinh mẫu chuẩn nhiều chiều bằng Cholesky

**Chương:** 4 · **Loại:** tự đặt (ứng dụng ML) · **Nguồn:** phân phối chuẩn n chiều, slide tr. 43–44; Cholesky Ch2
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter3_4.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch4.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Sinh n mẫu từ N(μ, Σ) với μ = (1, −2; 0,5), Σ = [[2; 0,6; 0,3], [0,6; 1; −0,2], [0,3; −0,2; 0,5]] bằng x = μ + Lz (Σ = LLᵀ, z ~ N(0, I)), rồi ước lượng lại μ, Σ khi n tăng.

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: phân phối chuẩn nhiều chiều, phân tích Cholesky, ước lượng
- Đại lượng, ký hiệu: L tam giác dưới; z có các thành phần độc lập N(0, 1)
- Công thức: Cov(μ + Lz) = L·I·Lᵀ = Σ
- Giả định, điểm đặc biệt: Σ phải xác định dương (Sylvester: 2 > 0; 1,64 > 0; det > 0)

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Mật độ chuẩn n chiều, μ = EX, Λ = ma trận hiệp phương sai | như trên | Đúng | tr. 43 |

## 3. Hướng giải (template T0b) · GATE 2
1. Phân tích Σ = LLᵀ bằng `cholesky` (Ch2).
2. Sinh z bằng Box–Muller, tính x = μ + Lz.
3. Ước lượng μ̂, Σ̂ với n = 10², 10³, 10⁴, 10⁵.

**Hàm dùng:** `sample_mvn`, `estimate_mvn`, `cholesky` (Ch2)
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính chất | n tăng | sai số giảm cỡ 1/√n | — |
| 2 | Thư viện | np.cov | Σ̂ trùng np.cov (chia n − 1) | 1e-10 |

## 4. Code (template T1)
- Hàm: `sample_mvn`, `estimate_mvn`, `cholesky` (Ch2)
- Script giải bài: `chapters/ch4_probability/bai/tu_dat_sinh_mau_chuan_nhieu_chieu.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `sample_mvn` gọi `cholesky` của Ch2, sinh ma trận z (n, d) chuẩn tắc rồi nhân với Lᵀ và cộng μ; mỗi hàng là một mẫu.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi (Khang, PR #29, 11/12/2026): `sample_mvn` trả về `mu + z @ L.T`; vì sao nhân Lᵀ ở bên phải mà không phải L, và nếu viết `z @ L` thì hiệp phương sai của mẫu là gì? → trả lời: (chờ Thái Tuấn trả lời trong PR #29)

## 6. Kết quả
Chạy `python chapters/ch4_probability/bai/tu_dat_sinh_mau_chuan_nhieu_chieu.py`:
```text
n =    100: max|μ̂ − μ| = 0.0497, max|Σ̂ − Σ| = 0.3734
n =   1000: max|μ̂ − μ| = 0.0280, max|Σ̂ − Σ| = 0.0635
n =  10000: max|μ̂ − μ| = 0.0278, max|Σ̂ − Σ| = 0.0290
n = 100000: max|μ̂ − μ| = 0.0067, max|Σ̂ − Σ| = 0.0129
```

**Diễn giải:** Sai số ước lượng Σ giảm từ 0,37 (n = 100) xuống 0,013 (n = 100 000), đúng xu hướng 1/√n. Đây là cách sinh dữ liệu tổng hợp cho các bài phân loại Gauss ở Chương 6.

## 7. Test kết quả · GATE 4
- File: `chapters/ch4_probability/tests/test_ch4_bai.py`
- `test_tu_dat_sinh_mau` và `test_ch4.py::test_sample_mvn_uses_cholesky_and_matches_cov`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Dùng Σ thay cho L, sinh ra dữ liệu có hiệp phương sai Σ² thay vì Σ.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
