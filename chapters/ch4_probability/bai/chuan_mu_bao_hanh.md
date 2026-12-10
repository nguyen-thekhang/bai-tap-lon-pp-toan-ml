# Phân phối chuẩn và phân phối mũ: thời gian thanh toán, thời gian bảo hành

**Chương:** 4 · **Loại:** đề mẫu · **Nguồn:** Vd 11, slide tr. 34; VD 12, slide tr. 35
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter3_4.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch4.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Vd 11: Thời gian thanh toán hoá đơn X ~ N(18, 16) (ngày). Tính tỷ lệ hoá đơn: a) từ 12 đến 18 ngày; b) trước 8 ngày; c) quá 30 ngày. VD 12: Tuổi thọ thiết bị có phân phối mũ, trung bình 4 năm. Bán 1 thiết bị lời 180 ngàn; hỏng trong thời gian bảo hành tốn bình quân 300 ngàn. (1) Bảo hành 1 năm thì lãi bình quân bao nhiêu? (2) Muốn lãi bình quân ≥ 120 ngàn thì bảo hành tối đa bao lâu?

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: phân phối chuẩn; phân phối mũ; kỳ vọng của lãi
- Đại lượng, ký hiệu: X ~ N(18, 4²); T ~ Exp(λ = 1/4); lãi = 180 − 300·1{T < t}
- Công thức: P(a ≤ X ≤ b) = Φ((b − μ)/σ) − Φ((a − μ)/σ); F(t) = 1 − e^(−λt); E(lãi) = 180 − 300(1 − e^(−t/4))
- Giả định, điểm đặc biệt: N(18, 16) là phương sai 16 nên σ = 4; EX = 1/λ = 4 ⇒ λ = 1/4

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Chuẩn hoá | (X − μ)/σ ~ N(0, 1) | Đúng | b2, tr. 32 |
| Phân phối mũ, EX = 1/λ | như trên | Đúng | 4.3.6, tr. 35 |

## 3. Hướng giải (template T0b) · GATE 2
1. Tính ba xác suất bằng normal_cdf.
2. E(lãi) khi t = 1 năm.
3. Giải 300(1 − e^(−t/4)) ≤ 60.

**Hàm dùng:** `normal_cdf`, `exponential_cdf`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Thư viện | N(18, 16) | scipy: 0,4332; 0,0062; 0,00135 | 1e-4 |
| 2 | Tính tay | t = 1 | 180 − 300(1 − e^(−0,25)) ≈ 113,64 | 0,01 |
| 3 | Tính tay | lãi ≥ 120 | t ≤ −4 ln 0,8 ≈ 0,8926 năm | 1e-4 |

## 4. Code (template T1)
- Hàm: `normal_cdf`, `exponential_cdf`
- Script giải bài: `chapters/ch4_probability/bai/chuan_mu_bao_hanh.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `normal_cdf` dùng Φ(z) = ½ erfc(−z/√2) để đuôi trái không mất chính xác (test so tại z = −10).

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi (Khang, PR #29, 11/12/2026): `normal_ppf` (hàm ngược của `normal_cdf` dùng ở bài này) chia đôi 100 lần trên [−40, 40]; vì sao chắc chắn hội tụ, sau 100 lần độ rộng khoảng còn bao nhiêu? → trả lời: (chờ Thái Tuấn trả lời trong PR #29)

## 6. Kết quả
Chạy `python chapters/ch4_probability/bai/chuan_mu_bao_hanh.py`:
```text
VD11a: P(12 ≤ X ≤ 18) = 0.4332
VD11b: P(X < 8)  = 0.0062
VD11c: P(X > 30) = 0.00135
VD12(1): bảo hành 1 năm, lãi bình quân = 180 − 300·(1 − e^(−1/4)) = 113.64 ngàn đồng
VD12(2): lãi ≥ 120 ⇔ 300·(1 − e^(−t/4)) ≤ 60 ⇔ t ≤ −4·ln 0,8 = 0.8926 năm ≈ 10.7 tháng
```

**Diễn giải:** 43,3% hoá đơn thanh toán trong 12–18 ngày, 0,62% trước 8 ngày, 0,13% quá 30 ngày. Bảo hành 1 năm cho lãi bình quân 113,6 ngàn; muốn lãi ≥ 120 ngàn thì bảo hành tối đa khoảng 0,89 năm (≈ 10,7 tháng).

## 7. Test kết quả · GATE 4
- File: `chapters/ch4_probability/tests/test_ch4_bai.py`
- `test_chuan_mu_bao_hanh`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay; điểm dễ nhầm là N(18, 16) cho phương sai chứ không phải độ lệch chuẩn.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Lấy σ = 16.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
