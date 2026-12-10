# Phân phối Poisson và phân phối đa thức: khách chọn mức phí

**Chương:** 4 · **Loại:** đề mẫu · **Nguồn:** VD 9, slide tr. 32; VD 15, slide tr. 43
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter3_4.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch4.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
VD 9: Khách chọn 3 mức phí 100, 150, 200 ngàn theo tỷ lệ 3 : 5 : 2; bình quân 30 khách/giờ. a) P(28 đến 32 khách trong 1 giờ). b) Trong 25 khách, số khách chọn mức 200 ngàn có nhiều khả năng nhất. c) Trong 30 khách, P(số khách chọn 200 ngàn gấp 5 lần số khách chọn hai mức còn lại). VD 15: tỷ lệ 5 : 3 : 2, 3 khách độc lập; P(ít nhất 2 khách chọn 200 ngàn).

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: Poisson (số khách trong khoảng thời gian), nhị thức, đa thức
- Đại lượng, ký hiệu: X ~ P(30); số khách chọn 200 ngàn trong n khách ~ B(n; 0,2)
- Công thức: P(X = k) = e^(−λ)λᵏ/k!; đa thức P = n!/(k₁!k₂!k₃!)·p₁^k₁p₂^k₂p₃^k₃
- Giả định, điểm đặc biệt: VD 9c: X₃ = 5(X₁ + X₂) và X₁ + X₂ + X₃ = 30 ⇒ X₃ = 25; gộp hai mức còn lại nên đa thức quy về nhị thức

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Poisson | như trên | Đúng | 4.3.3, tr. 31 |
| Đa thức | như trên | Đúng | VD 15, tr. 43 (lời giải trên slide: 0,104) |

## 3. Hướng giải (template T0b) · GATE 2
1. Cộng P(X = 28..32).
2. Mốt của B(25; 0,2).
3. VD 9c: P(X₃ = 25) với X₃ ~ B(30; 0,2).
4. VD 15: cộng 3 trường hợp của đa thức, đối chiếu B(3; 0,2).

**Hàm dùng:** `poisson_pmf`, `most_likely_successes`, `binomial_pmf`, `permutations`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Thư viện | λ = 30 | scipy.stats.poisson: 0,351672 | 1e-6 |
| 2 | Tính tay | (25 + 1)·0,2 = 5,2 | k* = 5 | — |
| 3 | Lời giải slide | VD 15 | 0,104 | 1e-9 |

## 4. Code (template T1)
- Hàm: `poisson_pmf`, `most_likely_successes`, `binomial_pmf`, `permutations`
- Script giải bài: `chapters/ch4_probability/bai/poisson_khach_hang.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `poisson_pmf` tính log P = −λ + k log λ − log k! rồi lấy mũ, nên không tràn khi k, λ lớn.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch4_probability/bai/poisson_khach_hang.py`:
```text
VD9a: P(28 ≤ X ≤ 32), X ~ P(30) = 0.351672
VD9b: 25 khách, p = 0,2 chọn 200 ngàn → số có khả năng nhất [5]
VD9c: P(X3 = 25, X1 + X2 = 5) = C(30,25)·0,2^25·0,8^5 = 1.5669e-13
VD15 (tỷ lệ 5:3:2): P(ít nhất 2 khách chọn 200 ngàn) = 0.1040
   đối chiếu nhị thức B(3; 0,2): 0.1040
```

**Diễn giải:** Xác suất có 28–32 khách trong một giờ là 35,2%; trong 25 khách, nhiều khả năng nhất có 5 khách chọn mức 200 ngàn. Biến cố ở VD 9c gần như không xảy ra (≈ 1,6·10⁻¹³). Ở VD 15, đếm theo đa thức cho cùng kết quả với nhị thức 0,104 vì chỉ quan tâm một mức phí.

## 7. Test kết quả · GATE 4
- File: `chapters/ch4_probability/tests/test_ch4_bai.py`
- `test_poisson_khach_hang`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Không nhận ra VD 15 chỉ cần nhị thức B(3; 0,2), tính đa thức dài hơn mà cùng kết quả.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
