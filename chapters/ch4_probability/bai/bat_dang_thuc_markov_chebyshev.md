# Bất đẳng thức Markov và Chebyshev

**Chương:** 4 · **Loại:** đề mẫu · **Nguồn:** VD 13, VD 14, slide tr. 37
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter3_4.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch4.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
VD 13: Một trang PowerPoint bình quân 400 từ; chứng tỏ số trang có từ 600 từ trở lên chiếm không quá 2/3. VD 14: Lượng khách mỗi ngày có độ lệch chuẩn 8, bình quân 100; chứng tỏ số ngày có từ 80 đến 120 khách chiếm không dưới 84%.

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: bất đẳng thức Markov, Chebyshev
- Đại lượng, ký hiệu: X ≥ 0 với EX = 400; Y có EY = 100, DY = 64
- Công thức: P(X ≥ u) ≤ EX/u; P(|Y − EY| ≥ u) ≤ DY/u²
- Giả định, điểm đặc biệt: Markov cần X ≥ 0; cận không phụ thuộc phân phối nên thường khá lỏng

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Markov | như trên | Đúng | 4.4.1, tr. 37 |
| Chebyshev | như trên | Đúng | 4.4.2, tr. 37 |

## 3. Hướng giải (template T0b) · GATE 2
1. Tính hai cận.
2. Kiểm tra trên mẫu phân phối cụ thể (Poisson(400), N(100, 8²)) để thấy cận đúng và lỏng.

**Hàm dùng:** `markov_bound`, `chebyshev_bound`, `empirical_tail`, `empirical_deviation`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Lời giải slide | EX = 400, u = 600 | ≤ 2/3 | 1e-12 |
| 2 | Lời giải slide | DY = 64, u = 20 | P(80 < Y < 120) ≥ 0,84 | 1e-12 |
| 3 | Tính chất | mẫu mô phỏng | tỷ lệ thực ≤ cận | — |

## 4. Code (template T1)
- Hàm: `markov_bound`, `chebyshev_bound`, `empirical_tail`, `empirical_deviation`
- Script giải bài: `chapters/ch4_probability/bai/bat_dang_thuc_markov_chebyshev.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: Hai hàm cận chỉ là công thức và cắt về 1; hai hàm `empirical_*` đếm tỷ lệ trên mẫu để kiểm tra.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch4_probability/bai/bat_dang_thuc_markov_chebyshev.py`:
```text
VD13: P(X ≥ 600) ≤ 400/600 = 0.666667
VD14: P(|X − 100| ≥ 20) ≤ 64/400 = 0.16 → P(80 < X < 120) ≥ 0.84
kiểm tra trên mẫu Poisson(400): tỷ lệ X ≥ 600 = 0.0 (≤ 2/3)
kiểm tra trên mẫu N(100, 8²): tỷ lệ |X − 100| ≥ 20 = 0.01261 (≤ 0,16)
```

**Diễn giải:** Hai cận đúng với mọi phân phối nhưng lỏng: với Poisson(400) không có giá trị nào ≥ 600, với N(100, 8²) chỉ 1,3% lệch quá 20.

## 7. Test kết quả · GATE 4
- File: `chapters/ch4_probability/tests/test_ch4_bai.py`
- `test_bat_dang_thuc`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Coi cận là xác suất thật.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
