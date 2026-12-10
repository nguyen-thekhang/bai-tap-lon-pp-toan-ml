# Vector ngẫu nhiên rời rạc: chọn tỷ lệ đầu tư cổ phiếu và trái phiếu

**Chương:** 4 · **Loại:** đề mẫu · **Nguồn:** Vd 16, slide tr. 46–47
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter3_4.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch4.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Lãi suất X (%) của cổ phiếu và Y (%) của trái phiếu có bảng phân phối đồng thời (X = −10, 0, 10, 20; Y = 6, 8, 10) như trên slide. a) Lãi suất kỳ vọng và độ lệch chuẩn nếu đầu tư toàn bộ vào cổ phiếu. b) Như trên với trái phiếu. c) Tỷ lệ đầu tư để lãi suất kỳ vọng lớn nhất. d) Tỷ lệ đầu tư để rủi ro nhỏ nhất.

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: phân phối biên, kỳ vọng, phương sai, hiệp phương sai của vector ngẫu nhiên
- Đại lượng, ký hiệu: s là tỷ lệ vốn vào cổ phiếu; lãi suất sX + (1 − s)Y
- Công thức: E[sX + (1 − s)Y] = sEX + (1 − s)EY; Var = s²DX + (1 − s)²DY + 2s(1 − s)cov(X, Y)
- Giả định, điểm đặc biệt: 0 ≤ s ≤ 1; cov(X, Y) = E(XY) − EX·EY = 64 − 72 = −8

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Lời giải câu a, c, d | như trên | Đúng | tr. 46–47 |
| Câu b: se(Y) | slide ghi se(Y) = 24,3311 | Sai | tr. 47: slide tính đúng EY² = 65,6 nên DY = 65,6 − 64 = 1,6, se(Y) = √1,6 ≈ 1,2649; con số 24,3311 không khớp với chính các bước trên slide |

## 3. Hướng giải (template T0b) · GATE 2
1. Lấy phân phối biên của X, Y.
2. Tính EX, DX, EY, DY, E(XY).
3. Kỳ vọng tuyến tính theo s → s = 1.
4. Phương sai bậc 2 theo s → đỉnh parabol.

**Hàm dùng:** `JointDiscrete.marginal_x`, `.marginal_y`, `.EX`, `.EY`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Lời giải slide | bảng | EX = 9, se(X) = 9,434 | 1e-3 |
| 2 | Lời giải slide | bảng | EY = 8; E(XY) = 64 | 1e-12 |
| 2b | Tính tay | EY² = 65,6 | DY = 65,6 − 8² = 1,6 → se(Y) ≈ 1,2649 (slide ghi 24,3311) | 1e-4 |
| 3 | Lời giải slide | Var = 106,6s² − 19,2s + 1,6 | s* = 48/533 | 1e-9 |

## 4. Code (template T1)
- Hàm: `JointDiscrete.marginal_x`, `.marginal_y`, `.EX`, `.EY`
- Script giải bài: `chapters/ch4_probability/bai/vector_ngau_nhien_dau_tu.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `JointDiscrete` lưu bảng P(xᵢ, yⱼ) theo hàng x, cột y; phân phối biên là tổng theo hàng hoặc cột.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch4_probability/bai/vector_ngau_nhien_dau_tu.py`:
```text
a) EX = 9.0000%, se(X) = 9.4340%
b) EY = 8.0000%, se(Y) = 1.2649%
c) E[sX + (1−s)Y] = 1·s + 8 lớn nhất khi s = 1
d) Var = 106.6s² + (-19.2)s + 1.6; E(XY) = 64.0; nhỏ nhất tại s = 0.090056 (48/533 = 0.090056)
```

**Diễn giải:** Cổ phiếu lãi kỳ vọng cao hơn (9% so với 8%) nhưng rủi ro lớn hơn nhiều (9,43% so với 1,26%). Muốn lãi kỳ vọng lớn nhất thì dồn hết vào cổ phiếu; muốn rủi ro nhỏ nhất thì đầu tư khoảng 9% vốn (s = 48/533) vào cổ phiếu, phần còn lại vào trái phiếu.

## 7. Test kết quả · GATE 4
- File: `chapters/ch4_probability/tests/test_ch4_bai.py`
- `test_vector_ngau_nhien_dau_tu`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| Lời giải slide câu b ghi se(Y) = 24,3311 | GATE 2 (lập đáp án đối chiếu) | Lỗi tính trên slide, không phải lỗi code | — | Dùng đáp án tính tay √1,6 ≈ 1,2649, ghi lại ở bảng đối chiếu |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Bỏ qua hiệp phương sai âm, dẫn tới tỷ lệ rủi ro nhỏ nhất sai.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
