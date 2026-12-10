# Bảng phân phối xác suất: mức lãi dự án A

**Chương:** 4 · **Loại:** đề mẫu · **Nguồn:** VD 5, slide tr. 28
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter3_4.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch4.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Mức lãi X (triệu đồng) khi đầu tư 300 triệu vào dự án A có bảng phân phối: X = −15, −10, 0, 10, 20, 30 với P = 0,05; 0,05; 0,1; 0,25; 0,45; 0,1. a) Tính lãi bình quân. b) Tính DX, ModX. c) Tính P(lãi ≥ 20 triệu). d) Dự án B có EY = EX nhưng DY < DX thì nên chọn dự án nào?

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: đặc trưng của biến ngẫu nhiên rời rạc
- Đại lượng, ký hiệu: EX = Σ xᵢpᵢ; DX = Σ pᵢ(xᵢ − EX)²; ModX là giá trị có xác suất lớn nhất
- Công thức: như trên
- Giả định, điểm đặc biệt: tính DX theo dạng tâm hoá để tránh trừ hai số gần nhau; mốt có thể không duy nhất

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| Kỳ vọng, phương sai, mốt | như trên | Đúng | các số đặc trưng, tr. 26–27 |

## 3. Hướng giải (template T0b) · GATE 2
1. Tạo DiscreteRV từ bảng.
2. Tính EX, DX, ModX.
3. Cộng xác suất các giá trị ≥ 20.
4. So sánh rủi ro qua phương sai.

**Hàm dùng:** `DiscreteRV.mean`, `.var`, `.mode`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Tính tay | bảng | EX = 13,25 | 1e-12 |
| 2 | Tính tay | bảng | EX² = 311,25 → DX = 311,25 − 13,25² = 135,6875 | 1e-9 |
| 3 | Tính tay | bảng | ModX = 20; P(X ≥ 20) = 0,55 | — |

## 4. Code (template T1)
- Hàm: `DiscreteRV.mean`, `.var`, `.mode`
- Script giải bài: `chapters/ch4_probability/bai/bang_phan_phoi_lai_du_an.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: `DiscreteRV` sắp giá trị tăng dần, kiểm tra xác suất không âm và tổng bằng 1; `var` tính Σ p(x − EX)² thay vì EX² − (EX)².

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch4_probability/bai/bang_phan_phoi_lai_du_an.py`:
```text
EX = 13.25
DX = 135.6875 | độ lệch chuẩn = 11.648498
ModX = [20.0]
P(X ≥ 20) = 0.55
d) cùng EX, DY < DX thì chọn dự án B vì rủi ro (phương sai) nhỏ hơn
```

**Diễn giải:** Lãi bình quân 13,25 triệu, độ lệch chuẩn 11,65 triệu; xác suất lãi ít nhất 20 triệu là 55%. Cùng lãi bình quân thì chọn dự án có phương sai nhỏ hơn (ít rủi ro hơn), tức dự án B.

## 7. Test kết quả · GATE 4
- File: `chapters/ch4_probability/tests/test_ch4_bai.py`
- `test_bang_phan_phoi_lai_du_an`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Câu d là câu hỏi diễn giải (rủi ro = phương sai), không phải tính toán.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
