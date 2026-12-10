# Tự đặt (cơ bản): khoảng tin cậy và kiểm tra độ phủ bằng mô phỏng

**Chương:** 6 · **Loại:** tự đặt (cơ bản) · **Nguồn:** công thức KTC, slide tr. 20–21
**Người làm:** Anh Hoàng (làm thay, phân công gốc: Thái Tuấn) · **Người phản biện:** (điền) · **Công cụ AI:** Claude (claude.ai), Claude Opus 5.5 · **Mã prompt:** [C2-03]

> **Lưu ý hồ sơ (10/12/2026):** hồ sơ do Anh Hoàng làm thay (phân công gốc: Thái Tuấn), soạn cùng Claude (claude.ai, Claude Opus 5.5), mục [C2-03] trong `PROMPT_LOG.md`. Đề và lời giải đối chiếu lấy từ slide bài giảng `Math_for_ML_chapter5_6.pdf`; số trang là số trang của file PDF. Hàm trong `mlmath/ch6.py` có từ trước hồ sơ nên GATE 2 (chốt đáp án trước code) không theo đúng thứ tự; đáp án đối chiếu lấy từ slide hoặc tính tay, không lấy từ output của code. Mục 5 và câu hỏi phản biện để trống cho người làm và người phản biện tự viết.

## 1. Đề bài
Với mẫu 10 giá trị 4,2; 5,1; 3,9; 6,0; 5,5; 4,8; 5,2; 4,4; 5,9; 5,0 tính KTC 95% cho μ (biết σ = 0,6 và chưa biết σ), cho σ² và KTC cho tỷ lệ với 40/100. Mô phỏng 10 000 lần (n = 20) để đo độ phủ thực tế.

## 2. AI phân tích bài toán (template T0) · GATE 1
- Dạng toán / kiến thức: khoảng tin cậy đối xứng; phân phối chuẩn, Student, χ²
- Đại lượng, ký hiệu: u_α, t_{n−1}(α), χ²_{n−1}(α) theo ký hiệu slide
- Công thức: X̄ ± u·σ/√n; X̄ ± t_{n−1}·S′/√n; ((n−1)S′²/χ²_{1−α/2}, (n−1)S′²/χ²_{α/2}); f ± u√(f(1−f)/n)
- Giả định, điểm đặc biệt: KTC tỷ lệ dạng Wald chỉ dùng khi n lớn và f không quá gần 0 hoặc 1 (slide tr. 21)

**Nhóm đối chiếu với bài giảng:**
| Ý | AI nói | Đúng / Sai / Thiếu | Ghi chú (nguồn: slide) |
|---|---|---|---|
| KTC trung bình | như trên | Đúng | a1–a2, tr. 20 |
| KTC tỷ lệ, phương sai | như trên | Đúng | b, c, tr. 21 |

## 3. Hướng giải (template T0b) · GATE 2
1. Tính 4 khoảng.
2. Đối chiếu phân vị với bảng t₀,₉₇₅(9) = 2,262; χ²₀,₉₅(10) = 18,307.
3. Mô phỏng độ phủ.

**Hàm dùng:** `ci_mean_known_sigma`, `ci_mean_unknown_sigma`, `ci_variance`, `ci_proportion`, `coverage_simulation`
**Thư viện:** chỉ `numpy`, `math` trong phần cài đặt; `scipy`, `math.comb` chỉ làm oracle trong test (RULES §4).

**Đáp án đối chiếu:**
| # | Nguồn | Input | Kết quả kỳ vọng | Sai số cho phép |
|---|---|---|---|---|
| 1 | Bảng tra | t₀,₉₇₅(9) | 2,262 | 5e-4 |
| 2 | Thư viện | mẫu 10 giá trị | scipy.stats.t.interval, norm.interval | 1e-8 |
| 3 | Tính chất | 10 000 lần | độ phủ ≈ 0,95 với KTC μ, σ² | 3 sai số chuẩn + 0,005 |

## 4. Code (template T1)
- Hàm: `ci_mean_known_sigma`, `ci_mean_unknown_sigma`, `ci_variance`, `ci_proportion`, `coverage_simulation`
- Script giải bài: `chapters/ch6_estimation/bai/tu_dat_khoang_tin_cay_do_phu.py`
- AI có sai lệch so với hướng giải không? Không phát hiện sai lệch: kết quả khớp đáp án đối chiếu ở mục 3.

## 5. Hiểu code · GATE 3
Bản nháp: Phân vị t, χ² lấy từ `scipy.special` theo spec ("như tra bảng"); phân vị chuẩn tự cài ở Ch4. `coverage_simulation` đếm tỷ lệ khoảng chứa tham số thật.

(Người làm viết lại bằng lời của mình: khối nào ứng với bước nào, chạy tay một ví dụ nhỏ.)
- Người phản biện đã hỏi: (điền) → trả lời: (điền)

## 6. Kết quả
Chạy `python chapters/ch6_estimation/bai/tu_dat_khoang_tin_cay_do_phu.py`:
```text
X̄ = 5.0  S′ = 0.696
KTC μ (biết σ = 0,6): [4.6281 5.3719]
KTC μ (chưa biết σ, t₉): [4.5021 5.4979]  t₀,₉₇₅(9) = 2.2622
KTC σ²: [0.2292 1.6146]  χ²₀,₉₇₅(9) = 19.0228
KTC tỷ lệ (40/100): [0.304 0.496]
độ phủ   mean_known (n = 20, 10 000 lần): 0.9508
độ phủ mean_unknown (n = 20, 10 000 lần): 0.9521
độ phủ     variance (n = 20, 10 000 lần): 0.9495
độ phủ   proportion (n = 20, 10 000 lần): 0.8744
```

**Diễn giải:** Ba loại KTC cho μ và σ² phủ đúng khoảng 95% (0,951; 0,952; 0,950). KTC Wald cho tỷ lệ với n = 20, p = 0,1 chỉ phủ 87,4%, đúng lưu ý trên slide rằng công thức này cần n lớn và f không gần 0.

## 7. Test kết quả · GATE 4
- File: `chapters/ch6_estimation/tests/test_ch6_bai.py`
- `test_tu_dat_khoang_tin_cay` và `test_ch6.py::test_coverage_close_to_nominal`
- Mỗi đáp án đối chiếu ở mục 3 ứng với một kiểm tra trong các test trên.

## 8. Gỡ lỗi (nếu có)
| Lỗi | Phát hiện ở bước | Nguyên nhân gốc | Quay về bước | Sửa |
|---|---|---|---|---|
| (chưa ghi nhận) | | | | |

## 9. Phản tư · GATE 5
- AI đúng/sai ở **bước nào**? Đúng ngay; mô phỏng cho thấy điều kiện áp dụng của KTC tỷ lệ là quan trọng.
- Nếu bảo AI "giải bài này" ngay từ đầu thì dễ bỏ sót gì? Dùng KTC Wald cho mẫu nhỏ, f gần 0, rồi tin độ tin cậy 95%.
- (Người làm bổ sung phản tư bằng trải nghiệm của mình.)
