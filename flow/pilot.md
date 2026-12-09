# A7. Pilot – chạy thử flow trên `matmul`

**Bài:** nhân hai ma trận theo định nghĩa `c_ij = Σ_k a_ik · b_kj` (cũng là mục “Cài đặt bắt buộc” đầu tiên của Chương 1).
**Lý do chọn:** đủ nhỏ để đi trọn 9 bước trong một buổi, nhưng vẫn có đủ trường hợp biên (shape sai, `n = 0`,
số nguyên lớn, số phức) và một rủi ro đặc thù (lén dùng `@`).

> **Lần chạy 1** do Claude Code (Claude Opus 5.5) thực hiện khi dựng khung repo, theo **flow phiên bản đầu**
> (spec → test → code; đơn vị là hàm). Ghi đúng những gì đã xảy ra.
> **Lần chạy 2** chạy theo **flow đã sửa** (phân tích → hướng giải → code → kết quả → test; đơn vị là bài toán),
> do nhóm tự làm bằng công cụ AI của mình, điền vào mục 3. Giảng viên chấm pilot của **nhóm**, nên lần chạy 2 là
> bắt buộc. So sánh hai lần chạy là chất liệu tốt cho phần phản tư (vì sao nhóm đổi flow).

## 1. Lần chạy 1 – `matmul`

| Bước | Đã làm | Bằng chứng | Gate |
|---|---|---|---|
| 1. Đặc tả | Viết spec: công thức, input/shape, dtype `np.result_type`, 2 loại `ValueError`, 5 trường hợp biên, 4 loại oracle | [chapters/ch1_linear_algebra/spec.md](../chapters/ch1_linear_algebra/spec.md) | GATE 1 ✅ |
| 2. Oracle + test | Viết 19 test **trước** khi có hàm: tính tay (2), `np.matmul` thực/phức (6), tính chất (3), biên (7), tĩnh `ast` (1). Chạy `pytest`: lỗi `ImportError: cannot import name 'matmul'` | [test_matmul.py](../chapters/ch1_linear_algebra/tests/test_matmul.py) | GATE 2 ✅ đỏ đúng lý do |
| 3. Prompt | Prompt theo mẫu T1 (xem `PROMPT_LOG.md` mục Pilot-01) | [PROMPT_LOG.md](../PROMPT_LOG.md) | |
| 4. Sinh mã | Sinh `_as_matrix` (kiểm tra 2 chiều) + `matmul` (3 vòng lặp) | [mlmath/ch1.py](../mlmath/ch1.py) | |
| 5. Hiểu mã | Xem mục 2 bên dưới | | GATE 3 ⏳ nhóm tự làm |
| 6. Kiểm chứng | `pytest`: **19 passed**. Sau đó chạy kiểm tra bằng lỗi giả (mục 1.1) | output bên dưới | GATE 4 ✅ |
| 7. Gỡ lỗi | Mã `matmul` pass ngay lần đầu. Có **2 lỗi thật ở công cụ kiểm chứng** (mục 1.2) | | |
| 8. Tái cấu trúc | Tách `_as_matrix` dùng lại cho các hàm sau; docstring có công thức, Raises, độ phức tạp, ví dụ | | GATE 5 ⏳ còn GATE 3 |
| 9. Phản tư | Mục 1.3; bổ sung quy tắc vào `RULES.md` §7 | | |

```text
$ pytest            # trước khi cài matmul (GATE 2)
E   ImportError: cannot import name 'matmul' from 'mlmath.ch1'
1 error in 1.90s

$ pytest            # sau khi cài matmul (GATE 4)
19 passed in 0.60s
```

### 1.1. Bộ test có thật sự bắt được lỗi không? (phòng rủi ro R5)

Test xanh chưa chứng minh được gì nếu bộ test yếu. Vì vậy đã cố tình tạo 6 phiên bản **sai** của `matmul` và chạy
lại test ([pilot_mutation_check.py](pilot_mutation_check.py)):

```text
$ python flow/pilot_mutation_check.py
BẮT ĐƯỢC | M1 dùng a_ki thay a_ik (nhầm chỉ số) | 11 test fail
BẮT ĐƯỢC | M2 bỏ sót số hạng cuối (range(n-1)) | 10 test fail
BẮT ĐƯỢC | M3 ép kiểu float | 2 test fail
BẮT ĐƯỢC | M4 bỏ kiểm tra shape | 1 test fail
BẮT ĐƯỢC | M5 lén dùng toán tử @ | 1 test fail
BẮT ĐƯỢC | M6 sửa input tại chỗ | 4 test fail

Mutant sống sót: 0/6
```

**Nhận xét:**
- **M5** (`return A @ B`) cho kết quả số **hoàn toàn đúng**: mọi test so giá trị đều pass. Chỉ test tĩnh bằng `ast`
  bắt được. Nếu không có test này, việc AI lén dùng hàm bị cấm (rủi ro R8) sẽ lọt qua.
- **M3** (ép float) chỉ bị 2 test bắt: test số nguyên lớn và test số phức. Nếu thiếu 2 trường hợp biên này,
  lỗi ép kiểu sẽ lọt qua.
- **M4** chỉ bị 1 test bắt. Bỏ kiểm tra shape thì hàm vẫn ném lỗi, nhưng là `IndexError`, không phải `ValueError`
  như spec yêu cầu. Cần một test chỉ đúng vào hành vi này.
- Kiểm tra hàm bị cấm bằng `grep -nE "np\.(dot|matmul|einsum|linalg)|@" mlmath/ch1.py` cho **2 kết quả báo nhầm**,
  cả hai đều nằm trong docstring. Kiểm tra bằng `ast` chính xác hơn.

### 1.2. Nhật ký lỗi (bước 7)

| # | Lỗi | Nguyên nhân gốc | Sửa | Loại |
|---|---|---|---|---|
| E1 | Script kiểm tra mutant crash: `UnicodeEncodeError: 'charmap' codec can't encode character` | Console Windows dùng `cp1258`; `print` tiếng Việt có dấu bị lỗi | `sys.stdout.reconfigure(encoding="utf-8")` | Môi trường |
| E2 | Sau khi script khôi phục, `diff` báo `ch1.py` **khác** bản gốc | `Path.read_text` chuyển `\r\n` thành `\n`, `write_text` trên Windows ghi lại thành `\r\n`, nên file bị đổi kiểu xuống dòng | Khôi phục từ bản sao lưu; đổi sang `read_bytes`/`write_bytes`; sau mỗi lần chạy kiểm tra lại bằng `diff` | Công cụ |

Bài học từ E2: **công cụ kiểm chứng cũng phải được kiểm chứng**. Nếu không chạy `diff`, file nguồn đã bị sửa âm thầm.

### 1.3. Phản tư

- Viết test trước (GATE 2) buộc phải quyết định sớm những câu hỏi mà AI hay tự đoán: `int × int` trả về kiểu gì?
  Vector 1 chiều xử lý ra sao? `n = 0` thì sao? Mỗi quyết định trở thành một dòng spec và một test.
- Loại test hiệu quả nhất trong pilot: **tính chất + trường hợp biên + kiểm tra tĩnh**. Test so với `np.matmul` trên
  ma trận ngẫu nhiên bắt được lỗi công thức (M1, M2) nhưng **không** bắt được M3, M4, M5, M6.
- Thay đổi flow sau pilot: thêm bước “kiểm tra bằng lỗi giả” vào bước 6 cho các hàm nền tảng (dùng lại nhiều ở
  chương sau), và thêm quy tắc [Pilot-01] vào `RULES.md`.

## 2. Hiểu mã – phần nhóm phải tự viết (GATE 3)

Người giải thích: ______ · Người nghe/hỏi: ______

1. Vì sao vòng `k` nằm trong cùng? Nếu đổi thứ tự vòng `i, k, j` thì kết quả có đổi không, và lúc đó cần sửa gì?
   > _tự trả lời_
2. Vì sao `n = 0` cho ra ma trận 0 shape `(m, p)` mà không phải lỗi?
   > _tự trả lời_
3. Vì sao khởi tạo `s = C.dtype.type(0)` mà không phải `s = 0.0`? (gợi ý: mutant M3)
   > _tự trả lời_
4. Tại sao dùng `np.asarray` trong `_as_matrix` mà vẫn không vi phạm quy tắc “không sửa input”?
   > _tự trả lời_
5. Độ phức tạp là bao nhiêu? Ước lượng thời gian khi m = n = p = 200 so với `np.matmul`.
   > _tự trả lời và đo thử_

## 3. Lần chạy 2 – nhóm tự chạy theo flow đã sửa (bắt buộc)

**Bài gợi ý:** VD1 – Nhà xuất bản (bài toán vận tải, [chapters/ch5_optimization/spec.md](../chapters/ch5_optimization/spec.md)),
hoặc một bài Chương 1 · **Công cụ AI:** Muse · **Ngày:** 02/12/2026 · **Người chạy:** Hồ Bảo · **Người phản biện:** Khang

Hồ sơ bài: `chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.md` theo [bai_toan_template.md](bai_toan_template.md).

| Bước | Đã làm | Bằng chứng (file / commit / mã prompt) | Gate |
|---|---|---|---|
| 1. Đề bài | VD1 từ spec | chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.md mục 1 | |
| 2. AI phân tích bài toán (T0) | Nhận ra bài vận tải mở S > R và cần điểm thu giả 400 | chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.md mục 2; [Pilot-02] | GATE 1: người làm xác nhận |
| 3. AI hướng giải (T0b) + chốt đáp án đối chiếu | Chốt f* = 64 000 trước khi có code | chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.md mục 3 | GATE 2 |
| 4. AI viết code (T1) | Cài solve_transportation và script VD1 | mlmath/ch5.py; chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.py | |
| 5. Hiểu code | Chờ Khang hỏi trong PR | chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.md mục 5 | GATE 3 |
| 6. Chạy ra kết quả + diễn giải | f* = 64 000 ở cả mô hình 4 biến và 6 biến | chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.md mục 6 | |
| 7. Test kết quả | pytest pass | chapters/ch5_optimization/tests/test_van_tai_nha_xuat_ban.py | GATE 4 |
| 8. Gỡ lỗi | Sửa test biên nghiệm không duy nhất | chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.md mục 8; [Pilot-02] | |
| 9. Phản tư | Chờ đối chiếu checklist | chapters/ch5_optimization/bai/van_tai_nha_xuat_ban.md mục 9; [Pilot-02] | GATE 5 |

**So sánh với lần chạy 1:**
- Bước phân tích (T0) phát hiện tính mở S > R và nhu cầu điểm thu giả 400 trước khi có code, điều lần chạy 1 không có vì lần chạy 1 bắt đầu từ spec hàm.
- Nếu bảo AI giải ngay từ đầu, lỗi giả định nghiệm LP duy nhất ở test biên khó bị phát hiện vì không có đáp án đối chiếu chốt trước và không có GATE 1/GATE 2 để kiểm tra.

**Bảng so sánh (Khang, người phản biện):**

| Tiêu chí | Lần 1 – `matmul` (flow ban đầu) | Lần 2 – VD1 vận tải (flow đã sửa) |
|---|---|---|
| Điểm bắt đầu | Spec của hàm do người viết | Đề bài; AI phân tích trước (T0), chưa viết code |
| Đáp án đối chiếu | Viết cùng lúc với test, trước code | Chốt ở bước hướng giải (T0b), trước code |
| Phát hiện quan trọng nhất | Lén dùng `@` cho kết quả đúng, chỉ test tĩnh bắt được ⇒ thêm quy tắc [Pilot-01] | Bài vận tải mở (S > R), cần điểm thu giả 400, phát hiện ở bước phân tích |
| Lỗi tìm thấy ở bước nào | Bước 7 (thử phá code) | Bước 2 (phân tích) và bước 8 (test biên giả định nghiệm LP duy nhất) |
| Cổng chưa đóng | GATE 3 (Anh Hoàng) | GATE 3 (Khang hỏi trong PR), GATE 5 |
| Kết luận | Flow chạy được nhưng nghiêng về kiểm thử, thiếu bước hiểu bài toán | Lỗi hiểu đề lộ ra trước khi có code, đúng mục đích của 2 bước mới |

Từ lần 2, mọi bài Chương 1 và Phần C1 đều đi theo flow đã sửa. Hai lỗi AI ở bước phân tích ([Ch1-07]: sai shape;
[C1-02]: ngưỡng thống kê không tính) bị phát hiện ở bước 4 và bước 6 nhờ có đáp án đối chiếu chốt sẵn.
