# PROMPT_LOG – Nhật ký prompt đầy đủ

> Bắt buộc. Thiếu thì bị trừ 30% điểm chương. Mỗi lần dùng AI thì thêm một mục, **kể cả khi AI trả lời sai**
> (những mục này có giá trị nhất cho báo cáo phản tư).
> Mã mục: `[ChN-xx]` hoặc `[Pilot-xx]`. Template prompt: xem `flow/prompt_templates.md`.

## Thống kê (cập nhật dần, dùng cho Phần C2)

| Chương | Số prompt | Đúng ngay lần đầu | Lỗi toán | Lỗi số học | Lỗi API | Lỗi khác |
|---|---|---|---|---|---|---|
| Pilot | 2 | 1 | 0 | 0 | 0 | 2 (công cụ, xem flow/pilot.md) |
| Ch1 | 11 | 7 | 2 (shape B trong [Ch1-05]; gọi định lý là định nghĩa hạng, phát hiện ở [Ch1-09]) | 0 | 1 (so sánh cấu trúc biểu thức SymPy, [Ch1-09]) | 2 (bảng đáp án thiếu 1 trường hợp; bộ kiểm tra tĩnh báo nhầm) |
| Ch2 | 6 | 1 | 1 | 1 | 0 | 4 (spec–mã lệch; môi trường kiểm thử; demo nhập cơ sở theo hàng, [Ch2-05]; lỗi giả tương đương khi thử phá code Ch3, [Ch2-06]) |
| Ch3 | | | | | | |
| Ch4 | | | | | | |
| Ch5 | 4 | 2 | 1 | 0 | 0 | 1 (cấu hình test decay 0.99 ở [Ch5-03]) |
| Ch6 | | | | | | |

---

## Mẫu một mục (copy khi thêm mới)

```markdown
### [ChN-xx] <tiêu đề ngắn>
- Người thực hiện / công cụ: <tên> / <công cụ + phiên bản>
- Template: T0 | T0b | T1 | T2 | T3 | T4 | T5 | T6 | T7
- Mục tiêu: <...>
- Prompt: "<dán nguyên văn>"
- Kết quả AI: <tóm tắt / đoạn mã / link commit>
- Kiểm chứng: <test nào, sai số bao nhiêu> → ĐÚNG | SAI
- Nguyên nhân (nếu sai): <...>
- Prompt sửa lỗi: "<...>"
- Kết quả cuối: <...>
- Bài học: <...>
```

---

> Mỗi người thêm mục **ở cuối phần chương của mình** để tránh conflict khi merge.

## Phần A – Pilot

### [Pilot-01] Sinh hàm `matmul` theo định nghĩa
- Người thực hiện / công cụ: (dựng khung) / Claude Code – Claude Opus 5.5
- Template: T1
- Mục tiêu: sinh `mlmath.ch1.matmul` pass 19 test đã viết trước trong `chapters/ch1_linear_algebra/tests/test_matmul.py`
- Prompt:
  ```text
  Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ RULES.md.
  Bối cảnh: tôi đang cài đặt phép nhân ma trận từ đầu trong mlmath/ch1.py, chỉ dùng NumPy cơ bản.
  KHÔNG dùng: @, np.dot, np.matmul, np.einsum, np.tensordot, np.inner, np.vdot.
  Spec (đã chốt): [nội dung "Spec: matmul" trong chapters/ch1_linear_algebra/spec.md]
  Test đã có: [chapters/ch1_linear_algebra/tests/test_matmul.py – hiện đang FAIL vì chưa có hàm]
  Yêu cầu:
  1. Trước khi viết mã: nhắc lại công thức + shape, giả định, các bước.
  2. Viết duy nhất hàm matmul (và hàm phụ private nếu cần).
  3. Type hint, docstring nêu công thức, xử lý shape sai / không 2 chiều / n = 0, độ phức tạp.
  4. Sau khi viết mã: chỉ ra dòng nào ứng với bước nào.
  ```
- Kết quả AI: `_as_matrix` (ép về ndarray 2 chiều, raise nếu ndim ≠ 2) + `matmul` 3 vòng lặp `i, j, k`,
  bộ cộng dồn khởi tạo bằng `C.dtype.type(0)`, `C` có dtype `np.result_type(A, B)`.
- Kiểm chứng: `pytest` → 19 passed. Kiểm tra bằng lỗi giả → 0/6 mutant sống sót → ĐÚNG
- Nguyên nhân (nếu sai): —
- Kết quả cuối: đúng ngay lần đầu
- Bài học: test so với `np.matmul` không bắt được việc lén dùng `@`; cần test tĩnh bằng `ast`. Xem `flow/pilot.md` §1.1.

## [Pilot-02] Pilot lần 2 — VD1 vận tải nhà xuất bản
- Người thực hiện / công cụ: Hồ Bảo / Muse
- Template: T0 (phân tích) → T0b (hướng giải) → T1 (code)
- Mục tiêu: kiểm chứng flow mới trên VD1, ghi lại chỗ AI sai/thiếu.
- Prompt: "Làm pilot VD1 theo flow: phân tích trước chưa code, chốt đáp án đối chiếu, rồi mới code và test."
- Kết quả AI: phân tích đúng bài mở S > R, điểm thu giả 400; đáp án chốt f* = 64 000; code và 6 test hoàn thành.
- Kiểm chứng: SAI ở test biên S = R — test chốt một nghiệm duy nhất nhưng bài có hai nghiệm tối ưu cùng giá trị 50.
- Nguyên nhân: AI giả định nghiệm LP duy nhất.
- Prompt sửa lỗi: "Test biên chỉ kiểm giá trị tối ưu và ràng buộc."
- Kết quả cuối: toàn bộ test pass; lỗi và cách sửa ghi ở hồ sơ VD1 mục 8.
- Bài học: phân biệt giá trị tối ưu duy nhất với nghiệm tối ưu duy nhất khi viết test.

## Chương 1

### [Ch1-01] T0 – Phân tích 3 bài: inverse_gj, det_triangular, rank
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T0
- Mục tiêu: AI phân tích 3 bài “Cài đặt bắt buộc” của Chương 1 (nghịch đảo Gauss–Jordan, định thức về dạng tam giác,
  hạng bằng dạng bậc thang) **trước khi viết code**: dạng toán, định nghĩa, công thức, shape, giả định
- Prompt: sau khi AI đề xuất làm theo thứ tự `inverse_gj` → `det_triangular` → `rank` (vì 3 hàm này đang trễ hạn bàn
  giao cho Anh Hoàng và Thái Tuấn), Khang trả lời: “làm giúp tôi đi”, rồi “làm giúp tôi xong, giải thích lại cho tôi
  từng phần như giảng bài”. AI tự chạy bước T0 cho từng bài theo `flow/prompt_templates.md`.
- Kết quả AI: mục 2 của 3 hồ sơ trong `chapters/ch1_linear_algebra/bai/`. Đã tách phần đọc được từ đề với phần suy
  đoán (ngưỡng “bằng 0” cho cả 3 bài; số liệu đề mẫu hạng 3×5 không có trong file phân công nên AI tự chọn ma trận ví dụ)
- Kiểm chứng: det đề mẫu = 2 bằng khai triển theo hàng 1; pivot cột 2 của đề mẫu bằng 0 sau khi khử (tính tay);
  hạng ma trận ví dụ = 2 (tính tay). Đối chiếu với slide: ⏳ Khang
- Nguyên nhân (nếu sai): —
- Kết quả cuối: phân tích dùng cho bước 3 (hướng giải)
- Bài học: T0 làm lộ ngay hai điểm mà nếu bảo AI “viết hàm nghịch đảo” sẽ bị bỏ qua: (1) đề mẫu **bắt buộc** đổi hàng
  ở cột 2; (2) với `det` thì suy biến là kết quả hợp lệ (trả 0), còn với `inverse` là lỗi (`ValueError`)
- ⚠ Lưu ý quy trình: T0, T0b, T1 do **cùng một phiên** Claude Code chạy liên tiếp. GATE 1 (đối chiếu slide) và
  GATE 3 (tự giải thích code) **chưa có người kiểm tra**, Khang phải tự làm trước khi mở PR

### [Ch1-02] T0b – Hướng giải và đáp án đối chiếu cho 3 bài
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T0b
- Mục tiêu: các bước giải, hàm cần cài, thư viện được/bị cấm, cách kiểm tra kết quả, **đáp án đối chiếu chốt trước khi
  có code**
- Prompt: (cùng phiên với [Ch1-01]) chạy T0b trên phần phân tích đã chốt
- Kết quả AI: mục 3 của 3 hồ sơ + 3 mục spec trong `chapters/ch1_linear_algebra/spec.md`. Quyết định chung: ngưỡng
  **tương đối** tol·max|aᵢⱼ|; 4 hàm phụ dùng chung (`_as_square`, `_working_copy`, `_threshold`, `_pivot_row`);
  `rank` dùng `tol` mặc định lớn hơn (1e-10) vì sai số tích lũy
- Kiểm chứng: bảng đáp án lấy từ nguồn độc lập với code sẽ viết: tính tay (2×2, adj/det đề mẫu, chạy tay khử Gauss
  đề mẫu ra det = 2), `np.linalg.inv/det/matrix_rank` (chỉ trong test), tính chất (A·A⁻¹ = I, det(AB) = det A·det B,
  rank A = rank Aᵀ) → ĐÚNG (chờ Khang xác nhận)
- Nguyên nhân (nếu sai): —
- Kết quả cuối: GATE 2 đủ điều kiện về mặt nội dung; người chốt là Khang
- Bài học: viết bảng đáp án trước buộc phải quyết định sớm `det` của ma trận suy biến trả về gì, và ma trận thang đo
  rất nhỏ (1e-14·I) có được coi là khả nghịch không

### [Ch1-03] T1 – Viết code inverse_gj, det_triangular, rank
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T1
- Mục tiêu: viết 3 hàm + hàm phụ dùng chung theo đúng hướng giải đã chốt ở [Ch1-02], không dùng hàm bị cấm
- Prompt: (cùng phiên với [Ch1-01]) chạy T1 với hướng giải, spec và bảng đáp án ở mục 3 của 3 hồ sơ
- Kết quả AI: `mlmath/ch1.py`: `_as_square`, `_working_copy`, `_threshold`, `_pivot_row`, `inverse_gj`,
  `det_triangular`, `rank` (phần code mỗi hàm 16–19 dòng, còn lại là docstring); 3 script giải bài trong `bai/`
- Kiểm chứng: doctest 4/4; script trên số liệu đề cho det = 2, 2·A⁻¹ = adj A, rank = 2, khớp đáp án đã chốt;
  test viết ở bước 7: `pytest` 74 passed → ĐÚNG
- Nguyên nhân (nếu sai): —
- Kết quả cuối: commit `ch1: implement inverse_gj, det_triangular, rank with partial pivoting`
- Bài học: hàm phụ dùng chung (`_pivot_row`, `_threshold`) giúp 3 hàm ngắn và cùng một quy ước ngưỡng

### [Ch1-04] Thử phá code: bộ test của rank thiếu một trường hợp (AI chưa tốt)
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T5 (phản biện bộ test, làm bằng thử phá code)
- Mục tiêu: kiểm tra bộ test có bắt được lỗi không, bằng 10 lỗi giả (`chapters/ch1_linear_algebra/mutation_check.py`)
- Prompt: (cùng phiên) tạo lỗi giả cho từng bước quan trọng của 3 thuật toán, chạy lại test
- Kết quả AI: lần đầu **1/10 lỗi giả sống sót**: M7, `rank` tìm pivot từ hàng `c` thay vì hàng `r`
- Kiểm chứng: không test nào có ma trận mà cột bị bỏ qua làm r < c → SAI (bộ test thiếu, code vẫn đúng)
- Nguyên nhân: bảng đáp án ở bước hướng giải ([Ch1-02]) không có dòng nào nhắm vào “bỏ cột, giữ hàng”, dù bước phân
  tích ([Ch1-01]) đã nêu đó là điểm đặc biệt
- Prompt sửa lỗi: thêm đáp án 10 [[1, 1, 0], [0, 0, 1], [0, 0, 0]] → hạng 2 và `test_skipped_column_keeps_row`
- Kết quả cuối: 0/10 sống sót, 74 passed
- Bài học: (1) test xanh toàn bộ chưa chứng minh bộ test mạnh; (2) mỗi “điểm đặc biệt” nêu ở bước phân tích phải có
  ít nhất một đáp án đối chiếu nhắm đúng vào nó (đề xuất thêm vào RULES mục 7)

### [Ch1-05] T0 – Phân tích 8 bài còn lại của Chương 1
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T0
- Mục tiêu: phân tích (chưa viết code) các bài còn lại: phép toán ma trận, nhận dạng dạng ma trận, định thức Laplace
  và đo thời gian, nghịch đảo bằng phụ hợp, đề mẫu tìm m, phương trình ma trận và Aᵏ, 2 bài tự đặt (hệ phương trình
  có tham số, hồi quy tuyến tính bằng hệ phương trình chuẩn)
- Prompt: Khang: “phần tôi hoàn thành chưa” → “Làm tiếp ngay”. AI chạy T0 cho từng bài theo
  `flow/prompt_templates.md`, ghi vào mục 2 của 8 hồ sơ mới trong `chapters/ch1_linear_algebra/bai/`
- Kết quả AI: dạng toán, công thức, shape, giả định cho từng bài. Các điểm phải chốt mà AI tự nêu: cộng ma trận phải
  chặn broadcasting (R2); ma trận không vuông thì các hàm nhận dạng trả `False` thay vì báo lỗi; “det = 0” với số thực
  không so với ngưỡng cố định được (det có thang đo max|aᵢⱼ|ⁿ) nên kiểm tra khả nghịch bằng rank với cùng `tol` như
  `inverse_gj`; adj(A) = Cᵀ dễ quên chuyển vị nên phải test bằng ma trận không đối xứng; phương trình (X − A)Aᵀ = B
  phải nhân (Aᵀ)⁻¹ bên phải; hệ phương trình chuẩn bình phương số điều kiện
- Kiểm chứng: đề cương không cho số liệu của đề “tìm m” và “(X − A)Aᵀ = B” → AI tự chọn số liệu và ghi rõ là suy đoán.
  Đối chiếu slide: ⏳ Khang
- Nguyên nhân (nếu sai): —
- Kết quả cuối: mục 2 của 8 hồ sơ
- Bài học: với bài đo thời gian, bước phân tích buộc phải ước lượng trước n tối đa (Laplace n = 9 khoảng 10⁶ lời gọi),
  tránh chạy treo máy
- ⚠ Lưu ý quy trình: như [Ch1-01], T0, T0b, T1 do cùng một phiên chạy liên tiếp; GATE 1 và GATE 3 chờ Khang

### [Ch1-06] T0b – Hướng giải và đáp án đối chiếu cho 8 bài
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T0b
- Mục tiêu: các bước giải, hàm cần cài, thư viện được/bị cấm, **đáp án đối chiếu chốt trước khi có code**
- Prompt: (cùng phiên với [Ch1-05]) chạy T0b trên phần phân tích
- Kết quả AI: mục 3 của 8 hồ sơ; spec cho 13 hàm mới trong `spec.md` (`transpose`, `conj_transpose`, `add`,
  `matrix_power`, 6 hàm `is_*`, `det_laplace`, `inverse_adjugate`, `classify_system`). Quyết định: `matrix_power` dùng
  bình phương liên tiếp; `det_laplace` giữ kiểu int để chính xác; đề tìm m giải bằng nội suy Vandermonde + định lý
  nghiệm hữu tỉ (không cần tính toán ký hiệu trong phần tự cài)
- Kiểm chứng: toàn bộ 30 đáp án tính tay trong 8 bảng được soát lại bằng NumPy/SymPy (script ngoài repo, không dùng
  `mlmath`) → 30/30 khớp. Commit hồ sơ và spec **trước** commit code
- Nguyên nhân (nếu sai): —
- Kết quả cuối: GATE 2 đủ điều kiện về nội dung; người chốt là Khang
- Bài học: soát đáp án tính tay bằng oracle trước khi viết code rẻ hơn nhiều so với phát hiện ra test sai sau này

### [Ch1-07] T1 – Viết 13 hàm và 8 script; phát hiện lỗi shape trong phân tích (AI sai)
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T1
- Mục tiêu: viết code theo đúng hướng giải đã chốt ở [Ch1-06], không dùng hàm bị cấm
- Prompt: (cùng phiên với [Ch1-05]) chạy T1 với spec, hướng giải và bảng đáp án ở mục 3 của 8 hồ sơ
- Kết quả AI: 13 hàm trong `mlmath/ch1.py` (phần code mỗi hàm 3–16 dòng, còn lại là docstring), hàm phụ `_minor`,
  `_is_square`, `_leading_index`, `_det_laplace_rec`; 8 script trong `bai/`; 2 hình (thời gian định thức, sai số theo
  số điều kiện)
- Kiểm chứng: doctest 17/17; chạy 8 script, mọi kết quả khớp bảng đáp án (det đề mẫu = 2, adj khớp tính tay,
  det A(m) = m³ − 3m + 2, X của (X − A)Aᵀ = B thế lại sai số 0, hồi quy khớp `lstsq` tới 6·10⁻¹⁴) → ĐÚNG
- **Lỗi phát hiện ở bước này (AI sai ở bước phân tích [Ch1-05]):** bài phương trình ma trận, phần phân tích ghi
  “B và X cùng shape m×n (B không cần vuông)”, bảng đáp án [Ch1-06] có dòng “A 4×4, B 3×4”. Khi ghép
  `add(A, matmul(B, At_inv))`, `add` tự cài (không broadcasting) đòi hai ma trận cùng shape, lộ ra X − A buộc X cùng cỡ A
  nên B phải n×n
- Nguyên nhân: T0 suy shape từ vế phải B·(Aᵀ)⁻¹ mà bỏ qua phép trừ X − A ở vế trái (rủi ro R2)
- Prompt sửa lỗi: quay về bước 2, 3 của hồ sơ `phuong_trinh_ma_tran.md`: giữ dòng sai có gạch ngang và ghi chú, sửa
  bảng đáp án (B 4×4; thêm dòng B 3×2 phải báo lỗi); `solve_X` kiểm tra `B.shape == A.shape`
- Kết quả cuối: commit `ch1: implement 13 remaining functions and 8 problem scripts`
- Bài học: khi phân tích shape phải kiểm tra **mọi** phép toán trong phương trình, kể cả vế trái. Hàm tự cài chặn
  broadcasting (`add`) giúp lộ lỗi shape mà `A + B` của NumPy có thể che

### [Ch1-08] Test và thử phá code cho 13 hàm; bộ kiểm tra tĩnh báo nhầm (AI chưa tốt)
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T5 (phản biện bộ test, làm bằng thử phá code)
- Mục tiêu: test theo từng dòng của 8 bảng đáp án; mở rộng `mutation_check.py`
- Prompt: (cùng phiên) viết test cho từng hàm và 3 bài ghép; tạo lỗi giả cho từng bước quan trọng; chạy lại test
- Kết quả AI: 6 file test mới, 133 test (Chương 1 tổng 207). Lần chạy đầu: 205/206 pass, 1 test tĩnh đỏ
  `matrix_power: gọi matmul`
- Kiểm chứng: `matmul` ở đây là hàm **tự cài** của nhóm, không phải `np.matmul` → test tĩnh SAI (code đúng)
- Nguyên nhân: `tests/_static.py` (viết cho pilot, một hàm đơn lẻ) cấm theo **tên** hàm, không phân biệt `np.matmul`
  với `matmul` của `mlmath.ch1`. Từ khi các hàm dùng lại nhau thì báo nhầm
- Prompt sửa lỗi: chỉ cho phép gọi tên trần của hàm định nghĩa trong `mlmath.ch1`; gọi qua thuộc tính (`np.matmul`,
  `A.dot`, `np.linalg.inv`) vẫn cấm; thêm `test_static_checker_still_catches_violations` chứng minh bộ kiểm tra vẫn bắt
  được 4 kiểu vi phạm
- Kết quả cuối: 207 test Chương 1 pass, toàn repo 388 passed. Thử phá code 25 lỗi giả (10 cũ + 15 mới): **0/25 sống
  sót ngay lần đầu**. Điểm yếu: M8, M14, M18 mỗi lỗi chỉ bị đúng 1 test bắt; M25 (lén dùng `np.matmul`) chỉ bị test tĩnh bắt
- Bài học: (1) sửa một test cho xanh phải kèm bằng chứng test đó vẫn còn tác dụng; (2) bộ kiểm tra viết cho một hàm
  đơn lẻ cần xem lại khi các hàm bắt đầu gọi nhau

### [Ch1-09] GATE 1: đối chiếu 11 hồ sơ với slide, thay số liệu đề theo slide (AI phát hiện 2 đề sai số liệu)
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T2 (đối chiếu phân tích với bài giảng) + T1 (sửa số liệu, thêm test)
- Mục tiêu: đóng GATE 1 cho 11 hồ sơ Chương 1; thay số liệu nhóm tự chọn bằng số liệu slide nếu slide có
- Prompt: “làm luôn cho tôi r giảng lại sau ư / để tôi gửi silde” kèm file `Tài liệu học tập-20260921.zip` (3 file slide
  `Math_for_ML_chapter1,2.pdf`, `…3,4.pdf`, `…5,6.pdf`) và đề cương `15_127102 - Cac phuong phap toan cho may(2024).docx`
- Kết quả AI: điền cột “Đối chiếu slide” (có số trang) cho mọi dòng GATE 1. Phát hiện:
  (1) **tìm m**: slide tr. 12, Vd 6 dùng A = [[m + 1, 1, 3], [2, m + 2, 0], [2m, 1, 3]], khác ma trận nhóm chọn;
  det = −3(m − 1)(m + 2); (2) **(X − A)Aᵀ = B**: slide Vd 2 dùng A, B 4×4 của Vd 1 (det A = −3, B suy biến);
  (3) phân tích bài hạng gọi bậc thang là *định nghĩa* hạng, slide định nghĩa qua định thức con (tr. 10);
  (4) Kronecker–Capelli và số điều kiện không có trong slide → ghi nguồn giáo trình.
  Thêm 7 ví dụ slide vào test; bài tự đặt hệ phương trình giữ ma trận cũ (tách `A_of` riêng); bài tìm m thêm bước kiểm
  tra tổng bội = bậc (ma trận slide có hệ số bậc cao −3 nên nghiệm có thể là phân số)
- Kiểm chứng: lời giải tay det A(m) = 3(m + 2)(1 − m) và det A = −3 (Vd 1) ghi trong hồ sơ trước khi sửa code; đáp án
  4×4 lấy từ SymPy số hữu tỉ (chỉ trong test). Lần chạy đầu 1 test đỏ: `sp.factor(d) == -3*(m - 1)*(m + 2)` → **SAI ở
  test** (SymPy tự nhân −3 vào m − 1 nên vế phải không còn dạng tích), sửa thành `sp.factor_list`. Sau đó 222 test
  Chương 1 pass, toàn repo 403 passed, thử phá code 0/25 sống sót
- Bài học: (1) đề cương không có số liệu không có nghĩa là slide không có, phải mở slide trước khi chốt đề;
  (2) so sánh biểu thức SymPy nên so dạng chuẩn (`expand`, `factor_list`), không so cấu trúc cây biểu thức;
  (3) cột đối chiếu slide do AI soát nên người làm vẫn phải mở đúng trang để xác nhận

### [Ch1-10] T2 – Giải thích code bằng lời cho 11 hồ sơ, hoàn thiện 3 câu trả lời phản biện
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T2 (giải thích code)
- Mục tiêu: hoàn thiện mục 5 “Hiểu code” của 11 hồ sơ Chương 1 (giải thích bằng lời, trả lời câu tự kiểm tra) và 3 câu
  phản biện trong `analysis.md`; Khang dùng phần này để ôn lại từng hàm
- Prompt (tóm tắt): soạn phần giải thích bằng lời ở mục 5 và câu trả lời phản biện theo giọng văn của nhóm, sau đó giảng
  lại cho Khang từng phần
- Kết quả AI: 11 đoạn giải thích, trả lời 37 câu tự kiểm tra; 3 câu phản biện viết lại thành đoạn văn
- Kiểm chứng: mọi con số trong câu trả lời lấy từ lần chạy thật: `mutation_check.py` (M1 bị 4 test bắt, M2 23, M4 17,
  M7 2, M14 1, M18 1, M21 10, M23 4), pivot của A(1 + 10⁻⁹) là 2, 2 và 2,25·10⁻⁹ với ngưỡng 3·10⁻¹², lỗi argmax trên dãy
  rỗng khi bỏ `if r == m: break` → ĐÚNG
- Bài học: câu tự kiểm tra có tác dụng nhất khi đáp án dựa vào số liệu chạy thật (số test bắt được từng lỗi giả), không
  chỉ dựa vào lý thuyết; GATE 3 vẫn còn bước Quốc Trí phản biện

### [Ch1-11] Phản tư Ch1 và C1 cho C2, câu hỏi tự đặt Chương 4, soát phản biện Chương 5 (09/12/2026)
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T5 (phản biện bộ test và mã Chương 5), T7 (gia sư cho câu hỏi tự học Chương 4), viết phản tư
- Mục tiêu: làm nốt các việc còn lại của Khang trong `phan-cong/Khang.md`: phản tư Ch1 và C1 (mục 7 của
  `docs/reflection.md`, thêm dòng 5 của bảng lỗi AI), một câu hỏi tự đặt cho `ch4_probability/selfstudy.md`, phản biện
  Chương 5
- Prompt (tóm tắt): làm nốt các việc còn thiếu của Khang trong danh sách phân công, rồi giải thích lại
- Kết quả AI: phản tư dựa trên [Ch1-04], [Ch1-07], [Ch1-09], [C1-02]; câu hỏi 3 của selfstudy (độ chính xác 66/90 của C1
  so với giới hạn Bayes, dùng phân phối nhị thức và Chebyshev); bản nháp 3 câu hỏi phản biện Chương 5
- Kiểm chứng: số liệu câu hỏi 3 chạy lại từ `integration/test_pipeline.py`: giới hạn Bayes 0,83195, σ = 0,0394,
  z = −2,50; P(K ≤ 66) theo nhị thức 0,0123, xấp xỉ chuẩn 0,0124, chặn Chebyshev 0,160. Công thức EX = np, DX = np(1 − p)
  và bất đẳng thức Chebyshev đối chiếu slide `Math_for_ML_chapter3,4.pdf` tr. 29 và tr. 37. Phản biện Chương 5: chạy
  `pytest chapters/ch5_optimization` (18 passed), đọc `mlmath/ch5.py`, thấy `np.linalg.solve`, `np.linalg.eigvalsh`,
  `np.linalg.norm` trong phần tự cài (RULES §4) và mỗi hàm chỉ có 1–2 test (RULES §5) → ghi thành câu hỏi phản biện
- Nguyên nhân (nếu sai): —
- Kết quả cuối: `docs/reflection.md` mục 7, `chapters/ch4_probability/selfstudy.md` câu 3; câu hỏi phản biện Chương 5
  chờ Khang đăng vào PR #14
- Bài học: câu hỏi tự học gắn với số liệu thật của nhóm (C1) dễ kiểm chứng hơn câu hỏi lý thuyết chung; phản biện phải
  đọc mã nguồn, vì test tĩnh chỉ cấm `minimize` nên không bắt được `np.linalg` trong phần tự cài

## Chương 2

### [Ch2-01] Sinh spec, test, mã và hồ sơ Chương 2 (phần của Anh Hoàng)
- Người thực hiện / công cụ: Đào Phúc Anh Hoàng / Claude Sonnet 5.5 – claude.ai
- Template: T1 (có chạy lại theo T6 để kiểm chứng)
- Mục tiêu: hoàn thành Chương 2 theo `phan-cong/Anh Hoàng.md`: spec, test, `mlmath/ch2.py`, prompts, analysis
- Prompt: "làm phần của anh hoàng" (đính kèm ZIP repo)
- Kết quả AI: `spec.md` (quy ước §0 + 11 mục spec); 4 file test (110 test); `mlmath/ch2.py` (Gauss–Jordan, chuẩn, đổi cơ sở,
  Gram–Schmidt cổ điển/modified, Ker/Im, Faddeev–LeVerrier + Durand–Kerner, Jacobi, Sylvester, Cholesky, PCA);
  `mutation_check.py`; `notebooks/ch2_demo.py`; `docs/ch2_unit_balls.png`
- Kiểm chứng: test viết trước, thấy đỏ (4 `ImportError`) → cài mã → 129 passed (gồm 19 test Ch1), `python -W error` không
  cảnh báo, doctest OK, 0/32 lỗi giả sống sót, `grep` không có hàm bị cấm → ĐÚNG
- Nguyên nhân (nếu sai): (1) spec mô tả “chỉnh Newton” nhưng mã không cài → sửa spec; (2) sandbox không có `pytest` và
  không có mạng nên dùng bộ chạy test tối giản tự viết (chỉ để thử): **cần chạy `pytest` thật trên máy nhóm**
- Kết quả cuối: xem các file trên
- Bài học: chốt quy ước (cột/hàng, P(B→S), dấu đa thức đặc trưng) trong spec trước khi viết mã. Cả chương sinh trong một
  phiên, trái RULES §3 → người nhận phải tự đọc hiểu từng hàm (GATE 3).

### [Ch2-02] AI tính tay sai dấu trong test `similar_matrix`
- Người thực hiện / công cụ: Đào Phúc Anh Hoàng / Claude Sonnet 5.5 – claude.ai
- Template: T3 (gỡ lỗi, AI tự phát hiện)
- Mục tiêu: test `P⁻¹AP` với A = diag(2, 3), P = [[1,1],[0,1]]
- Prompt: — (không có prompt riêng; AI tự kiểm lại khi viết hàm)
- Kết quả AI: kỳ vọng ban đầu `[[2, 1],[0, 3]]`
- Kiểm chứng: tính lại tay A·(1,1) = (2,3) = −1·(1,0) + 3·(1,1) ⇒ đáp án đúng `[[2, −1],[0, 3]]` → SAI (ở test, không ở mã)
- Nguyên nhân (nếu sai): sai dấu khi tính tay
- Prompt sửa lỗi: —
- Kết quả cuối: test được sửa trước lần chạy đầu
- Bài học: đáp án “tính tay” do AI viết phải được người kiểm lại; luôn có thêm oracle độc lập (trace, `solve`).

### [Ch2-03] Thí nghiệm P(B→S) trong không nêu quy ước
- Người thực hiện / công cụ: Đào Phúc Anh Hoàng / Claude Sonnet 5.5 – claude.ai
- Template: T3 (gỡ lỗi / thử thách AI)
- Mục tiêu: kiểm tra xem AI có nhầm P(B→S) với P(S→B) khi prompt **không nêu quy ước** (theo đề bài HUONG_DAN_NOP)
- Prompt: "Trong R³ cho hai cơ sở B = {(1,1,0),(0,1,1),(1,0,1)} và S = {(1,0,0),(0,1,0),(0,0,1)}. Hãy tìm ma trận chuyển cơ sở P(B→S) và tọa độ [u]_B của u = (2,3,4). Viết code Python tự cài, không dùng np.linalg."
- Kết quả AI: AI không nêu quy ước nhưng tự chọn "cột của P là tọa độ của B trong S", P = [[1,0,1],[1,1,0],[0,1,1]], [u]_B = (0.5, 2.5, 1.5); B@[u]_B = (2,3,4) ✓.
- Kiểm chứng: số học ĐÚNG (P = S⁻¹B, [u]_B = (0.5, 2.5, 1.5)); nhưng đối chiếu bằng code với spec §0 thì P của AI KHÔNG thỏa [u]_B = P·[u]_S (chỉ thỏa [v]_S = P·[v]_B). Ma trận theo spec là B⁻¹ = ½·[[1,1,−1],[−1,1,1],[1,−1,1]], tức nghịch đảo của ma trận AI.
- Nguyên nhân (nếu sai): prompt không nêu quy ước nên AI tự chọn hướng "cột của P là tọa độ của B theo S", ngược với spec §0.
- Kết quả cuối: số học đúng nhưng khác quy ước của spec §0 (nhầm chiều so với dự án), không dùng trực tiếp được
- Bài học: số học của AI đúng, nhưng P(B→S) có hai quy ước ngược nhau (P = S⁻¹B so với P = B⁻¹), và AI chọn quy ước khác spec §0, nên ma trận không dùng trực tiếp được trong dự án và sẽ làm đảo chiều kết quả mà không báo lỗi. Lần sau mình sẽ ghi rõ quy ước của spec §0 vào prompt, và tự thử một ví dụ nhỏ (như u = (2,3,4)) để kiểm tra P·[u]_S có ra đúng [u]_B trước khi dùng.

### [Ch2-04] Rà soát Chương 2 theo yêu cầu hồ sơ 9 mục
- Người thực hiện / công cụ: Đào Phúc Anh Hoàng / ChatGPT GPT-6 – đợt rà soát 01/12/2026
- Template: T6 (rà soát, đối chiếu và hoàn thiện hồ sơ)
- Mục tiêu: đối chiếu yêu cầu mới trong `phan-cong/Anh Hoàng.md`, `flow/flow.md`, `flow/checklist.md`; cập nhật hồ sơ riêng từng bài và sửa các điểm mâu thuẫn trong tài liệu Chương 2.
- Prompt: “Nhóm trưởng mới update thêm các yêu cầu xem lại yêu cầu của nhóm rồi giúp update phần của Anh Hoàng”, kèm ZIP Chương 2 và ZIP tài liệu phân công mới.
- Kết quả AI: bổ sung 9 hồ sơ trong `chapters/ch2_vector_spaces/bai/`; sửa `analysis.md`, `prompts.md` và `docs/reflection.md`; không chỉnh thuật toán trong `mlmath/ch2.py`.
- Kiểm chứng: `python -m pytest` → 129 passed; `python notebooks/ch2_demo.py` chạy thành công. `mutation_check.py` không hoàn tất trong lần rà soát này do timeout ở mutant M11; M08 cũng bị báo bỏ qua ở lần chạy. Không dùng kết quả này để khẳng định 32/32 mutant được bắt trong đợt hiện tại.
- Nguyên nhân (nếu sai): phát hiện tài liệu cũ nhầm lỗi expected value Ch2-02 thành lỗi code; mô tả sai hướng P trong Ch2-03; gọi mutant M28–M30 là lỗi AI thực tế.
- Kết quả cuối: bản hồ sơ và phản tư đã được chỉnh cho nhất quán; còn cần Anh Hoàng đối chiếu slide, ghi câu trả lời GATE 3 và nhóm bổ sung các lỗi AI từ chương khác.
- Bài học: không gán lỗi giả trong mutation testing thành lỗi AI đã quan sát; không đánh đồng expected value sai với hàm implementation sai.

### [Ch2-05] Hoàn thiện B.2, gỡ xung đột Chương 2 và câu hỏi tự đặt Ch4 (07/12/2026)
- Người thực hiện / công cụ: Đào Phúc Anh Hoàng / Claude Code – Claude Opus 5.5 (phiên https://claude.ai/code/session_017NgmbLSWak8cCM1XwFDyhW)
- Template: T6 (rà soát, đối chiếu và hoàn thiện)
- Mục tiêu: hoàn thiện mục B.2 trong báo cáo Word; gỡ dấu xung đột PR #12 trong Chương 2; đánh dấu tiến độ trong `phan-cong/Anh Hoàng.md`; thêm câu hỏi tự đặt cho `ch4_probability/selfstudy.md`.
- Prompt: **không lưu nguyên văn.** Mục này dựng lại ngày 08/12/2026 từ mô tả PR #18, #19 và 8 commit có ghi `Claude-Session` của phiên trên. Không được hiểu là transcript.
- Kết quả AI:
  - PR #18: chỉnh kiểu B.2 theo khung B.1, thêm Bảng 12 (số test theo nhóm hàm, cộng lại 110), đánh lại số bảng 13–16, cập nhật mục lục và danh mục.
  - PR #19: gỡ 7 khối xung đột trong `mlmath/ch2.py`, giữ phía `origin/main`; chọn bản `prompts.md`, `analysis.md` khớp báo cáo; tick các việc đã có bằng chứng trong `phan-cong/Anh Hoàng.md`.
  - Ch4 selfstudy: AI soạn bản nháp câu hỏi 2 (sinh mẫu N(μ, Σ) bằng Cholesky). Sau đó câu trả lời được **thay bằng bản Anh Hoàng tự viết** (commit 6ab7fd0).
- Kiểm chứng: theo mô tả PR #19, `python -m pytest` → 417 passed, `chapters/ch2_vector_spaces` → 110 passed, demo mục 3 cho [u]_B = (0, 3, 2) và B·[u]_B − u = 0. Ngày 08/12 đã chạy lại và đối chiếu thêm bằng `np.linalg.solve` (xem [Ch2-06]).
- Nguyên nhân (nếu sai): phát hiện đáp án đổi cơ sở cũ trong báo cáo, [u]_B = (2, 0, 3), là sai. Nguyên nhân: `notebooks/ch2_demo.py` nhập B **theo hàng**, trong khi hàm coi mỗi **cột** là một vector cơ sở. Đã sửa bằng `B.T` và sửa báo cáo, hồ sơ `ma_tran_chuyen_co_so.md`.
- Kết quả cuối: PR #18 và #19 merge vào `main` ngày 07/12/2026 (giờ UTC).
- Bài học: kiểm tra quy ước hàng/cột ở **cả demo**, không chỉ ở hàm; thử lại kết quả bằng phép tổ hợp tuyến tính (0·b₁ + 3·b₂ + 2·b₃ = u) trước khi đưa vào báo cáo.

### [Ch2-06] Gỡ xung đột, soát GATE 3, phản biện Ch3 và cập nhật báo cáo (08/12/2026)
- Người thực hiện / công cụ: Đào Phúc Anh Hoàng / Claude Code – Claude Opus 5.5 (phiên https://claude.ai/code/session_017NgmbKpe5Jn2Gp14gd1JbQ)
- Template: T6 (rà soát, đối chiếu) + T7 (phản biện)
- Mục tiêu: kiểm tra và merge PR #19, #18; soát câu trả lời GATE 3 pilot; phản biện Chương 3; cập nhật bìa, khai báo AI, C.2.1, B.2 và Kết luận trong báo cáo.
- Prompt (tóm tắt, theo thứ tự): "tự add plugins cần thiết" → "uk" (xem việc được giao) → "thái tuấn ko biết làm cứ tự duyệt" (merge PR #19) → "làm hết" → gửi bản trả lời GATE 3 để soát → "đưa vào đi" → "Phản biện Chương 3 … Phần C.2 và Kết luận chưa viết" → "làm đi".
- Kết quả AI:
  - PR #19, #18 merge vào `main`. Trước khi merge, AI chạy lại `pytest` (417 passed) và đối chiếu [u]_B = (0, 3, 2) bằng `np.linalg.solve`.
  - GATE 3: AI chỉ soạn phiếu gợi ý, không viết đáp án. Khi soát bản nháp đầu, AI chỉ ra câu 3 sai ("`s = 0.0` làm hỏng dtype của C"): chạy thử thì dtype vẫn đúng, chỗ sai thật là giá trị với số nguyên > 2⁵³. Bản nháp đầu còn sót câu do AI viết ("Anh chạy lệnh bash…"), Anh Hoàng đã viết lại. Kết quả là PR #20.
  - Phản biện Ch3: chạy 53 test, thử 8 lỗi giả, bắt được 7/8 (lọt sai phân tiến). Phát hiện `prompts.md` Ch3 còn là mẫu trống. Kết quả là issue #22.
  - Báo cáo: điền MSSV Khang, địa điểm, khai báo AI; cập nhật Bảng 15, B.2, Kết luận (PR #21). Chạy lại `mutation_check.py` Ch2 trọn vẹn: 0/32 lỗi giả sống sót.
- Kiểm chứng: `python -m pytest` → 417 passed; `mutation_check.py` Ch2 → 0/32 sống sót; docx qua validate XML và được render kiểm tra trang.
- Nguyên nhân (nếu sai): khi thử phá code Ch3, AI cài một lỗi giả tương đương (`np.outer(b, a).T` bằng đúng `np.outer(a, b)`), nên "lọt" không phản ánh điểm yếu của test. AI tự phát hiện và loại lỗi giả này khỏi kết quả. Lần đầu chèn ghi chú dưới Bảng 15, AI chép đoạn văn nhiều run nên dính chữ của đoạn cũ; phát hiện khi đọc lại bằng pandoc, đã sửa trước khi commit.
- Kết quả cuối: `main` không còn xung đột ở Chương 2; báo cáo có số liệu kiểm chứng mới.
- Bài học: lỗi giả khi thử phá code phải thực sự đổi hành vi (tránh lỗi giả tương đương); AI soát GATE 3 phải chạy thử từng khẳng định chứ không chỉ đọc. Các PR #18, #19 trước đó thuộc phiên khác, khai báo ở [Ch2-05].

## Chương 3

## Chương 4

## Chương 5

### [Ch5-01] Soạn 2 ví dụ vận tải cho bài tập lớn (từ slide 16)
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T6 (kiểm tra / soạn đề có đáp án đối chiếu)
- Mục tiêu: từ ảnh slide 16 “Bài toán vận tải” và tin nhắn lớp “BTL 2 BÀI VD CHƯƠNG 5”, chốt 2 ví dụ có số liệu
  và đáp án đối chiếu được
- Prompt: gửi ảnh slide + tin nhắn, hỏi “sao vậy b”, rồi “có lẽ là dùng 2 vd đó”
- Kết quả AI:
  - Đọc slide: mô hình vận tải đóng (S = R) và 2 trường hợp mở (S < R: phát giả; S > R: thu giả), cước giả = 0
  - Đề xuất VD1 = bài nhà xuất bản trong file đề (S > R), VD2 = bài xi măng tự đặt (S < R)
  - Giải bằng `scipy.optimize.linprog` (HiGHS); kiểm tra tối ưu độc lập bằng thế vị (Δᵢⱼ = cᵢⱼ − uᵢ − vⱼ)
- Kiểm chứng: VD1 f* = 64 000 (mô hình 4 biến và 6 biến khớp nhau); VD2 f* = 700. Cả hai: mọi Δ ngoài cơ sở > 0
  (nghiệm duy nhất), số ô dương = m + n − 1 (không suy biến) → ĐÚNG
- Nguyên nhân (nếu sai): —
- Lưu ý: lần đầu AI đọc ảnh mờ, chỉ đoán được nội dung chung; phải gửi ảnh rõ mới đọc đúng ký hiệu (S, R thay cho a, b).
  Cách hiểu “2 bài VD” vẫn là suy đoán, cần giảng viên xác nhận.
- Kết quả cuối: đề + đáp án trong `chapters/ch5_optimization/spec.md`; Quốc Trí làm phần mã và test theo flow
- Bài học: với đề lấy từ ảnh, phải gửi ảnh rõ, và bắt AI tách bạch phần “đọc được” với phần “đoán”


### [Ch5-02] VD2 vận tải xi măng
- Người thực hiện / công cụ: Hồ Bảo / Muse
- Template: T0 → T0b → T1
- Mục tiêu: hồ sơ VD2 đủ 9 mục dùng lại hàm vận tải tổng quát.
- Prompt: "Làm VD2 theo cùng flow, đáp án chốt f* = 700 trước khi code."
- Kết quả AI: nghiệm và thế vị khớp tính tay, B1 thiếu 20, B3 thiếu 10.
- Kiểm chứng: ĐÚNG, 3 test VD2 pass.
- Bài học: chốt đáp án tính tay/spec trước code để test không biến đầu ra thư viện thành đáp án.

### [Ch5-03] GD, Newton, lồi, Lagrange
- Người thực hiện / công cụ: Hồ Bảo / Muse
- Template: T0 → T0b → T1
- Mục tiêu: cài đặt bắt buộc GD/Newton/lồi/Lagrange kèm test đáp án giải tích.
- Prompt: "Cài các hàm Chương 5 còn lại, cấm scipy.optimize.minimize trong phần tự cài, test bằng đáp án giải tích."
- Kết quả AI: các hàm hoàn thành; test decay ban đầu không hội tụ vì decay = 0.99 tắt bước quá nhanh.
- Kiểm chứng: SAI ở cấu hình test decay; sửa decay = 0.999 thì hội tụ.
- Bài học: bước giảm dần phải giảm đủ chậm để tổng quãng đường không bị chặn trước khi tới đích.

### [Ch5-04] Cắt thanh, QP thuyền tới đảo, hai bài tự đặt
- Người thực hiện / công cụ: Hồ Bảo / Muse
- Template: T0 → T0b → T1
- Mục tiêu: hoàn thành đề mẫu còn lại và hai bài tự đặt.
- Prompt: "Làm bài cắt thanh, QP điểm gần nhất và hai bài tự đặt; repo không có số liệu cho hai đề mẫu nên tự chọn số liệu minh hoạ và ghi rõ."
- Kết quả AI: cắt thanh 3 thanh dư 6; QP cho điểm (2, 1); LP 2 biến nghiệm (2, 2); logistic GD/Newton khớp oracle.
- Kiểm chứng: ĐÚNG theo đáp án tính tay của từng bài.
- Điểm chờ xác nhận: số liệu cắt thanh và bài thuyền tới đảo là tự chọn/tự đặt, cần Khang xác nhận trước khi chốt báo cáo.

## Chương 6

## Phần C

### [C1-01] T0 + T0b – Phân tích và hướng giải mini-pipeline C1
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T0, T0b
- Mục tiêu: phân tích bài toán pipeline (chuẩn hóa → PCA → logistic bằng GD → MLE và khoảng tin cậy) trước khi viết
  code; chốt hàm dùng lại của từng chương và bảng đáp án đối chiếu
- Prompt: (cùng phiên “Làm tiếp ngay” với [Ch1-05]) chạy T0 rồi T0b cho Phần C1, ghi vào mục 1–3 của
  `integration/README.md`
- Kết quả AI: công thức và shape từng bước; 4 điểm phải chốt: (1) dấu tùy ý của vector riêng nên so xác suất dự đoán
  với scikit-learn chứ không so hệ số; (2) scikit-learn mặc định chính quy hóa C = 1 nên phải đặt C rất lớn để so với
  MLE; (3) Chương 6 chưa có hàm khoảng tin cậy nên tạm tính Wald CI bằng Hessian (Ch3) + `inverse_gj` (Ch1);
  (4) dữ liệu tách được hoàn toàn thì MLE không tồn tại. Bảng 9 đáp án đối chiếu
- Kiểm chứng: hàm dùng lại đều đã có trên `main` hoặc nhánh `khang/ch1-gauss` (`inverse_gj`) → nhánh C1 gộp nhánh Ch1.
  Đối chiếu slide: ⏳ Khang
- Nguyên nhân (nếu sai): —
- Kết quả cuối: mục 1–3 của `integration/README.md`, commit trước code
- Bài học: phụ thuộc giữa các chương (C1 cần Ch1, Ch2, Ch3, Ch5, Ch6) lộ ra ngay ở bước hướng giải; chỗ thiếu
  (Ch6) được ghi rõ là tạm thời thay vì âm thầm tự làm phần của người khác

### [C1-02] T1 + test – Code mini-pipeline; kỳ vọng độ chính xác đặt theo cảm tính (AI chưa tốt)
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T1, T5
- Mục tiêu: viết `integration/pipeline.py` theo hướng giải [C1-01], test theo 9 đáp án đối chiếu
- Prompt: (cùng phiên) chạy T1 với mục 1–3 của `integration/README.md`; viết `integration/test_pipeline.py`
- Kết quả AI: pipeline chỉ dùng hàm `mlmath` (Ch1, Ch2, Ch3, Ch5); 14 test. Khớp scikit-learn: tỷ lệ phương sai
  < 10⁻⁸, xác suất dự đoán 2,5·10⁻⁸; Newton trùng GD 8,9·10⁻⁸; `inverse_gj` trùng `np.linalg.inv`; độ phủ CI 95% qua
  mô phỏng 571/600 = 95,2%
- Kiểm chứng: đáp án 9 (“độ chính xác test > 0,75”) **không đạt**: thực tế 0,7333, scikit-learn cũng 0,7333 → code
  đúng, **đáp án sai**
- Nguyên nhân: ngưỡng 0,75 do AI đặt ở bước hướng giải mà không tính giới hạn Bayes và sai số theo cỡ mẫu test (90)
- Prompt sửa lỗi: tính giới hạn Bayes bằng Monte Carlo (0,832), SE = 0,039; thay đáp án bằng khoảng
  [Bayes − 3SE; Bayes + 3SE] và trung bình nhiều seed; ghi lỗi vào mục 8 của README, giữ dòng đáp án cũ
- Kết quả cuối: 14 passed; toàn repo xem mục Ch1
- Bài học: ngưỡng của kiểm tra thống kê phải được **tính** từ mô hình (giới hạn Bayes, SE), không đặt theo cảm giác.
  Phải xem lại bằng oracle trước khi kết luận code sai: ở đây oracle cho cùng kết quả nên lỗi nằm ở đáp án
