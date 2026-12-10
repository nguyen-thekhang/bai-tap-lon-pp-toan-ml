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
| Ch3 | 8 | 5 | 0 | 0 | 0 | 4 (grad_det vi phạm RULES §4; tên hàm Taylor lệch khung; chẩn đoán sai lỗi cvxopt; chèn nhầm mục vào Phần C) |
| Ch4 | 2 | 0 | 0 | 0 | 1 ([Ch4-03]) | 1 (đáp án test chọn khi chưa tính trước, [Ch4-02]); chép từ `prompts.md`, chỉ có 2 mục |
| Ch5 | 4 | 2 | 1 | 0 | 0 | 1 (cấu hình test decay 0.99 ở [Ch5-03]) |
| Ch6 | 2 | 1 | 1 (miền tham số MAP, [Ch6-01]) | 0 | 0 | 0; chép từ `prompts.md`, chỉ có 2 mục |
| C1 | 5 | 3 | 0 | 1 (tràn số và Armijo gần nghiệm trong test MLE, [C1-04]) | 0 | 2 (ngưỡng thống kê, [C1-02]; test bắt nhầm underflow, [C1-04]) |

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

### [Ch3-01] Khởi động Chương 3: spec, prompt mẫu, hàm gradient số
- Người thực hiện / công cụ: Quốc Trí (phamquoctri-vsc) / Claude Sonnet 5.5 – claude.ai
- Template: T1
- Mục tiêu: bắt đầu `numerical_gradient`, `numerical_jacobian`, `numerical_hessian` và test theo file công việc của Trí
- Prompt: hãy giúp tôi bắt đầu dự án này kèm theo sự giải thích (kèm đề bài tập lớn và file công việc của Trí)
- Kết quả AI: spec nháp (oracle gồm xᵀAx với A không đối xứng), prompt mẫu, mã 3 hàm, 9 test; giải thích O(δ²) bằng khai triển Taylor
  và hình chữ V của sai số theo δ
- Kiểm chứng: AI chạy thử trong sandbox (không có `pytest`, dùng bộ chạy test tối giản chỉ để thử); Trí chạy test thật trên máy
  ở [Ch3-02] → pass → ĐÚNG về toán
- Nguyên nhân (nếu sai): không có lỗi toán. Lúc này AI chưa thấy `RULES.md`, `spec_template.md`, khung `ch3.py` của nhóm
- Prompt sửa lỗi: —
- Kết quả cuối: dùng làm nền cho các mục sau
- Bài học: đưa quy tắc của nhóm cho AI ngay từ đầu phiên

### [Ch3-02] code, test, script và tài liệu Chương 3 trong một phiên
- Người thực hiện / công cụ: AI / Claude Sonnet 5.5 
- Template: T1
- Mục tiêu: có đủ phần "cài đặt bắt buộc" của Chương 3
- Prompt: "Hãy tiếp tục thực hiện theo đề bài, sau đó đưa ra kết quả cuối cùng của chương 3, bao gồm các file code, test, script và tài liệu" (kèm spec nháp, prompt mẫu, 9 test)
- Kết quả AI: `ch3.py` (gradient/Jacobian/Hessian số, bảng 10 hàm, loss hồi quy và logistic, Taylor), 31 test, 2 script vẽ hình,
  `spec.md`, `analysis.md`, `prompts.md` (nháp)
- Kiểm chứng: AI chạy thử 31 test đạt; Taylor có độ dốc log-log 2.01 và 3.00; sai phân trung tâm nhỏ nhất 4.7e-12 tại δ ≈ 5.6e-6.
  Trí cho python chạy `python -m pytest chapters/ch3_matrix_calculus -v` → 31 passed → ĐÚNG về toán
- Nguyên nhân (nếu sai): (1) sandbox không có `pytest` nên chỉ là kết quả thử, đã được Trí chạy lại trên máy; (2) cả chương sinh
  trong một phiên, trái RULES §3 ("không sinh cả chương một lần") và chưa theo thứ tự T0 → T0b → T1
- Prompt sửa lỗi: —
- Kết quả cuối: xem các file trên; các sai lệch với quy tắc nhóm được xử lý ở [Ch3-03], [Ch3-04]
- Bài học: kết quả AI báo "đã chạy" vẫn phải được người dùng chạy lại trên máy mình. Cả chương sinh trong một phiên → người nhận
  phải tự đọc hiểu từng hàm (GATE 3).

### [Ch3-03] AI dùng hàm bị cấm trong `grad_det` khi đưa code vào `ch3.py` của nhóm
- Người thực hiện / công cụ: Quốc Trí (phamquoctri-vsc) / Claude Sonnet 5.5 – claude.ai
- Template: T1 (AI sai)
- Mục tiêu: sinh `mlmath/ch3.py` cuối để commit
- Prompt: "kiểm tra lại những hàm đã bị cấm nhưng AI vẫn đưa vào" (kèm ảnh chụp khung
  `ch3.py` 11 dòng, có `taylor_1`, `taylor_2`, `ArrayLike`)
  `ch3.py` 11 dòng, có `taylor_1`, `taylor_2`, `ArrayLike`)
- Kết quả AI: `ch3.py` 24 hàm, đổi tên Taylor theo khung; `grad_det` dùng `np.linalg.det` và `np.linalg.inv`; các hàm trong bảng đạo hàm
  không có docstring NumPy đầy đủ và không kiểm tra shape. Trí đã commit lên `main` (commit ee39b4d). AI cũng nói "khoảng 30 hàm"
  trong khi thực tế 24
- Kiểm chứng: `grep -c "^def "` → 24 (AI nói sai số hàm). `pytest` → 147 passed (chưa có test Ch3). Khi Trí dán `RULES.md`, AI đối chiếu
  §4 và thấy `np.linalg.*` chỉ được dùng làm oracle. Test tĩnh `ast` mới ([Ch3-04]) chạy trên bản cũ thì bắt đúng
  `np.linalg.det`, `np.linalg.inv` → SAI (vi phạm quy tắc nhóm, toán vẫn đúng)
- Nguyên nhân (nếu sai): AI chưa có `RULES.md` khi viết; ban đầu còn đặt tên `taylor_order1/2` lệch khung (`taylor_1/2`), được sửa khi đọc khung
- Prompt sửa lỗi: xem [Ch3-04]
- Kết quả cuối: bản `ch3.py` mới tuân thủ §4 (ma trận phụ hợp, định thức con tính bằng khử Gauss tự cài)
- Bài học: test so giá trị không phát hiện được việc gọi hàm bị cấm vì kết quả vẫn đúng (giống [Pilot-01]); cần test tĩnh `ast`

### [Ch3-04] Dán nguyên quy tắc nhóm vào prompt để sửa Chương 3
- Người thực hiện / công cụ: Quốc Trí (phamquoctri-vsc) / Claude Sonnet 5.5 – claude.ai
- Template: T1 + T6 (đối chiếu và hoàn thiện)
- Mục tiêu: đưa `ch3.py`, test, `spec.md` về đúng `RULES.md`, `spec_template.md`, `checklist.md`
- Prompt: Trí dán nguyên nội dung `flow/spec_template.md`, `flow/RULES.md`, `flow/checklist.md` (kết quả `cat`) cùng `prompts.md`,
  `analysis.md` của chương
- Kết quả AI: viết lại `ch3.py` (docstring NumPy có công thức, shape, Raises, độ phức tạp, ví dụ; `ValueError` cho shape sai; `grad_det`
  bằng ma trận phụ hợp, đúng cả khi X suy biến); thêm `test_ch3_no_forbidden.py` (test `ast` kèm test đối chứng) và
  `test_ch3_hand_values.py` (giá trị tính tay, ma trận suy biến, lỗi shape); `spec.md` 18 mục theo template
- Kiểm chứng: AI chạy `doctest` các ví dụ trong docstring → đạt; Trí chạy `python -m pytest` → 200 passed (147 cũ + 53 Ch3) → ĐÚNG
- Nguyên nhân (nếu sai): không phát hiện lỗi mới
- Prompt sửa lỗi: Quét mlmath/ch3.py theo flow/RULES.md §3 và §4: liệt kê rồi sửa mọi np.linalg/scipy/sympy/jax/torch, tên hàm lệch khung, docstring NumPy và ValueError còn thiếu, đếm số hàm bằng grep -c, thêm test ast kèm test đối chứng, chạy pytest và dán output.
- Kết quả cuối: đúng, đã push nhánh `tri/ch3-test-spec`
- Bài học: dán nguyên quy tắc và template của nhóm vào prompt cho kết quả đúng ngay; nên làm việc này ở đầu phiên

### [Ch3-05] Hồ sơ 9 bài và script giải bài
- Người thực hiện / công cụ: Quốc Trí (phamquoctri-vsc) / Claude Sonnet 5.5 – claude.ai
- Template: T1
- Mục tiêu: hồ sơ `chapters/ch3_matrix_calculus/bai/` đủ 9 mục theo `flow/bai_toan_template.md`
- Prompt: Trí dán `flow/bai_toan_template.md` và yêu cầu tiếp tục
- Kết quả AI: 9 script chạy trên số liệu của đề và 9 hồ sơ `.md`. Kết quả khớp tính tay: ∇f = (4, −5), Hessian [[2,−2],[−2,4]], quy tắc
  tích (15, 2, 7), w* = (1.1, 1.1) với Hessian [[8,12],[12,28]]
- Kiểm chứng: Trí chạy từng script và `python -m pytest` → 200 passed → ĐÚNG về kết quả
- Nguyên nhân (nếu sai): (1) AI không có hàm Sylvester của Ch2 nên tạm dùng định thức con chính tự cài (có `TODO` trong script);
  (2) hồ sơ mục 2–3 được dựng lại sau khi có code, nên GATE 2 (chốt đáp án trước khi có code) không đúng thứ tự (đã ghi chú đầu mỗi hồ sơ)
- Prompt sửa lỗi: —
- Kết quả cuối: xem `bai/`; còn các chỗ `(điền)` của người phản biện và đối chiếu slide
- Bài học: nói thật về thứ tự làm việc trong hồ sơ và PR; hồ sơ dựng lại không phải transcript nguyên văn

### [Ch3-06] Lỗi môi trường `cvxopt` khi chạy `pytest`: AI chẩn đoán sai
- Người thực hiện / công cụ: Quốc Trí (phamquoctri-vsc) / Claude Sonnet 5.5 – claude.ai
- Template: T3 (gỡ lỗi)
- Mục tiêu: `pytest` toàn repo pass
- Prompt: Trí dán kết quả `pytest` báo `ModuleNotFoundError: No module named 'cvxopt'` (test Ch5 `test_nearest_point_polyhedron`) và đã cài `cvxopt` nhưng vẫn lỗi
- Kết quả AI: đoán `pytest` chạy bằng Python khác (MSYS2) với `pip`, bảo chạy `which python`, `which pytest`
- Kiểm chứng: `which` cho thấy cả hai đều trỏ vào `.venv` → giả thuyết của AI SAI. `python -m pip show cvxopt` xác nhận đã cài trong
  `.venv`; chạy lại `python -m pytest` → 147 passed
- Nguyên nhân (nếu sai): AI đoán trước khi có bằng chứng. Nguyên nhân gốc của lỗi ban đầu chưa xác định chắc: lệnh `pip install -r`
  đầu tiên của Trí bị gõ sai nên chưa cài gì; sau khi cài `cvxopt` và chạy lại `python -m pytest` thì hết lỗi
- Prompt sửa lỗi: Không đoán nguyên nhân: đưa danh sách lệnh chẩn đoán theo thứ tự (which python, python -m pip show cvxopt, python -m pip list), chờ tôi dán output rồi mới kết luận và sửa.
- Kết quả cuối: 147 passed
- Bài học: gỡ lỗi theo thứ tự bằng chứng (`which`, `pip show`) trước khi kết luận; dùng `python -m pytest` để chắc cùng một Python

### [Ch3-07] Soạn bằng chứng AI và áp dụng vào repo: AI chèn nhầm mục Chương 3 vào cuối `PROMPT_LOG.md`
- Người thực hiện / công cụ: Quốc Trí (phamquoctri-vsc) / Claude Sonnet 5.5 – claude.ai
- Template: T3 (gỡ lỗi, Trí phát hiện)
- Mục tiêu: có `prompts.md`, `analysis.md`, mục nhật ký prompt, ví dụ rủi ro R1/R3 và quy tắc mới trong `RULES.md` mục 7
- Prompt: "chỗ ai làm thì m xử lý hết luôn hiểu không"; sau đó "trong các mục trên, còn những phần nào chưa làm, hãy bắt đầu đi"
- Kết quả AI: `prompts.md`, `analysis.md`, `bang_chung_ai.md`, các mục `[Ch3-01]` đến `[Ch3-06]`, hai ví dụ rủi ro, một dòng quy tắc
  `[Ch3-03]`, điền các chỗ trống đã biết trong 9 hồ sơ, và script `apply_ch3_evidence.py` (AI thử hai lần trên repo giả, lần hai
  không nối trùng)
- Kiểm chứng: Trí chạy script → ghi 15 file; `git diff --stat` cho thấy `PROMPT_LOG.md`, `flow/risks.md`, `flow/RULES.md` chỉ thêm
  dòng. Khi Trí dán đoạn đầu của khối mới thì thấy nó nằm dưới tiêu đề `## Phần C` → SAI (sai vị trí, nội dung đúng)
- Nguyên nhân (nếu sai): script chỉ nối vào cuối file; AI mới xem 12 dòng đầu của `PROMPT_LOG.md`, chưa xem cấu trúc các mục nên
  không biết cuối file là Phần C
- Prompt sửa lỗi: xem [Ch3-08]
- Kết quả cuối: được sửa ở [Ch3-08]
- Bài học: trước khi sửa file chung của nhóm phải xem cấu trúc tiêu đề (`grep -n "^## "`); đừng nối mù vào cuối file

### [Ch3-08] Chỉnh nhật ký Chương 3 theo khuôn Chương 2
- Người thực hiện / công cụ: Quốc Trí (phamquoctri-vsc) / Claude Sonnet 5.5 – claude.ai
- Template: T6 (đối chiếu và hoàn thiện)
- Mục tiêu: đưa khối Chương 3 về đúng cấu trúc các phần cần có như các chương trước
- Prompt: "chỉnh sửa chương 3 sao cho tương tự các chương đã làm" (dán khối Chương 3 hiện có và phần `## Chương 2` của `PROMPT_LOG.md`)
- Kết quả AI: viết lại 8 mục theo các trường của Chương 2, thêm [Ch3-07] và [Ch3-08]; script `fix_ch3_promptlog.py` gỡ khối cũ,
  chèn khối mới vào đúng vị trí (trước `## Phần C`) và cập nhật hàng Ch3 của bảng thống kê
- Kiểm chứng: AI chạy script trên bản `PROMPT_LOG.md` giả (hai cấu trúc khác nhau, chạy hai lần) → đạt. Trí kiểm tra trên repo thật
  bằng `grep -n "^## " PROMPT_LOG.md`: thấy ## Chương 3 (dòng X) nằm trước ## Phần C (dòng Y), hàng Ch3 của bảng thống kê đã cập nhật → đạt
- Nguyên nhân (nếu sai): —
- Prompt sửa lỗi: —
- Kết quả cuối: đã comit & push
- Bài học: lấy mục của người đã làm mẫu để đối chiếu cho chương
## Chương 4

> Hai mục dưới đây Khang chép lại ngày 11/12/2026 từ `chapters/ch4_probability/prompts.md`, là phần Thái Tuấn tự ghi
> (commit `aa1b1a7`, 09/12/2026). Thái Tuấn không lưu nguyên văn prompt và không có mục [Ch4-01], nên các ô đó ghi
> "không ghi". Công cụ lấy theo bảng khai báo AI trong `README.md`. Test nói tới ở [Ch4-02] nằm trên máy Thái Tuấn,
> không có trên repo; test Chương 4 hiện có do Anh Hoàng viết thay ([C2-02], PR #29).

### [Ch4-02] AI viết khẳng định sai trong test Bayes ba phân xưởng
- Người thực hiện / công cụ: Thái Tuấn / Claude – Claude Sonnet 5.5
- Template: không ghi
- Mục tiêu: test bài ba phân xưởng với tỷ lệ phế phẩm 1%, 2%, 3%
- Prompt: không ghi
- Kết quả AI: assert `argmax(post) == 0` kèm chú thích tự mâu thuẫn; hậu nghiệm thật là [0,294; 0,353; 0,353], hai
  phân xưởng hòa nhau
- Kiểm chứng: tính tay 0,005/0,017; 0,006/0,017; 0,006/0,017 trước khi chạy → phát hiện hòa → SAI
- Nguyên nhân (nếu sai): AI chọn số liệu "cho nhanh" mà không tính trước đáp án (bỏ bước chốt đáp án trước mã)
- Prompt sửa lỗi: không ghi
- Kết quả cuối: đổi tỷ lệ phế thành 1%, 2%, 4%, hậu nghiệm [5/19, 6/19, 8/19], phân xưởng thứ ba cao nhất, không hòa
- Bài học: tính tay đáp án trước khi viết assert; dữ liệu test phải có đáp án duy nhất

### [Ch4-03] AI gọi sai API `scipy.stats.kstest`
- Người thực hiện / công cụ: Thái Tuấn / Claude – Claude Sonnet 5.5
- Template: không ghi
- Mục tiêu: kiểm định bộ sinh mẫu chuẩn bằng Kolmogorov–Smirnov
- Prompt: không ghi
- Kết quả AI: `stats.kstest(g, "norm", args=(1, 2))` báo TypeError trên máy Thái Tuấn
- Kiểm chứng: chạy thử → SAI
- Nguyên nhân (nếu sai): AI dùng cách truyền tham số "nghe có vẻ đúng" mà không chạy thử
- Prompt sửa lỗi: không ghi
- Kết quả cuối: truyền hàm phân phối đã cố định tham số, `stats.norm(1, 2).cdf`
- Bài học: lỗi thuộc loại bịa hoặc nhầm API; API phải chạy thử trước khi tin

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

> Hai mục dưới đây Khang chép lại ngày 11/12/2026 từ `chapters/ch6_estimation/prompts.md`, là phần Thái Tuấn tự ghi
> (commit `aa1b1a7`). Trong `prompts.md` hai mục chưa có số; số [Ch6-01], [Ch6-02] do Khang đánh khi chép.

### [Ch6-01] AI đặt điều kiện chặn lỗi quá chặt trong `map_bernoulli`
- Người thực hiện / công cụ: Thái Tuấn / Claude – Claude Sonnet 5.5
- Template: không ghi
- Mục tiêu: cài MAP cho xác suất thành công Bernoulli với tiên nghiệm Beta, kèm trường hợp biên
- Prompt: "Cài đặt hàm `map_bernoulli` ước lượng MAP cho tham số xác suất thành công của phân phối Bernoulli với
  phân phối tiên nghiệm Beta, kèm kiểm chứng trường hợp biên."
- Kết quả AI: chặn lỗi khi `m + α <= 1`, nên ca m = 0 thành công trên 7 lần thử với Beta(1, 1) bị từ chối, trong khi
  đáp án đúng là MAP = MLE = 0
- Kiểm chứng: đối chiếu trường hợp biên α = β = 1 (MAP phải trùng MLE) → SAI
- Nguyên nhân (nếu sai): nhầm mode nội điểm với giá trị tại biên khi biện luận miền tham số
- Prompt sửa lỗi: không ghi
- Kết quả cuối: chỉ chặn khi `m + α < 1` hoặc `n − m + β < 1` (đúng như `mlmath/ch6.py` hiện tại); thêm test m = 0,
  α = β = 1
- Bài học: biện luận miền hợp lệ của công thức trước khi đặt điều kiện kiểm tra đầu vào

### [Ch6-02] Prompt OLS bằng phương trình chuẩn
- Người thực hiện / công cụ: Thái Tuấn / Claude – Claude Sonnet 5.5
- Template: T1
- Mục tiêu: cài OLS bằng phương trình chuẩn
- Prompt: "Vai trò: trợ giảng ML. Hãy cài đặt OLS bằng phương trình chuẩn: w = (X^T X)^(-1) X^T y. Chỉ dùng NumPy,
  có type hint, docstring và đề xuất 5 test case."
- Kết quả AI: hàm `ols_normal_equations`
- Kiểm chứng: theo `analysis.md` của Thái Tuấn, khớp `np.linalg.lstsq` và `np.polyfit` tới 1e-8 → ĐÚNG
- Kết quả cuối: đúng ngay lần đầu. Khi đẩy lên, hàm còn gọi `np.linalg.matrix_rank` (cấm theo RULES §4); Anh Hoàng
  thay bằng `rank` của Chương 1 ở PR #29
- Bài học: prompt nêu rõ công thức, giới hạn thư viện và yêu cầu test thì kết quả đúng ngay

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

### [C1-03] Duyệt PR #26, #28, #29; thay hằng số z₀,₉₇₅ của C1 bằng `normal_ppf` Chương 4 (10/12/2026)
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T6 (rà soát) + T1
- Mục tiêu: duyệt các PR đang mở trước khi chốt; nối C1 với Chương 4 sau khi Chương 4, 6 lên `main`
- Prompt (tóm tắt): "duyệt mấy cái này r check lại xem còn phần nào chưa làm" → "Làm và đẩy lên"
- Kết quả AI:
  - Gộp thử #26, #28, #29 vào `main`: 529 passed, không còn dấu xung đột; B.3, B.4, B.6 không có cụm từ cấm.
    Khang duyệt và gộp 3 PR, đóng #25 vì dòng Muse đã nằm trong #28.
  - `integration/pipeline.py`: `Z_975 = normal_ppf(0.975)` thay cho hằng số ghi tay; thêm test
    `test_z975_from_ch4_matches_scipy`. `wald_ci` giữ nguyên vì Chương 6 không có khoảng tin cậy cho hệ số hồi quy.
  - Đối chiếu slide `Math_for_ML_chapter5,6.pdf` tr. 20: KTC đối xứng X̄ ± u·S/√n cùng dạng ước lượng ± phân vị chuẩn
    × sai số chuẩn; slide không có phần thông tin Fisher. Khang còn phải tự xác nhận (GATE 1).
  - Gộp `main` vào nhánh `khang/chot-so`: giữ cả 5 câu hỏi tự đặt Chương 4 (câu của Khang thành câu 5), lấy bản
    `docs/reflection.md` mới của Anh Hoàng và giữ phần phản tư Ch1, C1 thành mục 8.
- Kiểm chứng: `normal_ppf(0.975)` lệch `scipy.stats.norm.ppf(0.975)` 4,4·10⁻¹⁶; `pytest integration` 15 passed;
  toàn repo 530 passed.
- Nguyên nhân (nếu sai): không có lỗi ở phần mã. Khi soát, AI ghi nhận Chương 3, 4, 6 chưa đủ 5 test mỗi hàm theo
  RULES §5; Khang vẫn duyệt để kịp chốt, ghi lại ở đây để phản tư.
- Kết quả cuối: C1 dùng hàm Chương 4; thống kê Ch1 (11/7) và C1 (3/2) cập nhật ở `docs/reflection.md` và Bảng 21.
- Bài học: hằng số tạm chờ chương khác phải có dòng "việc còn lại" trong hồ sơ; nhờ dòng đó lúc soát mới nhớ để thay.

### [C1-04] Chốt sổ: bổ sung test Ch3–Ch6 theo RULES §5, chép nhật ký Ch4, Ch6, câu hỏi phản biện Ch4, Ch5 (11/12/2026)
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T1 (viết test), T3 (gỡ lỗi), T6 (rà soát)
- Mục tiêu: trước khi nộp, bổ sung những phần còn thiếu mà không phải lời riêng của từng người; phần của Anh Hoàng để
  nguyên theo phân công
- Prompt (tóm tắt): "những ai còn thiếu thì bạn làm hết luôn … ngoại trừ Hoàng Anh"; sau đó "nếu mà Thái Tuấn thiếu
  phần nào thì bạn làm bổ sung … phần nào của tôi còn thiếu thì bạn làm cho nốt". AI từ chối viết các mục "Hiểu code",
  phản tư, câu hỏi phản biện dưới tên người khác; các mục đó để chính người làm tự viết.
- Kết quả AI:
  - 4 file `test_ch*_bo_sung.py` (Ch3 47, Ch4 121, Ch5 60, Ch6 142, tổng 370 test), để mọi hàm công khai có ≥ 5 test. Đáp án từ nguồn độc
    lập: tính tay, sai phân trung tâm viết riêng, `scipy.stats`, `scipy.optimize`, numpy, scikit-learn, duyệt hết
    khả năng (cắt thanh). Ch6 có thêm kiểm tra MLE bằng cực đại hóa log-hợp lý với `gradient_descent` của Ch5 như
    yêu cầu trong `phan-cong/Thái Tuấn.md`. Không sửa dòng nào trong `mlmath/`.
  - Chép [Ch4-02], [Ch4-03], [Ch6-01], [Ch6-02] từ `prompts.md` của Thái Tuấn, ghi rõ nguồn; điền hai dòng thống kê.
  - `chapters/ch4_probability/figures/`: histogram bộ sinh mẫu so với mật độ, luật số lớn (sai số giảm theo 1/√n,
    khớp σ·√(2/π)/√n) và xấp xỉ chuẩn của trung bình mẫu; hai việc này có trong danh sách của Thái Tuấn nhưng chưa làm.
  - Đánh dấu lại `phan-cong/Thái Tuấn.md` theo lịch sử commit, ghi rõ ai làm từng việc.
  - `tu_dat_hoi_quy_tuyen_tinh` (Ch3): thay `ch3._det` bằng `sylvester_positive_definite` của Ch2, bỏ dòng TODO.
  - Câu hỏi phản biện của Khang: Ch5 vào PR #14 (3 câu), Ch4 vào PR #29 (3 câu); ghi vào hồ sơ bài liên quan.
- Kiểm chứng: toàn repo 900 passed. Thử phá code bằng 10 lỗi giả trong `mlmath/` (Ch3, Ch4, Ch5, Ch6): bắt được 10/10
  sau khi thêm 1 test.
- Nguyên nhân (nếu sai):
  - Test MLE bằng gradient descent: lần đầu tràn số `exp` khi bước backtracking quá lớn, sau đó không hội tụ vì gần
    nghiệm mức giảm Armijo nhỏ hơn sai số làm tròn của f. Sửa bằng cách chia hàm mục tiêu cho n và đặt `tol = 1e-7`.
  - Test sigmoid đặt `np.errstate(all="raise")` nên bắt cả underflow vô hại của `exp(−1000)`; chỉ cần bắt overflow.
  - Lỗi giả "bước Frank–Wolfe 1/(k + 2)" lọt lần đầu vì thuật toán vẫn hội tụ; thêm test tính tay bước đầu tiên.
- Phát hiện về mã: `nearest_point_polyhedron` (Ch5) với điểm nằm đúng ở góc miền cho khoảng cách 6,9e-4 thay vì 0,
  vì CVXOPT dừng theo sai số hàm mục tiêu cỡ 1e-7. Test ghi rõ ngưỡng 1e-3 và lý do.
- Kết quả cuối: mọi hàm Ch3–Ch6 đủ ≥ 5 test. Bảng 21 trong báo cáo và `docs/reflection.md` cần Anh Hoàng cập nhật
  theo bảng thống kê mới ở đầu file (thêm dòng Ch4, Ch6, sửa dòng C1).
- Bài học: test dùng thuật toán số làm oracle phải tính tới sai số làm tròn của chính hàm mục tiêu; lỗi giả phải đổi
  hành vi đủ để test có ngưỡng phát hiện được.

### [C1-05] Bỏ `np.linalg` khỏi `mlmath/ch5.py`; soạn mục A.9 (tổ chức nhóm) cho báo cáo (11/12/2026)
- Người thực hiện / công cụ: Khang / Claude Code – Claude Opus 5.5
- Template: T1 (sửa mã), T6 (rà soát theo rubric)
- Mục tiêu: hai việc nâng điểm rút ra khi đối chiếu bài với Rubric A5.3 của đề cương: (1) phần tự cài Chương 5 còn gọi
  `np.linalg.solve`, `np.linalg.eigvalsh`, `np.linalg.norm`, trái RULES §4; (2) tiêu chí "chất lượng quy trình" mức 5 đòi
  mô tả phân công, kiểm soát, ra quyết định, xử lý thông tin, phối hợp và giải quyết xung đột, báo cáo chưa có mục này
- Prompt (tóm tắt): "review điểm đi" → AI đối chiếu rubric, đề xuất 5 việc → "Làm cả hai"
- Kết quả AI:
  - `newton`, `lagrange_equality`: giải hệ bằng `inverse_gj` (Ch1); `is_convex_hessian`: trị riêng bằng
    `orthogonal_diagonalize` (Jacobi, Ch2); mọi `np.linalg.norm` thay bằng `norm_2` (Ch2). Lỗi suy biến vẫn báo
    `ValueError` như cũ.
  - Thêm test tĩnh `ast` cấm `np.linalg` trong `ch5.py` kèm test đối chứng, và 2 test so với `np.linalg` (oracle).
  - `docs/bao-cao/phan/a9-to-chuc-nhom.md` (thư mục bản nháp, đã xoá trước khi nộp; bản đầy đủ ở commit `d43e835`): mục A.9 cho Phần A, một bảng 6 khía cạnh kèm bằng chứng trong kho mã và
    2 sự cố có thật (merge 38c8cae, Chương 4, 6 trễ). Anh Hoàng dán vào báo cáo.
  - Cập nhật bảng hàm bàn giao trong `phan-cong/README.md` (mọi hàm đã có trên `main`).
- Kiểm chứng: Chương 5 82 passed; toàn repo 904 passed; test tĩnh mới báo lỗi khi chạy trên bản `ch5.py` cũ (đúng như
  mong đợi) và qua trên bản mới; 9 script trong `chapters/ch5_optimization/bai/` chạy ra kết quả như trước → ĐÚNG
- Kết quả cuối: đúng ngay lần đầu. Câu hỏi phản biện (3) gửi Hồ Bảo ở PR #14 vẫn chờ Hồ Bảo giải thích vì sao lúc đầu
  dùng `np.linalg`
- Bài học: test so giá trị không phát hiện được việc dùng hàm bị cấm; mỗi chương cần test tĩnh như quy tắc [Pilot-01]

### [C2-01] Khôi phục file bị xoá sau merge 38c8cae; kiểm tra lại phản biện Chương 3; điền đầu báo cáo (10/12/2026)
- Người thực hiện / công cụ: Anh Hoàng / Claude (claude.ai) – Claude Opus 5.5, đọc và ghi repo qua kết nối GitHub
- Template: T3 (gỡ lỗi), T6 (kiểm tra)
- Mục tiêu: tìm lý do `README.md`, `PROMPT_LOG.md` biến mất trên `main` và khôi phục; làm các việc còn lại trong
  `phan-cong/Anh Hoàng.md`
- Prompt (nguyên văn): "promt vaf readme có bạn lam mâtts hay xung  dột gì đó ban khôi phục được ko";
  sau đó "bạn làm hết tất cả công việc còn lại trong đó đi", "bạn làm hộ hết đi"
- Kết quả AI:
  - Lần theo lịch sử commit: merge `38c8cae` (Thái Tuấn, 09/12) xoá `README.md`, `PROMPT_LOG.md`,
    `docs/bao-cao/bao-cao-tong-hop.docx`; đưa `flow/pilot.md` (mất 5 câu trả lời GATE 3) và
    `docs/bao-cao/phan/b5-chuong5.md` về bản cũ. Commit cha `aa1b1a7` làm từ bản sao cũ, còn dấu xung đột
  - So bản phía `aa1b1a7` với `main` trước merge (`a207058`): README, PROMPT_LOG và báo cáo Word không có nội dung mới
  - Khôi phục 5 file từ `a207058`, mở PR #27; không động vào `chapters/ch4_probability/spec.md` (chương của Thái Tuấn)
  - Chạy lại kiểm chứng phản biện Chương 3 (issue #22) và điền bìa, bảng phân công, bảng khai báo AI
  - Điền dòng Ch3 và dòng Tổng ở Bảng 15 (C.2.1) theo bảng đầu `PROMPT_LOG.md`; sửa 2 câu đã lỗi thời ở Kết luận;
    viết lại `docs/reflection.md` (bản cũ còn ghi 129 test, 20 prompt) từ mục C.2 và `PROMPT_LOG.md`, xuất lại
    `docs/reflection.pdf`
- Kiểm chứng:
  - PR #27 đổi đúng 5 file, +672/−7 dòng, khớp phần bị mất trong `38c8cae`
  - `pytest` trên nhánh khôi phục: 420 passed, 1 failed (`test_nearest_point_polyhedron`: máy chạy thiếu `cvxopt`,
    lỗi môi trường); Chương 3: 57 passed
  - Thử phá code: đổi mẫu số sai phân tiến từ δ thành 2δ → `test_forward_value` bắt được (issue #22 mục 2)
  - Họ, MSSV và công cụ AI của Quốc Trí lấy từ `README.md` do Quốc Trí tự điền → ĐÚNG
  - Bảng 15: cộng lại các dòng Pilot, Ch1, Ch2, Ch3, Ch5, C1 → 32 prompt, 16 đúng ngay lần đầu, 20 lỗi
- Nguyên nhân (nếu sai): —
- Kết quả cuối: PR #27 (khôi phục) và PR cập nhật báo cáo; các ô còn thiếu (MSSV, công cụ AI của Thái Tuấn, số nhóm,
  tỷ lệ tham gia) để trống chờ nhóm
- Bài học: _(Anh Hoàng tự điền)_

### [C2-02] Làm thay phần việc Chương 3, 4, 6 chưa xong (10/12/2026)
- Người thực hiện / công cụ: Anh Hoàng / Claude (claude.ai) – Claude Opus 5.5, đọc và ghi repo qua kết nối GitHub
- Template: T1 (viết test), T3 (gỡ lỗi), T6 (kiểm tra)
- Mục tiêu: làm thay các phần được giao cho Quốc Trí (sửa PR #26, viết B.3) và Thái Tuấn (test Ch4, Ch6) khi hai bạn
  chưa làm; phân công gốc giữ nguyên, tỷ lệ tham gia nhóm chốt ở tuần 7
- Prompt (nguyên văn): "mấy bạn đó không làm bạn hộ trợ làm hết đi"; chọn ghi đúng người làm là Anh Hoàng
- Kết quả AI:
  - PR #26: merge `main`, giữ `PROMPT_LOG.md` của `main` (bản của nhánh còn dấu xung đột và 3 dòng thống kê lặp),
    bỏ file `t_*.py` (output `git log` lưu nhầm)
  - B.3 trong báo cáo: viết từ `spec.md`, `analysis.md`, `prompts.md`, 9 hồ sơ bài và 57 test của Chương 3;
    thêm Bảng 13, Bảng 14, Hình 3; dời số bảng, hình phía sau
  - Phát hiện `mlmath/ch4.py`, `ch6.py` import `mlmath._compat` không có trên kho nên không import được; đổi sang
    import `cholesky` (Ch2), `inverse_gj`, `rank` (Ch1); thay `np.linalg.*` trong `ch6.py` bằng hàm tự cài
  - Viết `test_ch4.py` (58 test), `test_ch6.py` (29 test), viết lại `ch4/spec.md`, cập nhật `ch6/spec.md` (PR #29)
- Kiểm chứng:
  - `pytest` toàn repo trên nhánh PR #29: 507 passed, 1 failed do máy chạy thiếu `cvxopt` (lỗi môi trường)
  - Thử phá code Ch4, Ch6: 8/8 lỗi giả bị bắt; lần đầu một lỗi giả "sống" vì phép thay chuỗi trúng docstring thay vì
    mã, sửa lại thì bị bắt
  - B.3: xuất PDF bằng LibreOffice, xem lại trang 20–22 (bảng, hình, đoạn mã hiển thị đúng)
- Nguyên nhân (nếu sai): —
- Kết quả cuối: PR #26 sạch, B.3 trong PR #28, test Ch4/Ch6 trong PR #29. Hồ sơ bài và B.4, B.6 chờ slide bài giảng
- Bài học: _(Anh Hoàng tự điền)_

### [C2-03] Hồ sơ bài Chương 4, 6; viết B.4, B.6; đối chiếu slide Chương 3 (10/12/2026)
- Người thực hiện / công cụ: Anh Hoàng / Claude (claude.ai) – Claude Opus 5.5, đọc và ghi repo qua kết nối GitHub
- Template: T0, T0b (hồ sơ bài), T1 (test), T6 (kiểm tra)
- Mục tiêu: làm tiếp phần của Thái Tuấn (hồ sơ bài Ch4, Ch6, mục B.4, B.6) và điền cột đối chiếu slide trong hồ sơ Ch3
  của Quốc Trí, sau khi có slide bài giảng
- Prompt (nguyên văn): đính kèm `Math_for_ML_chapter1_2.pdf`, `Math_for_ML_chapter3_4.pdf`, `Math_for_ML_chapter5_6.pdf`
  để làm tiếp hồ sơ bài, B.4, B.6 và cột đối chiếu slide Chương 3
- Kết quả AI:
  - 10 hồ sơ Ch4 (8 đề mẫu, 2 tự đặt) và 9 hồ sơ Ch6 (7 đề mẫu/bài tập, 2 tự đặt) kèm script; `test_ch4_bai.py`,
    `test_ch6_bai.py`; thêm 2 test vào `test_ch4.py`; bổ sung câu hỏi tự đặt 3, 4 vào `selfstudy.md` (PR #29)
  - B.4, B.6 trong báo cáo: Bảng 15, 16, 18, 19; Hình 5 (độ phủ khoảng tin cậy, 10 000 lần lặp mỗi điểm), Hình 6 (MAP
    tiến về MLE); dời số bảng, hình phía sau (PR #28)
  - Cột đối chiếu slide của 9 hồ sơ Ch3 (nhánh PR #26)
- Kiểm chứng:
  - Ch4: 70 test pass; Ch6: 38 test pass; toàn repo trên nhánh PR #29: 526 passed, 1 failed do máy chạy thiếu `cvxopt`
  - Thử phá code: 5/5 lỗi giả trong `ch4.py` và 5/5 lỗi giả trong `ch6.py` bị test bắt
  - Báo cáo: xuất PDF bằng LibreOffice, xem lại các trang B.4, B.6 (bảng, hình, đoạn mã hiển thị đúng)
- Nguyên nhân (nếu sai):
  - AI ghi lời giải slide Vd 16 (Ch4) câu a–d là “Đúng” khi chưa đối chiếu từng số; slide ghi se(Y) = 24,3311 trong khi
    các bước trên slide cho √1,6 ≈ 1,2649. Phát hiện khi viết B.4.2; đã tách dòng đối chiếu và thêm kiểm tra vào test
  - Lần ghi báo cáo đầu, AI lỡ ghi đè câu hỏi tự đặt 1 (Hồ Bảo) trong mục tóm lược tự học; phát hiện khi rút gọn, đã đưa lại
- Phát hiện về slide: ∇det X ghi (det X)·X⁻¹ và = 0 khi det X = 0 (tr. 13–14); kiểm bằng số đúng là det X·X⁻ᵀ và
  khác 0 khi X có hạng n − 1. Vd 16 câu b như trên
- Kết quả cuối: hồ sơ, test Ch4/Ch6 ở PR #29; B.4, B.6 ở PR #28; đối chiếu Ch3 ở PR #26. Mục “Hiểu code” (GATE 3) và
  phản tư trong các hồ sơ để trống cho người làm tự viết
- Bài học: _(Anh Hoàng tự điền)_
