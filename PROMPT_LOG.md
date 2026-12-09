# PROMPT_LOG – Nhật ký prompt đầy đủ

> Bắt buộc. Thiếu thì bị trừ 30% điểm chương. Mỗi lần dùng AI thì thêm một mục, **kể cả khi AI trả lời sai**
> (những mục này có giá trị nhất cho báo cáo phản tư).
> Mã mục: `[ChN-xx]` hoặc `[Pilot-xx]`. Template prompt: xem `flow/prompt_templates.md`.

## Thống kê (cập nhật dần, dùng cho Phần C2)

| Chương | Số prompt | Đúng ngay lần đầu | Lỗi toán | Lỗi số học | Lỗi API | Lỗi khác |
|---|---|---|---|---|---|---|
| Pilot | 1 | 1 | 0 | 0 | 0 | 2 (công cụ, xem flow/pilot.md) |
| Ch1 | | | | | | |
| Ch2 | 4 | 1 | 1 | 1 | 0 | 2 (spec–mã lệch; môi trường kiểm thử) |
| Ch3 | 8 | 5 | 0 | 0 | 0 | 4 (grad_det vi phạm RULES §4; tên hàm Taylor lệch khung; chẩn đoán sai lỗi cvxopt; chèn nhầm mục vào Phần C) |
| Ch4 | | | | | | |
| Ch5 | 1 | 1 | 0 | 0 | 0 | 0 |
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
- Prompt sửa lỗi: —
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
- Prompt sửa lỗi: —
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

## Chương 6

## Phần C

