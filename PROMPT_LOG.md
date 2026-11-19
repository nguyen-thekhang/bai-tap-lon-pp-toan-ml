# PROMPT_LOG – Nhật ký prompt đầy đủ

> Bắt buộc. Thiếu thì bị trừ 30% điểm chương. Mỗi lần dùng AI thì thêm một mục, **kể cả khi AI trả lời sai**
> (những mục này có giá trị nhất cho báo cáo phản tư).
> Mã mục: `[ChN-xx]` hoặc `[Pilot-xx]`. Template prompt: xem `flow/prompt_templates.md`.

## Thống kê (cập nhật dần, dùng cho Phần C2)

| Chương | Số prompt | Đúng ngay lần đầu | Lỗi toán | Lỗi số học | Lỗi API | Lỗi khác |
|---|---|---|---|---|---|---|
| Pilot | 1 | 1 | 0 | 0 | 0 | 2 (công cụ, xem flow/pilot.md) |
| Ch1 | | | | | | |
| Ch2 | 1 | 0 | 1 | 0 | 0 | 2 (spec–mã lệch; công cụ) |
| Ch3 | | | | | | |
| Ch4 | | | | | | |
| Ch5 | 1 | 1 | 0 | 0 | 0 | 0 |
| Ch6 | | | | | | |

---

## Mẫu một mục (copy khi thêm mới)

```markdown
### [ChN-xx] <tiêu đề ngắn>
- Người thực hiện / công cụ: <tên> / <công cụ + phiên bản>
- Template: T1 | T2 | T3 | T4 | T5 | T6 | T7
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

## Chương 1

## Chương 2

### [Ch2-01] Sinh spec, test, mã và hồ sơ Chương 2 (phần của Anh Hoàng)
- Người thực hiện / công cụ: (điền tên) / Claude Sonnet 5.5 – claude.ai (không phải Claude Code)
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
- Người thực hiện / công cụ: (điền tên) / Claude Sonnet 5.5 – claude.ai
- Template: T3 (gỡ lỗi, AI tự phát hiện)
- Mục tiêu: test `P⁻¹AP` với A = diag(2, 3), P = [[1,1],[0,1]]
- Prompt: — (không có prompt riêng; AI tự kiểm lại khi viết hàm)
- Kết quả AI: kỳ vọng ban đầu `[[2, 1],[0, 3]]`
- Kiểm chứng: tính lại tay A·(1,1) = (2,3) = −1·(1,0) + 3·(1,1) ⇒ đáp án đúng `[[2, −1],[0, 3]]` → SAI (ở test, không ở mã)
- Nguyên nhân (nếu sai): sai dấu khi tính tay
- Prompt sửa lỗi: —
- Kết quả cuối: test được sửa trước lần chạy đầu
- Bài học: đáp án “tính tay” do AI viết phải được người kiểm lại; luôn có thêm oracle độc lập (trace, `solve`).

### [Ch2-03] Thử hỏi AI KHÔNG nêu quy ước P(B→S) (kiểm tra rủi ro nhầm chiều)
- Người thực hiện / công cụ: Anh Hoàng / Claude Sonnet 5.5 – claude.ai
- Template: T6 (kiểm chứng bằng oracle độc lập)
- Mục tiêu: xem AI có tự nhầm chiều ma trận đổi cơ sở không khi spec §0 **không** được nhắc đến
- Prompt: `Cho hai cơ sở B, S của R⁴. Ma trận đổi cơ sở P(B→S) là gì? Viết công thức và tính với
  B = [[1,0,0,1],[0,1,0,1],[0,0,1,1],[1,1,1,0]], S = [[1,1,0,0],[0,1,1,0],[0,0,1,1],[0,0,0,1]].`
- Kết quả AI: AI tự chọn quy ước **cột là tọa độ các vector B theo cơ sở S** và tính được ma trận
  C = [[1,0,1],[1,1,0],[0,1,1]], cùng tọa độ [u]_B = (0.5, 2.5, 1.5). Kiểm tra C @ [u]_B = (2,3,4) cho kết quả đúng.
- Kiểm chứng: tính tay + `np.linalg.solve` → `[u]_B − P·[u]_S = 0`; `(B⁻¹S)⁻¹ = S⁻¹B` → ĐÚNG
- Đối chiếu với spec: Theo quy ước tại `spec.md` §0, **P(B→S) = B*⁻¹S* = C⁻¹**, không phải C. Vì vậy, AI tính đúng ma trận cơ sở và tọa độ nhưng **chưa thống nhất tên gọi, chiều chuyển cơ sở** với quy ước của dự án.
- Nguyên nhân (nếu sai): — (lần này AI đúng về số học nhưng chưa đúng về quy ước)
- Bài học: **quy ước §0 là yếu tố then chốt**. Khi có quy ước rõ ràng AI không nhầm chiều; khi không nêu thì rủi ro
  cao (sách tiếng Anh gọi P theo chiều ngược). Ghi nhận này khẳng định Ch2-01: chốt quy ước trước khi viết mã.
  Lỗi giả M07 (đảo chiều) bị 8 test bắt — bộ test là lá chắn cuối.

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

## Chương 6

## Phần C
