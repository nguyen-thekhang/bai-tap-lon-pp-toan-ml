"""Chỉnh khối Chương 3 trong PROMPT_LOG.md. Chạy ở THƯ MỤC GỐC repo: python ch3_promptlog.py
Gỡ khối cũ (nếu có), chèn khối mới đúng vị trí, cập nhật hàng Ch3 trong bảng thống kê. An toàn khi chạy lại."""
import os, re, sys

NEW = r'''## Chương 3

### [Ch3-01] Khởi động Chương 3: spec, prompt mẫu, hàm gradient số
- Người thực hiện / công cụ: Quốc Trí (phamquoctri-vsc) / Claude Sonnet 5.5 
- Template: T1
- Mục tiêu: bắt đầu `numerical_gradient`, `numerical_jacobian`, `numerical_hessian` và test theo file công việc của Trí
- Prompt: "hãy giúp tôi bắt đầu dự án này kèm theo sự giải thích" (kèm đề bài tập lớn và file công việc của Trí)
- Kết quả AI: spec nháp (oracle gồm xᵀAx với A không đối xứng), prompt mẫu, mã 3 hàm, 9 test; giải thích O(δ²) bằng khai triển Taylor
  và hình chữ V của sai số theo δ
- Kiểm chứng: AI chạy thử trong sandbox (không có `pytest`, dùng bộ chạy test tối giản chỉ để thử); Trí chạy test thật trên máy
  ở [Ch3-02] → pass → ĐÚNG về toán
- Nguyên nhân (nếu sai): không có lỗi toán. Lúc này AI chưa thấy `RULES.md`, `spec_template.md`, khung `ch3.py` của nhóm
- Prompt sửa lỗi: —
- Kết quả cuối: dùng làm nền cho các mục sau
- Bài học: đưa quy tắc của nhóm cho AI ngay từ đầu phiên

### [Ch3-02] Sinh cả code, test, script và tài liệu Chương 3 trong một phiên
- Người thực hiện / công cụ: AI / Claude Sonnet 5.5
- Template: T1
- Mục tiêu: có đủ phần "cài đặt bắt buộc" của Chương 3
- Prompt: "Hãy tiếp tục thực hiện theo đề bài, sau đó đưa ra kết quả cuối cùng của chương 3, bao gồm các file code, test, script và tài liệu" (kèm spec nháp, prompt mẫu, 9 test
- Kết quả AI: `ch3.py` (gradient/Jacobian/Hessian số, bảng 10 hàm, loss hồi quy và logistic, Taylor), 31 test, 2 script vẽ hình,
  `spec.md`, `analysis.md`, `prompts.md` (nháp)
- Kiểm chứng: AI chạy thử 31 test đạt; Taylor có độ dốc log-log 2.01 và 3.00; sai phân trung tâm nhỏ nhất 4.7e-12 tại δ ≈ 5.6e-6.
  Trí chạy `python -m pytest chapters/ch3_matrix_calculus -v` → 31 passed → ĐÚNG về toán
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
- Người thực hiện / công cụ: Quốc Trí (phamquoctri-vsc) / Claude Sonnet 5.5 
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
- Prompt: Trí dán kết quả `pytest` báo `ModuleNotFoundError: No module named 'cvxopt'` (test Ch5 `test_nearest_point_polyhedron`) và nói đã
  cài `cvxopt` nhưng vẫn lỗi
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
- Prompt: "Nhờ AI quét giúp những phần còn thiếu"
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
- Mục tiêu: đưa khối Chương 3 về đúng chỗ và đúng khuôn như Chương 2 của Anh Hoàng
- Prompt: "chỉnh sửa chương 3 cho tương tự như chương 2" (dán khối Chương 3 hiện có và phần `## Chương 2` của `PROMPT_LOG.md`)
- Kết quả AI: viết lại 8 mục theo các trường của Chương 2, thêm [Ch3-07] và [Ch3-08]; script `fix_ch3_promptlog.py` gỡ khối cũ,
chèn khối mới vào đúng vị trí (trước `## Phần C`) và cập nhật hàng Ch3 của bảng thống kê
- Kiểm chứng: AI chạy script trên bản `PROMPT_LOG.md` giả (hai cấu trúc khác nhau, chạy hai lần) → đạt. Trí kiểm tra trên repo thật
bằng `grep -n "^## " PROMPT_LOG.md`: (Trí điền kết quả)
- Nguyên nhân (nếu sai): —
- Prompt sửa lỗi: —
- Kết quả cuối: (Trí điền sau khi chạy)
- Bài học: Kiểm tra lại kết quả để tránh được nhiều rủi ro nhất

'''
ROW = "| Ch3 | 8 | 5 | 0 | 0 | 0 | 4 (grad_det vi phạm RULES §4; tên hàm Taylor lệch khung; chẩn đoán sai lỗi cvxopt; chèn nhầm mục vào Phần C) |"
START = "<!-- ===== Chương 3 – Quốc Trí"
END_MARK = "dùng `python -m pytest` để chắc cùng một Python."

p = "PROMPT_LOG.md"
if not os.path.exists(p):
    sys.exit("Hãy chạy ở thư mục gốc repo (có PROMPT_LOG.md).")
t = open(p, encoding="utf-8").read()
if "### [Ch3-08]" in t:
    print("Khối Chương 3 mới đã có sẵn, bỏ qua."); sys.exit(0)

# 1. gỡ khối cũ do apply_ch3_evidence.py nối vào (nếu còn)
i = t.find(START)
if i != -1:
    j = t.find(END_MARK, i)
    if j == -1:
        sys.exit("Không tìm thấy cuối khối cũ; không sửa gì. Gửi mình đoạn quanh [Ch3-06].")
    j = t.find("\n", j)
    j = len(t) if j == -1 else j + 1
    t = t[:i].rstrip("\n") + "\n\n" + t[j:].lstrip("\n")
    print("đã gỡ khối Chương 3 cũ")

body = NEW.split("\n", 2)[2]          # bỏ dòng "## Chương 3" và dòng trống
# 2. chèn khối mới
m = re.search(r"^## Chương 3\b.*$", t, re.M)
if m:                                   # nhóm đã có sẵn tiêu đề Chương 3
    k = m.end()
    t = t[:k] + "\n\n" + body.rstrip("\n") + "\n" + t[k:]
    print("đã chèn vào dưới tiêu đề Chương 3 có sẵn")
else:
    m = re.search(r"^## (Chương 4\b|Phần C\b).*$", t, re.M)
    if m:
        k = m.start()
        t = t[:k].rstrip("\n") + "\n\n" + NEW.rstrip("\n") + "\n\n" + t[k:]
        print("đã chèn khối Chương 3 trước:", m.group(0).strip())
    else:
        t = t.rstrip("\n") + "\n\n" + NEW
        print("không thấy Chương 4/Phần C, đã chèn ở cuối file")

# 3. hàng thống kê
if re.search(r"^\| Ch3 \|.*$", t, re.M):
    t = re.sub(r"^\| Ch3 \|.*$", lambda _: ROW, t, count=1, flags=re.M)
    print("đã cập nhật hàng Ch3 trong bảng thống kê")
else:
    print("KHÔNG thấy hàng '| Ch3 |' trong bảng thống kê; hãy tự thêm dòng sau:\n" + ROW)

open(p, "w", encoding="utf-8", newline="\n").write(t)

# 4. cập nhật bang_chung_ai.md (số mục log)
b = os.path.join("chapters", "ch3_matrix_calculus", "bang_chung_ai.md")
if os.path.exists(b):
    s = open(b, encoding="utf-8").read().replace("`[Ch3-01]` đến `[Ch3-06]`", "`[Ch3-01]` đến `[Ch3-08]`")
    open(b, "w", encoding="utf-8", newline="\n").write(s)
print("Xong. Kiểm tra: grep -n \"^## \" PROMPT_LOG.md")
