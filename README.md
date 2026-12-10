# Bài tập lớn: Lập trình Phương pháp toán cho Máy học bằng Python với Vibe Coding

Học phần: Phương pháp toán cho Máy học · Nhóm: **__** · Link Git: https://github.com/nguyen-thekhang/bai-tap-lon-pp-toan-ml

## 1. Thành viên và tỷ lệ tham gia

| Họ tên | MSSV | GitHub | Phụ trách chính | Tỷ lệ tham gia (%) |
|---|---|---|---|---|
| NGUYỄN THẾ KHANG|068207001032 | `nguyen-thekhang` | Phần A, Chương 1, Phần C1 | |
| Đào Phúc Anh Hoàng |056207001229 | `anhhoang1212` | Chương 2, Phần C2, báo cáo PDF | |
| Phạm Quốc Trí |075207020369 | `phamquoctri-vsc` | Chương 3, hỗ trợ C1, video | |
|  Từ Thái Tuấn |051206003850| `tuantt3850-cell` | Chương 4, Chương 6 | |
| Hồ Gia Bảo |079206027143 | `baoho545-debug` | Chương 5, pilot lần 2 | |
| **Tổng** | | | | **100%** |

> Điểm cá nhân = điểm nhóm × tỷ lệ tham gia. Chi tiết phân công và lịch: [phan-cong/](phan-cong/README.md).

## 2. Khai báo công cụ AI (bắt buộc)

| Công cụ | Phiên bản / model | Dùng cho việc gì | Người dùng |
|---|---|---|---|
| Claude Code | Claude Opus 5.5 | Dựng khung repo Phần A, pilot `matmul`, Chương 1, Phần C.1, mẫu báo cáo | Khang |
| Claude (claude.ai) | Claude Sonnet 5.5 và Claude Opus 5.5 | Spec, test, mã, kiểm tra lỗi giả Chương 2 | Anh Hoàng |
| Claude Code | Claude Opus 5.5 | Gỡ xung đột mã Chương 2; hoàn thiện mục B.2, bìa và các bảng đầu báo cáo | Anh Hoàng |
| ChatGPT | GPT-6 | Rà soát hồ sơ Chương 2 theo yêu cầu mới (01/12/2026) | Anh Hoàng |
| Claude (claude.ai) | Claude Opus 5.5 | Khôi phục 5 file bị xoá sau lần merge 38c8cae; phản biện và sửa PR Chương 3; điền đầu báo cáo, cập nhật C.2 và reflection.md; viết B.3; sửa lỗi import, viết test, hồ sơ bài Chương 4, 6 và mục B.4, B.6; đối chiếu slide Chương 3 | Anh Hoàng |
| Claude | Claude Sonnet 5.5 | Mã, test, hồ sơ bài Chương 3 | Quốc Trí |
| Muse | Muse Spark | Chạy thử quy trình lần 2 với bài vận tải VD1; lập spec, hồ sơ từng bài, mã và kiểm thử Chương 5; phân tích lỗi AI và hoàn thiện báo cáo B.5. | Hồ Bảo |
| Claude | Claude Sonnet 5.5 | Chương 4, Chương 6 | Thái Tuấn |

Toàn bộ prompt nằm trong [PROMPT_LOG.md](PROMPT_LOG.md).

## 3. Cài đặt và chạy test (một lệnh)

```bash
python -m venv .venv
# Windows (Git Bash):  source .venv/Scripts/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS/Linux:          source .venv/bin/activate
pip install -r requirements.txt
pytest
```

`pytest` tự tìm mọi test trong `chapters/*/tests/` và `integration/` (cấu hình trong `pyproject.toml`).
Bỏ qua test chậm: `pytest -m "not slow"`.

## 4. Cấu trúc kho mã

```
.
├── README.md, requirements.txt, pyproject.toml
├── CLAUDE.md                 # trỏ tới flow/RULES.md cho Claude Code
├── PROMPT_LOG.md             # Nhật ký prompt đầy đủ (bắt buộc)
├── flow/                     # PHẦN A
│   ├── flow.mmd, flow.md     # A1 – sơ đồ + giải thích + cổng chất lượng
│   ├── RULES.md              # A2 – bộ quy tắc cho AI
│   ├── prompt_templates.md   # A3 – mẫu prompt
│   ├── checklist.md          # A4 – Definition of Done
│   ├── spec_template.md      # mẫu spec.md dùng cho mọi hàm
│   ├── risks.md              # A6 – danh mục rủi ro
│   ├── pilot.md              # A7 – nhật ký chạy thử flow
│   └── pilot_mutation_check.py  # kiểm tra sức mạnh bộ test bằng lỗi giả
├── mlmath/                   # Thư viện chung: mã nguồn của mọi chương (ch1.py … ch6.py)
├── chapters/
│   └── chN_xxx/              # spec.md, tests/, prompts.md, analysis.md (ch4 có thêm selfstudy.md)
├── integration/              # PHẦN C1 – mini-pipeline
├── notebooks/                # Thử nghiệm, vẽ hình
└── docs/                     # bao-cao/ (mẫu Word, báo cáo PDF nộp), reflection (Phần C2)
```

**Vì sao mã nguồn để trong `mlmath/` chứ không phải `chapters/chN/src/`?** Các chương dùng lại hàm của nhau
(gradient Chương 3 → gradient descent Chương 5; Cholesky Chương 2 → sinh mẫu chuẩn nhiều chiều Chương 4).
Gom vào một package giúp `from mlmath.ch3 import numerical_gradient` dùng được ở mọi nơi. Thư mục
`chapters/chN/` giữ phần “hồ sơ” của chương: spec, test, prompt, phân tích.

## 5. Quy ước làm việc

- Làm theo flow trong [flow/flow.md](flow/flow.md): **đề bài → AI phân tích bài toán → AI phân tích hướng giải → code → hiểu code → chạy ra kết quả → test → phản tư**.
- Mỗi bài toán có một hồ sơ theo [flow/bai_toan_template.md](flow/bai_toan_template.md); mỗi hàm đạt [Definition of Done](flow/checklist.md) mới được coi là xong.
- Commit nhỏ, thông điệp theo mẫu `chN: <động từ> <nội dung>`, ví dụ:
  - `ch1: add analysis and solution plan for bai nghich_dao_gj (PROMPT_LOG Ch1-01, Ch1-02)`
  - `ch1: add spec for inverse_gj`
  - `ch1: implement inverse_gj with partial pivoting`
  - `ch1: add tests for inverse_gj (oracle np.linalg.inv)`
  - `ch1: fix sign error when swapping rows (see PROMPT_LOG Ch1-04)`
- Mỗi lần dùng AI → ghi một mục vào `PROMPT_LOG.md` theo mẫu có sẵn.

## 6. Tiến độ

Cập nhật ngày 11/12/2026. Toàn repo: 904 test qua (`main` sau PR #32; dọn repo trước khi nộp ở nhánh `khang/don-truoc-nop`).

| Tuần | Nội dung | Trạng thái |
|---|---|---|
| 1 | Phần A: flow, rules, template, pilot | xong (PR #1, #6, #20); `flow/` chốt bản cuối 11/12 |
| 2 | Chương 1, 2 | Chương 1 xong (PR #8, #9, #11). Chương 2 xong (PR #2, #3, #12, #18, #19) |
| 3 | Chương 3 | mã, 9 hồ sơ, bằng chứng AI (PR #5, #26); 104 test sau khi Khang bổ sung; Trí còn mục "Hiểu code" trong 9 hồ sơ, phản biện Chương 1, video demo |
| 4 | Chương 4 (tự học + lập trình) | mã của Tuấn; 10 hồ sơ bài do Anh Hoàng làm thay (PR #29); 191 test; hình histogram và luật số lớn (Khang bổ sung); `selfstudy.md` 5 câu hỏi. Tuấn còn mục "Hiểu code", phản tư trong hồ sơ và trả lời phản biện ở PR #29 |
| 5 | Chương 5 | xong (PR #4, #14, #17); 82 test sau khi Khang bổ sung; phần tự cài không còn `np.linalg` (11/12); Hồ Bảo còn trả lời 3 câu phản biện ở PR #14 |
| 6 | Chương 6 | mã của Tuấn; 9 hồ sơ bài do Anh Hoàng làm thay (PR #29); 180 test, có kiểm tra MLE bằng `gradient_descent` Ch5. Tuấn còn mục "Hiểu code", phản tư; Hồ Bảo chưa phản biện |
| 7 | Phần C: tích hợp, phản tư, báo cáo | C1 xong (PR #6, #30). Báo cáo đủ Mở đầu, Phần A, B.1–B.6, C.1, C.2, Kết luận; còn Bảng 21 (dòng Ch4, Ch6, C1 theo `PROMPT_LOG.md`), phụ lục 2–4, logo, số nhóm, họ của Tuấn trên bìa, link video, tỷ lệ tham gia |
| 8 | Nộp bài, vấn đáp | đã dọn repo (xoá hướng dẫn nội bộ và bản nháp báo cáo, 11/12); còn báo cáo PDF, số nhóm, tỷ lệ tham gia, mời giảng viên vào repo, ôn vấn đáp |
