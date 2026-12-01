# 05. Pull Request và phản biện

> ⚠ Nội bộ – xoá trước khi nộp.

Pull Request (PR) là cách duy nhất đưa mã vào `main`. PR cũng là nơi diễn ra **GATE 3** (người khác hiểu được mã),
và các câu hỏi trong PR là bằng chứng nhóm thực sự phản biện chéo.

## 1. Ai phản biện cho ai

| Việc | Người viết | Người phản biện | Username để gán reviewer |
|---|---|---|---|
| Chương 1 | Khang | Quốc Trí | `phamquoctri-vsc` |
| Chương 2 | Anh Hoàng | Thái Tuấn | `tuantt3850-cell` |
| Chương 3 | Quốc Trí | Anh Hoàng | `sklshiro12345-create` |
| Chương 4 | Thái Tuấn | Khang | `nguyen-thekhang` |
| Chương 5 | `baoho545-debug` | Khang | `nguyen-thekhang` |
| Chương 6 | Thái Tuấn | `baoho545-debug` | `baoho545-debug` |
| Phần C, tài liệu chung | bất kỳ | bất kỳ thành viên nào khác người viết | |

Nguồn: [phan-cong/README.md](../phan-cong/README.md). Hai bảng phải khớp nhau, đổi một bên thì sửa bên kia.

## 2. Khi nào mở PR

- Khi **một bài toán** (hồ sơ + hàm + script + test) hoặc một phần hồ sơ chương đã qua bước 1–9 ở [file 03](03-giai-mot-bai-toan-tu-a-den-z.md).
  GATE 3 sẽ hoàn tất trong lúc review.
- Muốn hỏi ý kiến sớm khi chưa xong: mở **bản nháp** bằng `gh pr create --draft`. Xong thì `gh pr ready`.
- PR nhỏ được duyệt nhanh. Một PR không nên vượt quá ~400 dòng thay đổi, chưa tính file test.

## 3. Mở PR

**Trước khi mở:**

```bash
pytest                          # toàn bộ phải xanh
git fetch origin && git merge origin/main   # lấy main mới nhất, xử lý conflict nếu có (file 02 mục 5)
pytest                          # chạy lại sau khi merge
git push
```

**Cách 1: dòng lệnh**

```bash
gh pr create --base main --reviewer sklshiro12345-create
```

`gh` hỏi tiêu đề, rồi mở trình soạn thảo cho phần mô tả. Mô tả có sẵn khung từ `.github/pull_request_template.md`.

**Cách 2: trang web**

1. Sau `git push`, mở repo trên GitHub, bấm nút vàng **Compare & pull request**.
2. Kiểm tra: `base: main` ← `compare: <nhánh của bạn>`.
3. Phần mô tả đã có sẵn khung. Điền đủ.
4. Cột bên phải: **Reviewers** → chọn người phản biện theo bảng mục 1.
5. Bấm **Create pull request**.

**Tiêu đề PR** theo mẫu commit: `ch1: inverse_gj (Gauss–Jordan, pivot từng phần)`.

## 4. Người viết PR chuẩn bị gì

- [ ] Điền đủ khung mô tả: việc gì, mục `PROMPT_LOG` liên quan, kết quả `pytest`, tick Definition of Done
- [ ] Lịch sử commit thể hiện đúng thứ tự phân tích → hướng giải → code → test (`git log --oneline main..HEAD`)
- [ ] Hẹn người phản biện 10–15 phút (gặp trực tiếp hoặc gọi video) để giải thích mã. Đây là GATE 3

## 5. Người phản biện làm gì

### 5a. Lấy PR về máy và chạy

```bash
gh pr list                       # xem danh sách PR, ví dụ PR số 7
gh pr checkout 7                 # tải nhánh của PR về và chuyển sang nó
pytest                           # TOÀN BỘ phải xanh trên máy bạn
git log --oneline main..HEAD     # hồ sơ phân tích + hướng giải có đứng TRƯỚC commit code không?
git diff main...HEAD --stat      # PR đổi những file nào
```

Không có `gh`: `git fetch origin` rồi `git switch <tên nhánh của PR>`.

### 5b. Đọc theo thứ tự phân tích → hướng giải → code → test

**Phân tích và hướng giải** (hồ sơ `chapters/chN/bai/<ten_bai>.md`)
- [ ] Có phần AI phân tích (T0) và nhận xét của nhóm, đối chiếu với slide?
- [ ] Hướng giải (T0b) hợp lý, không dùng hàm bị cấm, có đáp án đối chiếu chốt trước khi có code?

**Spec**
- [ ] Đủ công thức, shape, Raises, ≥ 2 trường hợp biên, oracle?

**Test**
- [ ] Có test tính tay, test oracle thư viện, test tính chất, ≥ 2 test biên?
- [ ] Đáp án kỳ vọng đến từ nguồn **độc lập**, không dùng chính hàm đang test?
- [ ] Có test `ast` cấm hàm bị cấm?
- [ ] Ngẫu nhiên có seed, so sánh số thực có `atol`/`rtol`?
- [ ] *(Nên làm)* Thử phá một dòng trong mã: có test nào đỏ không?

**Mã**
- [ ] Bám công thức, tên biến theo ký hiệu toán, type hint, docstring đủ
- [ ] Không sửa input, so sánh số thực bằng ngưỡng, đầu vào sai thì `raise ValueError`

**Hồ sơ**
- [ ] Có mục `PROMPT_LOG.md` tương ứng, ghi đủ, có bằng chứng kiểm chứng

### 5c. GATE 3: nghe giải thích và hỏi

- Nghe người viết giải thích, **hỏi ít nhất 1 câu**, rồi **tự giải thích lại** hàm chính cho người viết nghe.
- Ghi câu hỏi và câu trả lời vào phần “Dành cho người phản biện” trong mô tả PR, hoặc thành comment. Đây là bằng chứng.
- Câu hỏi gợi ý:

| Chương | Câu hỏi |
|---|---|
| 1 | Pivot bằng 0 xử lý ở đâu? Vì sao cần pivot từng phần? |
| 2 | Ma trận chuyển cơ sở là P(B→S) hay P(S→B)? Cholesky thất bại khi nào? |
| 3 | Gradient trả về dạng cột hay hàng? Vì sao δ quá nhỏ làm sai số tăng lại? |
| 4 | Chỗ nào dễ nhầm P(A \| B) với P(B \| A)? Mô phỏng có seed chưa? |
| 5 | Điều kiện dừng của GD là gì? Bước học lớn quá thì sao? Hàm có trả về số vòng lặp không? |
| 6 | `ddof` bằng mấy, vì sao? MLE của phương sai có chệch không? |

### 5d. Góp ý và kết luận

- Góp ý một dòng cụ thể: tab **Files changed** → rê chuột vào dòng → bấm dấu **+** xanh → viết → **Start a review**.
- Kết luận bằng nút **Review changes** (góc phải tab Files changed), hoặc bằng lệnh:

| Kết luận | Khi nào | Lệnh |
|---|---|---|
| **Approve** | Đạt checklist, đã nghe giải thích và tự giải thích lại được | `gh pr review 7 --approve -b "Đã chạy pytest, đã nghe giải thích, OK"` |
| **Request changes** | Thiếu mục bắt buộc hoặc sai | `gh pr review 7 --request-changes -b "Thiếu test biên suy biến"` |
| **Comment** | Chỉ hỏi, chưa kết luận | `gh pr review 7 --comment -b "Dòng 42 vì sao dùng < chứ không <=?"` |

Phản biện xong thì quay về nhánh của mình: `git switch <nhánh của bạn>`.

## 6. Sửa theo góp ý

- Commit tiếp trên **cùng nhánh** rồi `git push`. PR tự cập nhật, **không** mở PR mới.
- Trả lời từng comment, ví dụ “Đã sửa ở `a1b2c3d`”, rồi bấm **Resolve conversation**.
- Bấm biểu tượng 🔄 cạnh tên người phản biện để nhờ họ xem lại.

## 7. Merge

**Ai merge:** **người viết PR**, khi đủ ba điều kiện: có **Approve**, `pytest` xanh, không còn conflict.

**Cách merge:** chọn **Create a merge commit**. **Không** chọn *Squash and merge* hay *Rebase and merge*: hai kiểu đó
gộp hoặc viết lại commit, làm mất bằng chứng “phân tích và đáp án đối chiếu có trước code” và làm lệch thống kê commit từng người.

```bash
gh pr merge 7 --merge --delete-branch
git switch main && git pull
```

Hoặc trên web: nút **Merge pull request** (mũi tên bên cạnh chọn *Create a merge commit*) → **Confirm merge** →
**Delete branch**.

### Cài đặt repo nên bật (Khang, chủ repo)

- **Settings → General → Pull Requests:** bỏ tick *Allow squash merging* và *Allow rebase merging*, chỉ giữ *Allow
  merge commits*; tick *Automatically delete head branches*.
- **Settings → Branches → bảo vệ `main`** (bắt buộc PR + 1 người duyệt): với repo **private**, GitHub chỉ cho bật khi
  tài khoản chủ repo có gói trả phí, ví dụ GitHub Pro (sinh viên được Pro miễn phí qua GitHub Student Developer Pack).
  Không bật được thì nhóm tự giữ luật “không push thẳng lên `main`”.
