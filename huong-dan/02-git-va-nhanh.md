# 02. Git và các kiểu nhánh

> ⚠ Nội bộ – xoá trước khi nộp.

## 1. Ba luật chung

1. **`main` luôn xanh.** Ai clone `main` về chạy `pytest` cũng phải pass. Giảng viên chấm trên `main`.
2. **Mỗi việc một nhánh riêng.** Không ai commit thẳng lên `main`.
3. **Vào `main` chỉ qua Pull Request** đã được người phản biện duyệt (xem [05](05-pull-request-va-review.md)).

```text
main   ──●───────────────────●───────────────●──────>
          \                 /                /
           ●──●──●──●──────●  tri/ch3-gradient   (PR #3, Anh Hoàng duyệt)
            spec test mã  sửa
                \
                 ●──●──●──────────────────────●  khang/ch1-inverse   (PR #4, Quốc Trí duyệt)
```

## 2. Các kiểu nhánh và cách đặt tên

Tên nhánh: **`<ten>/<viec>`**, chữ thường, **không dấu**, nối bằng dấu `-`.

| Người | Tiền tố |
|---|---|
| Khang | `khang/` |
| Anh Hoàng | `hoang/` |
| Quốc Trí | `tri/` |
| Thái Tuấn | `tuan/` |
| `baoho545-debug` | `baoho/` |

| Kiểu | Mẫu tên | Ví dụ | Dùng khi | Thông điệp commit |
|---|---|---|---|---|
| **Hàm mới** | `<ten>/chN-<ham>` | `khang/ch1-inverse`, `tri/ch3-gradient`, `hoang/ch2-cholesky` | Spec + test + mã của **một hàm**, hoặc vài hàm nhỏ liền nhau (vd. `add`, `transpose`) | `chN: ...` |
| **Bài tập** | `<ten>/chN-bai-<ten-bai>` | `baoho/ch5-bai-van-tai`, `tuan/ch4-bai-phan-xuong` | Đề mẫu bài giảng hoặc đề tự đặt | `chN: ...` |
| **Hồ sơ chương** | `<ten>/chN-hoso` | `hoang/ch2-hoso`, `tuan/ch4-selfstudy` | `analysis.md`, `prompts.md`, `selfstudy.md` | `chN: ...` |
| **Sửa lỗi** | `<ten>/fix-<mo-ta>` | `khang/fix-inverse-pivot` | Sửa mã **đã merge** vào `main` | `chN: fix ...` |
| **Phần C** | `<ten>/c1-<viec>`, `<ten>/c2-<viec>` | `khang/c1-pipeline`, `hoang/c2-baocao` | Mini-pipeline tích hợp, phản tư, báo cáo PDF | `c1: ...` / `c2: ...` |
| **Tài liệu chung** | `docs/<viec>` | `docs/phan-cong`, `docs/rules-them-quy-tac` | Flow, RULES, README, phân công | `docs: ...` |

Quy ước thêm:

- **Một nhánh ≈ một PR ≈ 1–3 ngày làm.** Nhánh sống càng lâu càng dễ conflict.
- Đã merge thì **bỏ nhánh đó**. Việc tiếp theo tạo nhánh mới từ `main` mới nhất, kể cả khi vẫn là chương cũ.
- Nhánh của ai người đó commit. Muốn góp ý cho nhánh của bạn khác thì comment trong PR, đừng push vào.

**Thông điệp commit** theo mẫu trong [README.md](../README.md) mục 5: `chN: <động từ> <nội dung>`.

| Động từ | Khi nào | Ví dụ |
|---|---|---|
| `add analysis` | Hồ sơ bài: AI phân tích + hướng giải + đáp án đối chiếu | `ch1: add analysis and solution plan for bai nghich_dao_gj` |
| `add spec` | Viết spec | `ch1: add spec for inverse_gj` |
| `implement` | Code giải bài | `ch1: implement inverse_gj with partial pivoting (PROMPT_LOG Ch1-03)` |
| `add tests` | Test kết quả theo đáp án đối chiếu | `ch1: add tests for inverse_gj (oracle np.linalg.inv)` |
| `fix` | Sửa lỗi | `ch1: fix sign error when swapping rows (PROMPT_LOG Ch1-04)` |
| `refactor` | Làm sạch, không đổi hành vi | `ch1: refactor inverse_gj into helper functions` |
| `docs` | Docstring, analysis, prompts | `ch1: docs add analysis for inverse_gj` |

## 3. Vòng đời một nhánh

```bash
# 1. Lấy main mới nhất
git switch main
git pull

# 2. Tạo nhánh mới và chuyển sang nó
git switch -c tri/ch3-gradient

# 3. Làm việc, commit nhỏ, nhiều lần (xem mục 4)
git status
git add chapters/ch3_matrix_calculus/spec.md
git commit -m "ch3: add spec for numerical_gradient"

# 4. Đẩy lên GitHub (lần đầu cần -u, các lần sau chỉ cần: git push)
git push -u origin tri/ch3-gradient

# 5. Mở Pull Request, gán người phản biện (chi tiết ở file 05)
gh pr create --base main --reviewer sklshiro12345-create

# 6. Sửa theo góp ý: commit tiếp trên CÙNG nhánh rồi git push, PR tự cập nhật

# 7. Sau khi PR được merge: dọn dẹp
git switch main
git pull
git branch -d tri/ch3-gradient
git fetch --prune            # xoá các nhánh remote đã bị xoá trên GitHub khỏi danh sách
```

## 4. Commit thế nào cho tốt

- **Commit theo thứ tự flow: phân tích + hướng giải → code → kết quả + test.** Lịch sử commit là bằng chứng nhóm
  phân tích và chốt đáp án đối chiếu **trước** khi có code (GATE 1, 2). Người phản biện sẽ xem `git log`.
- **Nhỏ và có nghĩa.** Mỗi commit một ý. Không gom “làm cả tuần” vào một commit.
- **Trước khi `add`, luôn xem mình sắp commit gì:**
  ```bash
  git status                 # file nào thay đổi
  git diff                   # nội dung thay đổi (chưa add)
  git diff --staged          # nội dung đã add, sắp commit
  ```
- Ưu tiên `git add <file cụ thể>`. Chỉ dùng `git add .` khi `git status` không có gì lạ.
- Commit `PROMPT_LOG.md` **cùng lúc** với mã mà prompt đó sinh ra.
- Không commit: `.venv/`, `__pycache__/`, file dữ liệu lớn, ảnh chụp màn hình tạm, file có mật khẩu hoặc API key.

## 5. Cập nhật nhánh khi `main` thay đổi, và xử lý conflict

Khi bạn khác vừa merge (ví dụ `inverse_gj` mà bạn cần dùng), kéo `main` mới vào nhánh của mình:

```bash
git fetch origin
git merge origin/main
```

Nếu Git báo `CONFLICT (content): Merge conflict in PROMPT_LOG.md`:

1. Mở file trong VS Code. Đoạn xung đột trông như sau:
   ```text
   <<<<<<< HEAD
   ### [Ch3-02] ... (mục của bạn)
   =======
   ### [Ch1-05] ... (mục của bạn khác, vừa vào main)
   >>>>>>> origin/main
   ```
2. Sửa thành nội dung đúng. Với `PROMPT_LOG.md` gần như luôn là **giữ cả hai**: bấm *Accept Both Changes* trong VS
   Code, rồi xoá các dòng `<<<<<<<`, `=======`, `>>>>>>>` nếu còn sót.
3. Hoàn tất:
   ```bash
   git add PROMPT_LOG.md
   git commit                 # Git đã soạn sẵn thông điệp "Merge remote-tracking branch..."; lưu và đóng
   pytest                     # chạy lại cho chắc
   git push
   ```

Cách **tránh** conflict:

- Thêm mục `PROMPT_LOG.md` vào **cuối phần chương của mình** (mỗi chương có tiêu đề `## Chương N` riêng).
- Mỗi người chỉ sửa `mlmath/chN.py` của chương mình. Cần sửa file của người khác thì báo họ hoặc mở PR riêng.
- Bảng tiến độ trong `README.md` và bảng thống kê `PROMPT_LOG.md`: cập nhật trong buổi họp cuối tuần, một người sửa.

Bí quá: `git merge --abort` đưa nhánh về như trước khi merge, rồi nhờ người khác cùng xem.

## 6. Sửa khi lỡ tay

| Tình huống | Lệnh | Ghi chú |
|---|---|---|
| Sửa file rồi muốn bỏ hết thay đổi trong file đó | `git restore <file>` | **Mất** thay đổi chưa commit |
| Lỡ `git add` nhầm file | `git restore --staged <file>` | File vẫn giữ nội dung, chỉ bỏ khỏi danh sách sắp commit |
| Thông điệp commit cuối viết sai, **chưa push** | `git commit --amend -m "thông điệp mới"` | |
| Quên add một file vào commit cuối, **chưa push** | `git add <file>` rồi `git commit --amend --no-edit` | |
| Muốn gỡ commit cuối nhưng giữ thay đổi, **chưa push** | `git reset --soft HEAD~1` | |
| Commit đã **push** bị sai | `git revert <mã-commit>` rồi `git push` | Tạo commit đảo ngược, không viết lại lịch sử |
| Đang sửa dở trên nhầm nhánh, **chưa commit** | `git stash` → `git switch <nhánh đúng>` → `git stash pop` | |
| Lỡ commit trên `main`, **chưa push** | Xem ngay bên dưới | |
| Lỡ **push** lên `main` | Báo trưởng nhóm. **Không** `--force`. Sửa bằng `git revert` qua một PR | |
| Commit với email sai, **chưa push** | Sửa `git config` (file 01, mục 3) rồi `git commit --amend --reset-author --no-edit` | Đã push thì báo trưởng nhóm, không tự viết lại lịch sử |

**Lỡ commit trên `main` (chưa push):** chuyển các commit đó sang một nhánh mới, rồi đưa `main` về như trên GitHub.

```bash
git switch -c tri/ch3-gradient          # nhánh mới giữ nguyên các commit vừa làm
git log --oneline -3                    # KIỂM TRA: commit của bạn có ở đây
git switch main
git reset --hard origin/main            # main trên máy về giống GitHub
git switch tri/ch3-gradient             # làm tiếp trên nhánh đúng
```

> ⚠ `git reset --hard` xoá thay đổi chưa commit. Chỉ chạy khi `git log` ở bước 2 đã cho thấy commit nằm trên nhánh mới.

**Không bao giờ:** `git push --force` lên `main`; xoá nhánh của người khác; `git reset --hard` khi chưa chắc mình
đang ở đâu (chạy `git status` trước).

## 7. Cần hàm của bạn khác nhưng họ chưa merge

Theo bảng hợp đồng giao diện trong [phan-cong/README.md](../phan-cong/README.md) mục 2:

1. **Chỉ import hàm đã merge vào `main`.** Khi họ merge xong: `git fetch origin && git merge origin/main`.
2. Trong lúc chờ, **trong test** được tạm dùng hàm NumPy tương ứng làm oracle, và trong mã có thể viết tiếp các phần
   không phụ thuộc. Đánh dấu `# TODO: thay bằng mlmath.ch2.cholesky khi đã merge` để sau tìm lại bằng `git grep TODO`.
3. **Không** merge nhánh chưa duyệt của bạn khác vào nhánh mình: mã chưa duyệt sẽ lẫn vào PR của bạn.
4. Trễ hạn thì báo trong nhóm sớm, đừng âm thầm chờ.

## 8. Lệnh xem tình trạng

| Lệnh | Cho biết |
|---|---|
| `git status` | Đang ở nhánh nào, file nào đã sửa hoặc đã add |
| `git log --oneline --graph --all -20` | Lịch sử commit dạng cây, mọi nhánh |
| `git log --oneline main..HEAD` | Các commit của nhánh mình mà `main` chưa có |
| `git branch -a` | Mọi nhánh, trên máy và trên GitHub |
| `gh pr status` | PR của mình, PR đang chờ mình review |
| `git grep "inverse_gj"` | Tìm nhanh chữ trong mọi file đang được Git theo dõi |
