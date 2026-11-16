# 01. Cài đặt lần đầu

> ⚠ Nội bộ – xoá trước khi nộp.

Mục tiêu cuối file: trên máy bạn, lệnh `pytest` chạy trong repo và báo **passed, không có failed**.

## 1. Cài phần mềm (Windows)

| Phần mềm | Tải ở | Lưu ý khi cài |
|---|---|---|
| **Git for Windows** | https://git-scm.com/download/win | Để mặc định. Bộ cài kèm **Git Bash**, terminal mà các lệnh trong hướng dẫn này dùng |
| **Python 3.11 hoặc 3.12** | https://www.python.org/downloads/ | Tick **“Add python.exe to PATH”** ở màn hình đầu. Bản quá mới có thể chưa có gói cài sẵn cho `cvxopt` |
| **VS Code** | https://code.visualstudio.com/ | Cài thêm extension **Python** (của Microsoft) |
| **GitHub CLI** (`gh`) | https://cli.github.com/ | Không bắt buộc nhưng nên có: mở PR, review, checkout PR bằng một lệnh |

Mở **Git Bash**, kiểm tra từng lệnh đều in ra số phiên bản:

```bash
git --version
python --version
gh --version
```

> macOS: `brew install git python@3.12 gh`. Linux: dùng trình quản lý gói của bản phân phối.

## 2. Tài khoản GitHub và lời mời vào repo

Repo đang để **private**, nên phải được mời mới thấy.

1. Gửi **username GitHub** cho Khang (Quốc Trí còn thiếu).
2. Mở email GitHub gửi tới, bấm **Accept invitation**. Lời mời **hết hạn sau 7 ngày**. Nếu không thấy email, vào thẳng
   https://github.com/nguyen-thekhang/bai-tap-lon-pp-toan-ml/invitations
3. Mở được trang https://github.com/nguyen-thekhang/bai-tap-lon-pp-toan-ml là xong.

## 3. Cấu hình Git (làm một lần, rất quan trọng)

**Tỷ lệ tham gia tính theo lịch sử commit.** Nếu email trong Git không khớp với tài khoản GitHub, commit của bạn sẽ
không gắn với tài khoản, và trên GitHub trông như bạn không đóng góp gì.

```bash
git config --global user.name "Nguyen Van A"
git config --global user.email "email-ban-dang-ky-tren-github@gmail.com"
git config --global core.quotepath false     # hiện đúng tên file tiếng Việt (vd. phan-cong/Quốc Trí.md)
git config --global pull.rebase false        # git pull = gộp kiểu merge, dễ hiểu cho người mới
git config --global core.editor "code --wait"   # mở VS Code thay vì Vim khi Git cần soạn nội dung
```

Email phải nằm trong danh sách ở GitHub → **Settings → Emails**. Nếu muốn ẩn email thật, dùng địa chỉ dạng
`12345678+username@users.noreply.github.com` hiện ngay trên trang đó.

Kiểm tra lại:

```bash
git config --global --list
```

## 4. Đăng nhập GitHub trên máy

```bash
gh auth login
```

Chọn lần lượt: `GitHub.com` → `HTTPS` → `Yes` (dùng cho Git) → `Login with a web browser`, rồi dán mã vào trình duyệt.
Kiểm tra bằng `gh auth status`.

Không cài `gh` cũng được: lần `git push` đầu tiên, Windows sẽ hiện cửa sổ đăng nhập GitHub (Git Credential Manager).

## 5. Clone repo và cài thư viện

Nên đặt repo ở đường dẫn **không dấu, không khoảng trắng** để đỡ lỗi vặt, ví dụ `D:/code`.

```bash
cd /d/code
git clone https://github.com/nguyen-thekhang/bai-tap-lon-pp-toan-ml.git
cd bai-tap-lon-pp-toan-ml
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
pytest
```

- Dòng `source .venv/Scripts/activate` là cho **Git Bash**. Sau khi chạy, đầu dòng lệnh hiện `(.venv)`.
  Mỗi lần mở terminal mới đều phải chạy lại dòng này.
- **PowerShell:** `.venv\Scripts\Activate.ps1`. Nếu báo *running scripts is disabled*, xem
  [06-loi-thuong-gap.md](06-loi-thuong-gap.md).
- **macOS/Linux:** `source .venv/bin/activate`.

Kết quả mong đợi của `pytest` (số test sẽ tăng dần theo thời gian):

```text
...................                                                     [100%]
19 passed in 0.5s
```

Thư mục `.venv/` đã nằm trong `.gitignore`, nên **không bao giờ** bị commit.

## 6. Thiết lập VS Code

1. **File → Open Folder…** → chọn thư mục repo.
2. `Ctrl+Shift+P` → gõ **Python: Select Interpreter** → chọn dòng có `.venv`.
3. `Ctrl+Shift+P` → **Terminal: Select Default Profile** → chọn **Git Bash**.
4. Tab **Testing** (biểu tượng bình thí nghiệm) → **Configure Python Tests** → `pytest` → thư mục gốc `.`.
   Từ đây bấm ▶ để chạy từng test.

## 7. Xong ngày đầu khi…

- [ ] Đã chấp nhận lời mời, mở được repo trên web
- [ ] `git config --global user.email` trùng email trên GitHub
- [ ] `pytest` báo passed, không có failed
- [ ] Đã đọc `flow/flow.md`, `flow/RULES.md` và file công việc của mình trong `phan-cong/`
- [ ] Đọc tiếp [02-git-va-nhanh.md](02-git-va-nhanh.md)
