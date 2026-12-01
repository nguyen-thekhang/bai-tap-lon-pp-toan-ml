# 06. Lỗi thường gặp

> ⚠ Nội bộ – xoá trước khi nộp.

Gặp lỗi mới mà sửa được? **Thêm vào file này** để người sau đỡ mất công.

## Git và GitHub

**`remote: Repository not found` hoặc `403` khi clone hay push**
- Chưa chấp nhận lời mời vào repo (hạn 7 ngày; file 01, mục 2), hoặc máy đang đăng nhập nhầm tài khoản.
- Kiểm tra: `gh auth status`. Nhầm tài khoản thì `gh auth logout` rồi `gh auth login`. Không dùng `gh` thì mở
  *Windows Credential Manager* → *Windows Credentials* → xoá mục `git:https://github.com` → push lại để đăng nhập.

**`! [rejected] ... (fetch first)` hoặc `non-fast-forward` khi push**
- Trên GitHub có commit mà máy bạn chưa có. Chạy `git pull` rồi `git push` lại.
- Lỗi xảy ra trên nhánh **của riêng bạn** ngay sau khi bạn `--amend` một commit đã push: được dùng
  `git push --force-with-lease`. **Tuyệt đối không** làm vậy trên `main`.

**Tên file tiếng Việt hiện thành `"phan-cong/Qu\341\273\221c Tr\303\255.md"`**
- `git config --global core.quotepath false`

**Đường dẫn có khoảng trắng hoặc dấu: `No such file or directory`**
- Bọc trong nháy kép: `git add "phan-cong/Quốc Trí.md"`.

**Git mở một màn hình lạ khi merge hoặc commit (Vim)**
- Gõ `:wq` rồi Enter để lưu và thoát. Lâu dài: `git config --global core.editor "code --wait"`.

**`You are in 'detached HEAD' state`**
- Bạn đang đứng ở một commit chứ không ở nhánh nào. `git switch <tên nhánh>` để quay về.

**`Your branch is ahead of 'origin/...' by 3 commits`**
- Không phải lỗi: có 3 commit chưa push. Chạy `git push`.

**Commit trên GitHub không hiện avatar, không tính vào Contributors**
- Email trong `git config` không khớp email tài khoản (file 01, mục 3). Sửa config để các commit **sau này** đúng.
  Commit cũ đã push thì báo trưởng nhóm. **Không** tự viết lại lịch sử chung.

**Không gán được ai làm Reviewer / không thấy nút Approve**
- Người đó chưa chấp nhận lời mời. Hoặc bạn đang xem PR của **chính mình**: GitHub không cho tự duyệt.

## Python và pytest

**`ModuleNotFoundError: No module named 'mlmath'`**
- Phải chạy `pytest` từ **thư mục gốc** repo (nơi có `pyproject.toml`).
- Chưa kích hoạt `.venv`: `which python` phải trỏ vào `.venv`. Chắc nhất là chạy `python -m pytest`.

**`ImportError: cannot import name 'xxx' from 'mlmath.chN'`**
- Hàm chưa tồn tại: chưa làm tới bước 4 (viết code) của file 03.
- Hàm của bạn khác: có thể chưa merge, hoặc nhánh của bạn chưa có `main` mới nhất (`git fetch origin && git merge origin/main`).

**Chạy script giải bài báo `ModuleNotFoundError: No module named 'mlmath'`**
- Chạy `python chapters/ch1_linear_algebra/bai/x.py` thì Python không tìm thấy `mlmath`. Đứng ở thư mục gốc repo và
  chạy bằng `-m`, bỏ đuôi `.py`, thay `/` bằng `.`: `python -m chapters.ch1_linear_algebra.bai.x`.

**`ModuleNotFoundError: No module named 'numpy'` (hoặc `scipy`, `cvxopt`…)**
- Chưa kích hoạt `.venv`, hoặc chưa `pip install -r requirements.txt`.

**`UnicodeEncodeError: 'charmap' codec can't encode character` khi `print` tiếng Việt trên Windows**
- Thêm vào đầu script:
  ```python
  import sys
  sys.stdout.reconfigure(encoding="utf-8")
  ```
- Hoặc chạy `python -X utf8 ten_script.py`.

**PowerShell: `Activate.ps1 cannot be loaded because running scripts is disabled on this system`**
- Cách 1: dùng **Git Bash** thay PowerShell (khuyến nghị, mọi lệnh trong hướng dẫn đều viết cho Git Bash).
- Cách 2: không kích hoạt, gọi thẳng Python trong `.venv`: `.venv\Scripts\python -m pytest`.
- Cách 3: cho phép script cho riêng tài khoản của bạn (bạn tự cân nhắc, vì đây là thay đổi cài đặt bảo mật của máy):
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**`pip install` lỗi khi cài `cvxopt`**
- Thường do Python quá mới, chưa có gói cài sẵn. Cài Python 3.11 hoặc 3.12, tạo lại `.venv`.

**Test pass trên máy mình nhưng fail trên máy bạn**
- Có số ngẫu nhiên mà không cố định seed: dùng `np.random.default_rng(seed)`.
- `atol` quá chặt (vd. `1e-15`): nới theo bảng ở file 03, phụ lục B.
- Test phụ thuộc đường dẫn tuyệt đối (`D:/...`) hoặc thứ tự file: dùng đường dẫn tương đối theo `__file__`.
- Khác phiên bản thư viện: so `pip freeze` giữa hai máy.

**`assert np.allclose(...)` fail mà không biết lệch ở đâu**
- Đổi sang `np.testing.assert_allclose(actual, expected, atol=..., rtol=...)`, nó in ra phần tử lệch và độ lệch.

**Test bị treo, hoặc hiện cửa sổ biểu đồ**
- Có `plt.show()` trong `mlmath/` hoặc trong test. Mã thư viện **không** vẽ. Vẽ trong `notebooks/` hoặc script riêng.
  Test cần tạo hình thì thêm `matplotlib.use("Agg")` ở đầu file test.

**Test mô phỏng chạy quá lâu**
- Đánh dấu `@pytest.mark.slow`. Khi đang làm thì chạy `pytest -m "not slow"`. Trước khi mở PR vẫn chạy đủ `pytest`.

**Mở notebook trong VS Code báo thiếu kernel**
- `pip install ipykernel` trong `.venv` (gói này không có trong `requirements.txt`). Trước khi commit notebook, chọn
  **Clear All Outputs** để giảm conflict.

## AI

**AI trả lời có dùng hàm không có thật**
- Kiểm tra: `python -c "import numpy as np; help(np.linalg.ten_ham)"`. Báo `AttributeError` thì là hàm bịa.
  Ghi vào `PROMPT_LOG.md`, mục loại “Lỗi API”.

**AI quên luật sau một cuộc trò chuyện dài**
- Mở cuộc trò chuyện mới, dán lại `flow/RULES.md`. Mỗi hàm nên là một cuộc trò chuyện riêng.
