import subprocess
import sys
import os

# 1. Gỡ protobuf
subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "protobuf"])

# 2. Cài lại protobuf 4.25.3
subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "protobuf==4.25.3"])

print("✅ Đã cài lại protobuf 4.25.3. Bạn nên khởi động lại Python process trước khi chạy cell2.py.")
