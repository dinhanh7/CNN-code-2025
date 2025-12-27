import tensorflow as tf
import os
import subprocess

def export_to_onnx_robust(output_filename="efficientnet_v2_B2.onnx"):
    print("1. Đang khởi tạo model...")
    input_shape = (260, 260, 3)
    model = tf.keras.applications.EfficientNetV2B2(
        include_top=False, 
        weights=None, 
        input_shape=input_shape
    )

    # Thư mục tạm để lưu SavedModel
    saved_model_dir = "temp_efficientnet_saved_model"

    print(f"2. Đang lưu model xuống thư mục tạm: {saved_model_dir}...")
    # Lưu model xuống đĩa (định dạng SavedModel chuẩn của TF)
    model.save(saved_model_dir)

    print(f"3. Đang convert từ SavedModel sang ONNX (Opset 13)...")
    
    # Gọi tf2onnx thông qua dòng lệnh (CLI) để đảm bảo tính ổn định nhất
    # Cách này tránh được lỗi python object hook như bạn vừa gặp
    cmd = [
        "python", "-m", "tf2onnx.convert",
        "--saved-model", saved_model_dir,
        "--output", output_filename,
        "--opset", "13"
    ]
    
    # Thực thi lệnh
    process = subprocess.run(cmd, capture_output=True, text=True)
    
    if process.returncode == 0:
        print(process.stdout) # In log của tf2onnx
        print(f"\n[THÀNH CÔNG] Đã lưu model ONNX tại: {output_filename}")
        
        # (Tuỳ chọn) Xóa thư mục tạm sau khi xong
        # import shutil
        # shutil.rmtree(saved_model_dir)
    else:
        print("\n[LỖI] Convert thất bại. Chi tiết lỗi:")
        print(process.stderr)

if __name__ == "__main__":
    export_to_onnx_robust()