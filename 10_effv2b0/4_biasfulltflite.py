# save as export_conv_channels.py
import csv
import sys
from collections import defaultdict

MODEL_PATH = "EfficientNetV2B0_INT8.tflite"  # đổi nếu cần
OUT_CSV = "conv_channels.csv"

def main(model_path=MODEL_PATH, out_csv=OUT_CSV):
    try:
        import tensorflow as tf
    except Exception as e:
        print("Error: TensorFlow chưa được cài. Cài bằng: pip install tensorflow")
        raise

    # load interpreter
    try:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
    except Exception as e:
        print("Không thể load model với tf.lite.Interpreter:", e)
        raise

    # lấy chi tiết các tensor
    tensor_details = {d['index']: d for d in interpreter.get_tensor_details()}

    ops = None
    # Một số build TF exposes _get_ops_details (đối tượng list các op với fields 'op_name','inputs','outputs')
    if hasattr(interpreter, "_get_ops_details"):
        try:
            ops = interpreter._get_ops_details()
        except Exception:
            ops = None

    rows = []
    if ops:
        for i, op in enumerate(ops):
            op_name = op.get('op_name', '').upper()
            if op_name in ('CONV_2D', 'DEPTHWISE_CONV_2D'):
                # outputs là danh sách các chỉ số tensor
                out_indices = op.get('outputs', []) or []
                # chọn tensor output chính (thường là first)
                if len(out_indices) == 0:
                    continue
                out_idx = out_indices[0]
                td = tensor_details.get(out_idx)
                if td is None:
                    # fallback: try numeric name
                    shape = None
                else:
                    shape = td.get('shape', None)
                    name = td.get('name', '')
                # channels: nếu NHWC -> last dim
                channels = None
                if shape is not None and len(shape) >= 1:
                    channels = int(shape[-1])
                rows.append({
                    'op_index': i,
                    'op_type': op_name,
                    'op_name': op.get('name', name if td else ''),
                    'output_shape': str(shape),
                    'channels': channels
                })
    else:
        # Fallback: không có _get_ops_details -> dò tất cả tensor, tìm những tensor mà tên có 'conv' hoặc 'depthwise'
        # (heuristic, hoạt động khá tốt cho model có tên rõ ràng)
        for td in interpreter.get_tensor_details():
            name = td.get('name', '').lower()
            if ('conv' in name and ('output' in name or 'out' in name or 'bias' not in name)) or ('depthwise' in name):
                shape = td.get('shape', None)
                channels = None
                if shape is not None and len(shape) >= 1:
                    channels = int(shape[-1])
                rows.append({
                    'op_index': td.get('index'),
                    'op_type': 'UNKNOWN_CONV_OR_DEPTHWISE',
                    'op_name': td.get('name', ''),
                    'output_shape': str(shape),
                    'channels': channels
                })

    # Sort rows for nicer output (by op_index)
    rows = sorted(rows, key=lambda r: (r['op_index'] if r['op_index'] is not None else 99999))

    # Write CSV
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['op_index', 'op_type', 'op_name', 'output_shape', 'channels'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"Hoàn tất — đã xuất {len(rows)} dòng vào: {out_csv}")
    print("Ví dụ (top 10):")
    for r in rows[:10]:
        print(r)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        MODEL_PATH = sys.argv[1]
    main(MODEL_PATH, OUT_CSV)
