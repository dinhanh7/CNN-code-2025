import tensorflow as tf
import numpy as np
import json

def extract_tflite_weights_to_header(tflite_model_path, output_header_path="model_int8.json"):
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()
    tensor_details = interpreter.get_tensor_details()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    scale, zero_point = input_details[0]['quantization']
    print(interpreter.get_tensor(output_details[0]['index']).shape)
    dict_weights = dict()
    for tensor in tensor_details:
        ctype = "int8_t"        
        try:
            weights_value = interpreter.get_tensor(tensor['index'])
            dict_weights[tensor['name']] = dict(
                scale=str(list(tensor['quantization_parameters']['scales'])),
                zp=str(list(tensor['quantization_parameters']['zero_points'])),
                weights=np.array(weights_value).tolist(),
                index=tensor['index']
            )
        except:
            dict_weights[tensor['name']] = dict(
                scale=str(list(tensor['quantization_parameters']['scales'])),
                zp=str(list(tensor['quantization_parameters']['zero_points'])),
                weights=[],
                index=tensor['index']
            )

    with open(output_header_path, "w") as f:
        json.dump(dict_weights, f, indent=4)

# Run
extract_tflite_weights_to_header("bnless_int8.tflite")