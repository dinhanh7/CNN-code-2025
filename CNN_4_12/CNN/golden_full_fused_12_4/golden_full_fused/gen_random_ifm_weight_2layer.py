# import numpy as np
# import argparse

# def save_to_hex_file(data, filename):
#     with open(filename, 'w') as f:
#         for val in data.flatten():
#             int_val = int(val)
#             f.write(f"{int_val & 0xFF:02X}\n")

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--ifm_height", type=int, required=True)
#     parser.add_argument("--ifm_width", type=int, required=True)
#     parser.add_argument("--ifm_channel", type=int, required=True)
#     parser.add_argument("--weight_filter_1", type=int, required=True)
#     parser.add_argument("--weight_filter_2", type=int, required=True)
#     parser.add_argument("--weight_filter_3", type=int, required=True)
#     parser.add_argument("--weight_filter_4", type=int, required=True)
#     parser.add_argument("--weight_filter_5", type=int, required=True)
#     parser.add_argument("--weight_filter_6", type=int, required=True)
#     parser.add_argument("--weight_filter_7", type=int, required=True)
#     parser.add_argument("--weight_filter_8", type=int, required=True)

#     args = parser.parse_args()

#     np.random.seed(42)
#     IFM = np.random.randint(0, 256, size=(args.ifm_height, args.ifm_width, args.ifm_channel), dtype=np.uint8)
#     Weight_3x3_1 = np.random.randint(0, 256, size=(args.ifm_channel, 3, 3, args.weight_filter_1), dtype=np.uint8)
#     Weight_1x1_1 = np.random.randint(0, 256, size=(args.weight_filter_1, 1, 1, args.weight_filter_2), dtype=np.uint8)
#     Weight_3x3_2 = np.random.randint(0, 256, size=(args.weight_filter_2, 3, 3, args.weight_filter_3), dtype=np.uint8)
#     Weight_1x1_2 = np.random.randint(0, 256, size=(args.weight_filter_3, 1, 1, args.weight_filter_4), dtype=np.uint8)
#     Weight_3x3_3 = np.random.randint(0, 256, size=(args.weight_filter_4, 3, 3, args.weight_filter_5), dtype=np.uint8)
#     Weight_1x1_3 = np.random.randint(0, 256, size=(args.weight_filter_5, 1, 1, args.weight_filter_6), dtype=np.uint8)
#     Weight_3x3_4 = np.random.randint(0, 256, size=(args.weight_filter_6, 3, 3, args.weight_filter_7), dtype=np.uint8)
#     Weight_1x1_4 = np.random.randint(0, 256, size=(args.weight_filter_7, 1, 1, args.weight_filter_8), dtype=np.uint8)
#     # padded_height = args.ifm_height + 2 * args.padding
#     # padded_width = args.ifm_width + 2 * args.padding

#     save_to_hex_file(IFM ,"../Fused-Block-CNN/address/golden_full_fused/hex/ifm.hex")
#     save_to_hex_file(Weight_3x3_1, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_1.hex")
#     save_to_hex_file(Weight_1x1_1, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_2.hex")    
#     save_to_hex_file(Weight_3x3_2, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_3.hex")
#     save_to_hex_file(Weight_1x1_2, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_4.hex")
#     save_to_hex_file(Weight_3x3_3, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_5.hex")
#     save_to_hex_file(Weight_1x1_3, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_6.hex")
#     save_to_hex_file(Weight_3x3_4, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_7.hex")
#     save_to_hex_file(Weight_1x1_4, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_8.hex") 
#     print("✅ Đã lưu IFM (padded) và Weight.")
import numpy as np
import argparse

def save_to_hex_file(data, filename):
    with open(filename, 'w') as f:
        for val in data.flatten():
            int_val = int(val)
            f.write(f"{int_val & 0xFF:02X}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ifm_height", type=int, required=True)
    parser.add_argument("--ifm_width", type=int, required=True)
    parser.add_argument("--ifm_channel", type=int, required=True)
    parser.add_argument("--weight_filter_1", type=int, required=True)
    parser.add_argument("--weight_filter_2", type=int, required=True)
    parser.add_argument("--weight_filter_3", type=int, required=True)
    parser.add_argument("--weight_filter_4", type=int, required=True)
    parser.add_argument("--weight_filter_5", type=int, required=True)
    parser.add_argument("--weight_filter_6", type=int, required=True)
    parser.add_argument("--weight_filter_7", type=int, required=True)
    parser.add_argument("--weight_filter_8", type=int, required=True)

    args = parser.parse_args()

    np.random.seed(42)
    IFM = np.random.randint(-64, 64, size=(args.ifm_height, args.ifm_width, args.ifm_channel), dtype=np.int8)

    Weight_3x3_01 = np.random.randint(-7, 8, size=(args.ifm_channel, 3, 3, 32), dtype=np.int8)
    Bias_01 = np.random.randint(-1, 2, size=(32,), dtype=np.int32)

    Weight_1x1_02 = np.random.randint(-2, 3, size=(32, 3, 3, 16), dtype=np.int8)
    Bias_02 = np.random.randint(-8, 7, size=(16,), dtype=np.int8)

    Weight_3x3_1 = np.random.randint(-2, 3, size=(args.ifm_channel, 3, 3, args.weight_filter_1), dtype=np.int8)
    Bias_1 = np.random.randint(-8, 7, size=(args.weight_filter_1,), dtype=np.int8)

    Weight_1x1_1 = np.random.randint(-2, 3, size=(args.weight_filter_1, 1, 1, args.weight_filter_2), dtype=np.int8)
    Bias_2 = np.random.randint(-8, 7, size=(args.weight_filter_2,), dtype=np.int8)

    Weight_3x3_2 = np.random.randint(-1, 1, size=(args.weight_filter_2, 3, 3, args.weight_filter_3), dtype=np.int8)
    Bias_3 = np.random.randint(-8, 7, size=(args.weight_filter_3,), dtype=np.int8)

    Weight_1x1_2 = np.random.randint(-1, 1, size=(args.weight_filter_3, 1, 1, args.weight_filter_4), dtype=np.int8)
    Bias_4 = np.random.randint(-8, 7, size=(args.weight_filter_4,), dtype=np.int8)

    Weight_3x3_3 = np.random.randint(-2, 3, size=(args.weight_filter_4, 3, 3, args.weight_filter_5), dtype=np.int8)
    Bias_5 = np.random.randint(-8, 7, size=(args.weight_filter_5,), dtype=np.int8)

    Weight_1x1_3 = np.random.randint(-2, 3, size=(args.weight_filter_5, 1, 1, args.weight_filter_6), dtype=np.int8)
    Bias_6 = np.random.randint(-8, 7, size=(args.weight_filter_6,), dtype=np.int8)

    Weight_3x3_4 = np.random.randint(-4, 5, size=(args.weight_filter_6, 3, 3, args.weight_filter_7), dtype=np.int8)
    Bias_7 = np.random.randint(-8, 7, size=(args.weight_filter_7,), dtype=np.int8)

    Weight_1x1_4 = np.random.randint(-2, 3, size=(args.weight_filter_7, 1, 1, args.weight_filter_8), dtype=np.int8)
    Bias_8 = np.random.randint(-8, 7, size=(args.weight_filter_8,), dtype=np.int8)


    # Save all to files
    save_to_hex_file(IFM, "../Fused-Block-CNN/address/golden_full_fused/hex/ifm.hex")

    save_to_hex_file(Weight_3x3_01, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_01.hex")
    save_to_hex_file(Bias_01, "../Fused-Block-CNN/address/golden_full_fused/hex/bias_01.hex")

    save_to_hex_file(Weight_1x1_02, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_02.hex")
    save_to_hex_file(Bias_02, "../Fused-Block-CNN/address/golden_full_fused/hex/bias_02.hex")

    save_to_hex_file(Weight_3x3_1, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_1.hex")
    save_to_hex_file(Bias_1, "../Fused-Block-CNN/address/golden_full_fused/hex/bias_1.hex")

    save_to_hex_file(Weight_1x1_1, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_2.hex")
    save_to_hex_file(Bias_2, "../Fused-Block-CNN/address/golden_full_fused/hex/bias_2.hex")

    save_to_hex_file(Weight_3x3_2, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_3.hex")
    save_to_hex_file(Bias_3, "../Fused-Block-CNN/address/golden_full_fused/hex/bias_3.hex")

    save_to_hex_file(Weight_1x1_2, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_4.hex")
    save_to_hex_file(Bias_4, "../Fused-Block-CNN/address/golden_full_fused/hex/bias_4.hex")

    save_to_hex_file(Weight_3x3_3, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_5.hex")
    save_to_hex_file(Bias_5, "../Fused-Block-CNN/address/golden_full_fused/hex/bias_5.hex")

    save_to_hex_file(Weight_1x1_3, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_6.hex")
    save_to_hex_file(Bias_6, "../Fused-Block-CNN/address/golden_full_fused/hex/bias_6.hex")

    save_to_hex_file(Weight_3x3_4, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_7.hex")
    save_to_hex_file(Bias_7, "../Fused-Block-CNN/address/golden_full_fused/hex/bias_7.hex")

    save_to_hex_file(Weight_1x1_4, "../Fused-Block-CNN/address/golden_full_fused/hex/weight_8.hex")
    save_to_hex_file(Bias_8, "../Fused-Block-CNN/address/golden_full_fused/hex/bias_8.hex")

    print("✅ Đã lưu IFM, Weights và Biases.")
