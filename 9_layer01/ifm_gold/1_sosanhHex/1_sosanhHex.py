def compare_hex_files_to_txt(file1, file2, out_file="diff_result.txt"):
    with open(file1, 'r') as f1, open(file2, 'r') as f2:
        lines1 = f1.readlines()
        lines2 = f2.readlines()

    max_len = max(len(lines1), len(lines2))
    diff_count = 0

    with open(out_file, "w") as out:
        for i in range(max_len):
            val1 = lines1[i].strip() if i < len(lines1) else "<NO LINE>"
            val2 = lines2[i].strip() if i < len(lines2) else "<NO LINE>"

            if val1 != val2:
                diff_count += 1
                out.write(f"Line {i+1}: {val1} != {val2}\n")

        out.write("\nTotal different lines: {}\n".format(diff_count))

    print(f"Done! Kết quả đã được ghi vào: {out_file}")


# ===== CHỈNH TÊN FILE Ở ĐÂY =====
# compare_hex_files_to_txt("file1.hex", "file2.hex")


# ==== CHỈNH TÊN FILE TẠI ĐÂY ====
compare_hex_files_to_txt("ofm_hs_op5_ref.hex", "ofm_hs.hex")
