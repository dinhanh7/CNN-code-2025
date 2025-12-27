import os
import re

def format_numbers_with_commas(file_path):
    """
    Read a file and reformat numbers by replacing spaces with commas
    """
    with open(file_path, 'r') as file:
        content = file.read()
    
    # Replace multiple spaces and newlines with single spaces first
    content = re.sub(r'\s+', ' ', content.strip())
    
    # Split by spaces and filter out empty strings
    numbers = [num.strip() for num in content.split() if num.strip()]
    
    # Join with commas
    formatted_content = ','.join(numbers)
    
    return formatted_content

def process_verify_folder(verify_folder_path):
    """
    Process all .txt files in the verify folder
    """
    if not os.path.exists(verify_folder_path):
        print(f"Folder {verify_folder_path} does not exist!")
        return
    
    # Get all .txt files in the folder
    txt_files = [f for f in os.listdir(verify_folder_path) if f.endswith('.txt')]
    
    if not txt_files:
        print("No .txt files found in the verify folder!")
        return
    
    for txt_file in txt_files:
        file_path = os.path.join(verify_folder_path, txt_file)
        try:
            print(f"Processing {txt_file}...")
            formatted_content = format_numbers_with_commas(file_path)
            
            # Write back to the same file
            with open(file_path, 'w') as file:
                file.write(formatted_content)
            
            print(f"Successfully formatted {txt_file}")
            
        except Exception as e:
            print(f"Error processing {txt_file}: {str(e)}")

if __name__ == "__main__":
    # Path to the verify folder
    verify_folder = "/home/abuntu/Documents/CNN_Fused/CNN_Fused_Block/cnn_da/verify"
    
    # Process all files in the verify folder
    process_verify_folder(verify_folder)
    
    print("Formatting complete!")
