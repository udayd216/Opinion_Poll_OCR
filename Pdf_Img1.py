import os
from pdf2image import convert_from_path

# Input folder containing PDFs
pdf_folder = r"F:\sCANS\OpinionPoll_OCR\OCR_pdfS"

# Output folder for all images
output_folder = r"F:\sCANS\OpinionPoll_OCR\OCR_Pages"
os.makedirs(output_folder, exist_ok=True)

# Poppler path
poppler_path = r"C:\poppler-24.08.0\Library\bin"

output_files = []

# Loop over all PDFs in the folder
for pdf_file in os.listdir(pdf_folder):
    if pdf_file.lower().endswith(".pdf"):
        pdf_path = os.path.join(pdf_folder, pdf_file)

        # Convert PDF pages to images
        pages = convert_from_path(pdf_path, dpi=300, poppler_path=poppler_path)

        # Save each page with filename including PDF name + page number
        base_name = os.path.splitext(pdf_file)[0]
        for i, page in enumerate(pages, start=1):
            output_path = os.path.join(output_folder, f"{base_name}_page_{i}.png")
            page.save(output_path, "PNG")
            output_files.append(output_path)

print("Saved files:", output_files)
