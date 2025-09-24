import os
from pdf2image import convert_from_path

POPPLER_PATH = r"C:\poppler-24.08.0\Library\bin"

def pdf_to_images(pdf_path, output_folder):
    """
    Convert a single PDF to images.
    Returns list of image file paths.
    """
    os.makedirs(output_folder, exist_ok=True)
    
    pages = convert_from_path(pdf_path, dpi=300, poppler_path=POPPLER_PATH)
    image_paths = []
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]

    for i, page in enumerate(pages, start=1):
        output_path = os.path.join(output_folder, f"{base_name}_page_{i}.png")
        page.save(output_path, "PNG")
        image_paths.append(output_path)
    
    return image_paths

# Optional: run as script for testing
if __name__ == "__main__":
    pdf_folder = r"F:\sCANS\OpinionPoll_OCR\OCR_pdfS"
    output_folder = r"F:\sCANS\OpinionPoll_OCR\OCR_Pages"
    all_files = []
    for pdf_file in os.listdir(pdf_folder):
        if pdf_file.lower().endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, pdf_file)
            all_files.extend(pdf_to_images(pdf_path, output_folder))
    print("Saved files:", all_files)
