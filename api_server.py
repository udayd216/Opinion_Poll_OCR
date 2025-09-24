#--- uvicorn api_server:app --reload
#--- http://127.0.0.1:8000/docs

# api_server.py
import os
import shutil
import time
import uuid
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from pdf2image import convert_from_path
from OpinionPoll_OCR_Trans import process_table_image  # import your function

POPPLER_PATH = r"C:\poppler-24.08.0\Library\bin"

app = FastAPI(title="Opinion Poll OCR API", version="1.0")

# Temporary folders
BASE_DIR = r"F:\sCANS\OpinionPoll_OCR"
PDF_UPLOAD_DIR = os.path.join(BASE_DIR, "api_uploads")
IMG_OUTPUT_DIR = os.path.join(BASE_DIR, "api_images")
JSON_OUTPUT_DIR = os.path.join(BASE_DIR, "api_output")

os.makedirs(PDF_UPLOAD_DIR, exist_ok=True)
os.makedirs(IMG_OUTPUT_DIR, exist_ok=True)
os.makedirs(JSON_OUTPUT_DIR, exist_ok=True)


def pdf_to_images(pdf_path: str, output_folder: str):
    """Convert PDF → list of image paths"""
    pages = convert_from_path(pdf_path, dpi=300, poppler_path=POPPLER_PATH)
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    image_paths = []
    for i, page in enumerate(pages, start=1):
        img_path = os.path.join(output_folder, f"{base_name}_page_{i}.png")
        page.save(img_path, "PNG")
        image_paths.append(img_path)
    return image_paths


@app.post("/process-pdf/")
async def process_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF → OCR → return structured JSON
    """
    try:
        start_time = time.perf_counter()

        # Save uploaded PDF
        file_id = str(uuid.uuid4())
        pdf_path = os.path.join(PDF_UPLOAD_DIR, f"{file_id}.pdf")
        with open(pdf_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Convert PDF → images
        image_paths = pdf_to_images(pdf_path, IMG_OUTPUT_DIR)

        all_polls = []
        for img_path in image_paths:
            try:
                csv_path = process_table_image(img_path, JSON_OUTPUT_DIR)

                # Read CSV → structured JSON (reuse logic from your main())
                import pandas as pd
                import re

                df = pd.read_csv(csv_path, header=None)

                branch_line = df.iloc[0, 0] if df.shape[0] > 1 else ""
                branch_match = re.search(r"BRANCH\s*:\s*([^\s]+)", branch_line)
                course_match = re.search(r"COURSE\s*:\s*([^\s]+)", branch_line)
                group_match = re.search(r"GROUP\s*:\s*([^\s]+)", branch_line)
                section_match = re.search(r"SECTION\s*:\s*([^\s]+)", branch_line)

                branch = branch_match.group(1) if branch_match else ""
                course = course_match.group(1) if course_match else ""
                group = group_match.group(1) if group_match else ""
                section = section_match.group(1) if section_match else ""

                records = []
                comments = []
                for _, row in df.iloc[2:].iterrows():
                    row_values = [str(x).strip() for x in row if str(x).strip() not in ["nan", ""]]
                    if not row_values:
                        continue
                    first_cell = str(row[0]).strip()
                    if "comment" in first_cell.lower():
                        comments.append(" ".join(row_values[1:]))
                        continue

                    record = {
                        "Sno": str(row[0]) if not pd.isna(row[0]) else "",
                        "Empno": str(row[1]) if not pd.isna(row[1]) else "",
                        "Name": str(row[2]) if not pd.isna(row[2]) else "",
                        "Subject": str(row[3]) if not pd.isna(row[3]) else "",
                        "Teaching": str(row[4]) if not pd.isna(row[4]) else "",
                        "Exec": str(row[5]) if not pd.isna(row[5]) else "",
                        "Good": str(row[6]) if not pd.isna(row[6]) else "",
                        "Avg": str(row[7]) if not pd.isna(row[7]) else "",
                        "Poor": str(row[8]) if not pd.isna(row[8]) else "",
                    }
                    yes_count = sum(
                        1 for k in ["Exec", "Good", "Avg", "Poor"] if record[k].strip().lower() == "yes"
                    )
                    record["Status"] = "Valid" if yes_count == 1 else "Invalid"
                    records.append(record)

                poll_data = {
                    "Branch": branch,
                    "Course": course,
                    "Group": group,
                    "Section": section,
                    "Records": records,
                    "Comments": comments,
                }
                all_polls.append(poll_data)

            except Exception as e:
                return JSONResponse(status_code=500, content={"error": f"OCR failed for {img_path}: {str(e)}"})

        end_time = time.perf_counter()
        return {"execution_time_sec": round(end_time - start_time, 2), "polls": all_polls}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
