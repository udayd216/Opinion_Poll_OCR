import os
import json
import re
import cv2
import sys
import random
from PIL import Image
import numpy as np
import pandas as pd
from mistralai import Mistral
from paddleocr import PaddleOCR

import logging
logging.getLogger("ppocr").setLevel(logging.ERROR)

import os
os.environ["FLAGS_min_log_level"] = "3"   # 0=all, 1=warning, 2=error, 3=fatal

import logging
logging.getLogger().setLevel(logging.CRITICAL)

# --------------------
# API KEYS (rotate randomly)
# --------------------
API_KEYS = [
    "etbHFvvbbeiyPttJIj5oE6Gg23tQ65ah",
    "UMXbMPpB3xTjJLZJEWcPelgtVieRlWqK",
    "h0VLXjeyvkMff3ucwClTFlEouBjmgmJI",
    "C4kiV46iiObJtya8TxmEDGGHPMSb8Cx1",
    "NtukWbfNRR7aER5Y9ytoev7i58Ya6H4e",
    "d5Y90WzL3rgqCcLpVA6rPA2HoU7g3f2o",
    "S5RNSds4CkbHsS4YK2w0UCgHHybaOtLg"
]

def get_random_api_key():
    return random.choice(API_KEYS)

# --------------------
# HELPERS
# --------------------
def load_image_safe(image_path: str):
    img = cv2.imread(image_path)
    if img is not None:
        return img
    try:
        pil_img = Image.open(image_path).convert("RGB")
        img = np.array(pil_img)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"Error loading {image_path}: {e}")
        return None

def extract_text_paddle_row(cell_img):
    img_rgb = cv2.cvtColor(cell_img, cv2.COLOR_BGR2RGB)

    # Upscale for better segmentation
    h, w = img_rgb.shape[:2]
    scale = 2
    img_resized = cv2.resize(img_rgb, (w*scale, h*scale), interpolation=cv2.INTER_CUBIC)

    # Initialize OCR
    ocr = PaddleOCR(
        use_angle_cls=True,
        lang='en',
        ocr_version='PP-OCRv4',
        use_space_char=True,
        drop_score=0.60,
        use_gpu=False
    )

    # Run OCR
    result = ocr.ocr(img_resized, cls=True)
    if not result or not result[0]:
        return ""

    # Sort boxes left-to-right, top-to-bottom
    boxes = result[0]
    boxes = sorted(boxes, key=lambda x: (x[0][0][1], x[0][0][0]))

    # Keep only first line (header row)
    y_coords = [b[0][0][1] for b in boxes]
    first_line_y = min(y_coords)
    line_boxes = [b for b in boxes if abs(b[0][0][1] - first_line_y) < 50]

    # Join recognized words
    raw_text = " ".join([b[1][0] for b in line_boxes if b[1][0].strip()])

    # Fix spacing issues
    def clean_text_spacing(text):
        # Force space after keywords
        text = text.replace("BRANCH", "BRANCH : ")
        text = text.replace("COURSE", "COURSE : ")
        text = text.replace("GROUP", "GROUP : ")
        text = text.replace("SECTION", "SECTION : ")

        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)

        # Fix : X / : NA spacing
        text = text.replace(": X", ": X").replace(": NA", ": NA")
        return text.strip(" ,").replace(": :", ": ")
    return clean_text_spacing(raw_text)

def extract_sn_text(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    sn_ocr = PaddleOCR(
    use_angle_cls=False,         # Angle detection not needed for digits
    lang='en',                   # Keep English, since digits are shared
    rec_char_type='digit',       # Restrict recognition to digits only
    ocr_version='PP-OCRv4',      # Use PP-OCRv4
    rec_algorithm='CRNN',        # CRNN is good for sequential digits
    rec_batch_num=8,             # Larger batch size for faster + stable inference
    det_db_box_thresh=0.2,       # Higher threshold → reduce false boxes
    det_db_thresh=0.3,           # Stronger confidence for detected boxes
    det_db_unclip_ratio=2.0,     # Expand box slightly for cut-off digits
    det_limit_side_len=960,      # Higher resolution input (better digit clarity)
    det_limit_type='max',        # Scale image by max side
    rec_image_shape="3,48,320",  # Optimize for digit text line images
    )

    result = sn_ocr.ocr(img_rgb)
    if not result or not result[0]:
        return ""
    text_parts = [line[1][0] for line in result[0]]
    return "".join(text_parts).strip()

def extract_text_paddle(cell_img):
    img_rgb = cv2.cvtColor(cell_img, cv2.COLOR_BGR2RGB)

    ocr = PaddleOCR(
    use_angle_cls=True,
    lang='en',
    ocr_version='PP-OCRv4',          # newer, better recog vs CRNN
    rec_algorithm='SVTR_LCNet',            # newer, better recog vs CRNN
    # --- Detector (DB) ---
    det_db_thresh=0.30,              # binarize threshold on prob map (default-ish)
    det_db_box_thresh=0.55,          # raise to cut weak boxes (you used 0.1/0.2 -> many false boxes)
    det_db_unclip_ratio=1.8,         # slightly larger boxes for printed text
    det_db_score_mode="slow",        # keep if accuracy > speed
    det_limit_side_len=1536,         # allow upscaling for small text (960~1920 is fine)
    # --- Recognizer ---
    # let PP-OCRv4 pick its SVTR model; don't force CRNN
    rec_batch_num=8,                 # bigger batch → stabler normalization & faster
    rec_image_shape='3,48,320',      # default; works well
    use_space_char=True,
    drop_score=0.50,                 # filter low-confidence reads
    # Hardware
    use_gpu=True,                  # enable if you have GPU
    )

    result = ocr.ocr(img_rgb, cls=True)
    if not result or not result[0]:
        return ""    
    text_parts = [line[1][0].strip() for line in result[0]]
    return " ".join(text_parts).replace("\n", " ").strip()

# Bubble detection
def detect_bubble(cell_img):
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    # Adaptive thresholding for robustness
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Create circular mask to focus only inside the bubble
    h, w = thresh.shape
    mask = np.zeros_like(thresh, dtype=np.uint8)
    cx, cy = w // 2, h // 2
    radius = min(h, w) // 2 - 3   # subtract a margin to ignore border
    cv2.circle(mask, (cx, cy), radius, 255, -1)

    # Apply mask
    bubble_only = cv2.bitwise_and(thresh, thresh, mask=mask)

    # Compute filled ratio inside circle only
    filled_ratio = cv2.countNonZero(bubble_only) / cv2.countNonZero(mask)
    print(f"Filled ratio: {filled_ratio:.3f}")

    # Auto-threshold based on ratio
    if filled_ratio > 0.35:   # Adjust between 0.3–0.4 depending on scans
        return "Yes"
    return ""

# --------------------
# MISTRAL OCR
# --------------------
def mistral_ocr_process(document_path_or_url: str, api_key: str = None):
    api_key = api_key or get_random_api_key()
    if not api_key:
        raise RuntimeError("Mistral API key not provided.")

    client = Mistral(api_key=api_key)

    if document_path_or_url.startswith("https://"):
        document_payload = {
            "type": "document_url",
            "document_url": document_path_or_url
        }
    elif os.path.isfile(document_path_or_url):
        with open(document_path_or_url, "rb") as f:
            uploaded_file = client.files.upload(
                file={"file_name": os.path.basename(document_path_or_url), "content": f.read()},
                purpose="ocr"
            )
        file_id = getattr(uploaded_file, "id", None)
        if not file_id and hasattr(uploaded_file, "dict"):
            file_id = uploaded_file.dict().get("id")
        if not file_id:
            raise RuntimeError(f"Upload failed, no file id returned: {uploaded_file}")
        document_payload = {"type": "file", "file_id": file_id}
    else:
        raise ValueError(f"Invalid document path or URL: {document_path_or_url}")

    response = client.ocr.process(
        model="mistral-ocr-latest",
        document=document_payload,
        include_image_base64=False
    )

    payload = response.json() if hasattr(response, "json") else response
    if isinstance(payload, str):
        return json.loads(payload)
    return payload

# --------------------
# CORE PIPELINE
# --------------------
def process_table_image(image_path: str, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)

    try:
        pil_img = Image.open(image_path).convert("RGB")
        img = np.array(pil_img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise FileNotFoundError(f"Could not read TIFF image: {e}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Threshold (invert: lines = white, background = black)
    _, binary = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)

    # Detect horizontal and vertical lines
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))

    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal)
    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical)

    # Combine grid lines
    grid = cv2.add(h_lines, v_lines)

    # Find contours of grid cells
    contours, _ = cv2.findContours(grid, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # --- Row grouping logic ---
    cells, current_row, last_y = [], [], None
    row_tolerance = 11  # adjust based on table

    # Sort contours top-to-bottom first
    contours = sorted(contours, key=lambda cnt: cv2.boundingRect(cnt)[1])

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 55 or h < 40:  # filter noise
            continue
        if last_y is None:
            last_y = y
        if abs(y - last_y) <= row_tolerance:
            current_row.append((x, y, w, h))
            last_y = y
        else:
            # Sort current row left-to-right
            current_row = sorted(current_row, key=lambda box: box[0])
            cells.append(current_row)
            # Start new row
            current_row = [(x, y, w, h)]
            last_y = y

    # Add the last row
    if current_row:
        current_row = sorted(current_row, key=lambda box: box[0])
        cells.append(current_row)

    # Ensure rows are sorted top-to-bottom
    cells = sorted(cells, key=lambda row: min(box[1] for box in row))

    if not cells:
        raise RuntimeError("No table cells detected.")

    # If first row has only 1 cell, skip it and restart indexing from 0
    if cells and len(cells[0]) == 1:
        work_cells = cells[1:]
    else:
        work_cells = cells

    # Preprocess rows: split rows with 18 cells into two (odd/even)
    split_cells = []
    skip_next = False  # flag to skip row already consumed

    for row_idx, row in enumerate(work_cells):
        if skip_next:
            skip_next = False
            continue
        if len(row) == 18:
            # odd columns as one row
            odd_row = [cell for i, cell in enumerate(row) if i % 2 != 0]
            # even columns as another row
            even_row = [cell for i, cell in enumerate(row) if i % 2 == 0]
            split_cells.append(odd_row)
            split_cells.append(even_row)
        elif len(row) == 23 and row_idx + 1 < len(work_cells):
            # take next row
            next_row = work_cells[row_idx + 1]
            skip_next = True  # skip next in main loop
            
            # group1: 1,3,5,7,10,13,16,19,22
            group1 = [cell for i, cell in enumerate(row) if i in [1,3,5,7,10,13,16,19,22]]
            # group2: 0,2,4,6,8,11,14,17,20
            group2 = [cell for i, cell in enumerate(row) if i in [0,2,4,6,8,11,14,17,20]]
            # group3: 9,12,15,18,21
            group3 = [cell for i, cell in enumerate(row) if i in [9,12,15,18,21]]

            # insert order: next_row first, then group1, group2, group3
            split_cells.append(group3)
            split_cells.append(group1)
            split_cells.append(group2)
            split_cells.append(next_row)
        else:
            split_cells.append(row)

    results, last_row_index = [], len(split_cells) - 1
    for row_idx, row in enumerate(split_cells):
        row_data = []

        # if row has 5 cells, start numbering from 4 instead of 0
        if len(row) == 5:
            start_col_idx = 4 
            row_data.extend([""] * 4) 
        elif len(row) == 3 and row_idx//2 != 0:
            start_col_idx = 0 
        elif len(row) == 3:
            start_col_idx = 3 
        elif len(row) == 6:
            row_idx -= 1
            start_col_idx = 3
        elif row_idx == 15 and len(row) != 9:
            start_col_idx = 4
        else :
            start_col_idx = 0 

        for col_idx, (x, y, w, h) in enumerate(row):
            cell_img = img[y:y+h, x:x+w]
            col_idx += start_col_idx  # adjust column index
            save_path = os.path.join(output_dir, f"row{row_idx+1}_col{col_idx}.png")
            #cv2.imwrite(save_path, cell_img)

            if row_idx == last_row_index:
                try:
                    mistral_result = mistral_ocr_process(save_path)
                    text = ""
                    for page in mistral_result.get("pages", []):
                        text += page.get("markdown", "")
                    row_data.append(text.strip())
                except Exception as e:
                    row_data.append(extract_text_paddle(cell_img))
                    print(f"[WARN] Mistral OCR failed for {save_path}: {e}")
            else:
                if col_idx == 0 and row_idx >= 4:
                    text = extract_sn_text(cell_img)
                    row_data.append(text)
                elif row_idx <= 2:
                    text = extract_text_paddle_row(cell_img)
                    row_data.append(text)
                elif row_idx == 3 or 1 <= col_idx <= 4:
                    text = extract_text_paddle(cell_img)
                    row_data.append(text)
                elif 5 <= col_idx <= 9:
                    tick_status = detect_bubble(cell_img)
                    row_data.append(tick_status)
                else:
                    row_data.append("")
        # Merge into previous row if len(row) == 6
        if len(row) == 6 and results:
            results[-1].extend(row_data)
        else:
            results.append(row_data)

    df = pd.DataFrame(results[1:])

    # Save CSV with image filename
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    csv_path = os.path.join(output_dir, f"{base_name}.csv")

    df.to_csv(csv_path, index=False, header=False)
    return csv_path

# --------------------
# MAIN
# --------------------
def main():
    input_dir = r"F:\sCANS\OpinionPoll_OCR\OCR_Pages"
    output_dir = r"F:\sCANS\OpinionPoll_OCR\OpinionPoll_Output_Data"
    os.makedirs(output_dir, exist_ok=True)

    all_polls = []

    try:
        for filename in os.listdir(input_dir):
            if filename.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
                image_path = os.path.join(input_dir, filename)
                print(f"[INFO] Processing: {image_path}")

                # Get CSV path (temporary)
                csv_path = process_table_image(image_path, output_dir)

                # Read CSV back
                df = pd.read_csv(csv_path, header=None)

                # Extract metadata
                title = df.iloc[0, 0] if not pd.isna(df.iloc[0, 0]) else "OPINION POLL"
                branch_line = df.iloc[1, 0]
                branch_match = re.search(r"BRANCH\s*:\s*([^\s]+)", branch_line)
                course_match = re.search(r"COURSE\s*:\s*([^\s]+)", branch_line)
                group_match = re.search(r"GROUP\s*:\s*([^\s]+)", branch_line)
                section_match = re.search(r"SECTION\s*:\s*([^\s]+)", branch_line)

                branch = branch_match.group(1) if branch_match else ""
                course = course_match.group(1) if course_match else ""
                group = group_match.group(1) if group_match else ""
                section = section_match.group(1) if section_match else ""

                # Data rows start after headers
                records = []
                for _, row in df.iloc[3:].iterrows():
                    if str(row[0]).startswith("# Comment"):
                        continue
                    record = {
                        "sno": str(row[0]) if not pd.isna(row[0]) else "",
                        "empno": str(row[1]) if not pd.isna(row[1]) else "",
                        "name": str(row[2]) if not pd.isna(row[2]) else "",
                        "subject": str(row[3]) if not pd.isna(row[3]) else "",
                        "teaching": str(row[4]) if not pd.isna(row[4]) else "",
                        "exec": str(row[5]) if not pd.isna(row[5]) else "",
                        "good": str(row[6]) if not pd.isna(row[6]) else "",
                        "avg": str(row[7]) if not pd.isna(row[7]) else "",
                        "poor": str(row[8]) if not pd.isna(row[8]) else "",
                    }
                    records.append(record)

                # Extract comments separately
                comments = []
                for _, row in df.iterrows():
                    if str(row[0]).startswith("# Comment"):
                        comment_text = str(row[1]) if not pd.isna(row[1]) else ""
                        comments.append(comment_text)

                poll_data = {
                    "title": title,
                    "branch": branch,
                    "course": course,
                    "group": group,
                    "section": section,
                    "records": records,
                    "comments": comments,
                }

                all_polls.append(poll_data)

        # Save to single JSON file
        json_path = os.path.join(output_dir, "all_polls.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"polls": all_polls}, f, indent=2, ensure_ascii=False)

        print(f"[SUCCESS] All data saved in {json_path}")
    except Exception as e:
        print(f"[ERROR] Extraction failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
