import os
os.environ.pop("HF_HUB_OFFLINE", None)  # Remove offline mode if set

import json
import re
import cv2
import sys
import torch
import time
from PIL import Image
import numpy as np
import pandas as pd
from scipy.ndimage import label
from paddleocr import PaddleOCR
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

import logging
logging.getLogger("ppocr").setLevel(logging.ERROR)

os.environ["FLAGS_min_log_level"] = "3"   # 0=all, 1=warning, 2=error, 3=fatal
logging.getLogger().setLevel(logging.CRITICAL)

import warnings
warnings.filterwarnings("ignore", message="Some weights.*not initialized")

sn_ocr = PaddleOCR(
    use_angle_cls=False,         # Angle detection not needed for digits
    lang='en',                   # Keep English, since digits are shared
    rec_char_type='digit',       # Restrict recognition to digits only
    ocr_version='PP-OCRv4',      # Use PP-OCRv4
    rec_algorithm='CRNN',        # CRNN is good for sequential digits
    rec_batch_num=32,             # Larger batch size for faster + stable inference
    det_db_box_thresh=0.2,       # Higher threshold → reduce false boxes
    det_db_thresh=0.3,           # Stronger confidence for detected boxes
    det_db_unclip_ratio=2.0,     # Expand box slightly for cut-off digits
    det_limit_side_len=640,      # Higher resolution input (better digit clarity)
    det_limit_type='max',        # Scale image by max side
    rec_image_shape="3,48,320",  # Optimize for digit text line images
    use_gpu=True
    )

ocr = PaddleOCR(
    use_angle_cls=False,
    lang='en',
    ocr_version='PP-OCRv4',          # newer, better recog vs CRNN
    rec_algorithm='SVTR_LCNet',            # newer, better recog vs CRNN
    det_db_thresh=0.30,              # binarize threshold on prob map (default-ish)
    det_db_box_thresh=0.55,          # raise to cut weak boxes (you used 0.1/0.2 -> many false boxes)
    det_db_unclip_ratio=1.8,         # slightly larger boxes for printed text
    det_db_score_mode="fast",        # keep if accuracy > speed
    det_limit_side_len=960,         # allow upscaling for small text (960~1920 is fine)
    rec_batch_num=32,                 # bigger batch → stabler normalization & faster
    rec_image_shape='3,48,320',      # default; works well
    use_space_char=True,
    drop_score=0.50,                 # filter low-confidence reads
    use_gpu=True,                  # set False by default to avoid GPU errors
    )

# --- Load model once globally ---
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten", use_fast=True)
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten",use_safetensors=True).to(device)

# Use half precision on GPU
if device == "cuda":
    model = model.half()
    torch.backends.cudnn.benchmark = True    # optimize conv kernels
    torch.backends.cuda.matmul.allow_tf32 = True   # TensorFloat32 (speedup on Ampere+)
    torch.backends.cudnn.allow_tf32 = True

model.eval()

# PyTorch 2.0 compile for faster inference
if torch.__version__ >= "2":
    model = torch.compile(model)

torch.set_grad_enabled(False)  # globally disable grads

def extract_text_paddle_row(cell_img):
    img_rgb = cv2.cvtColor(cell_img, cv2.COLOR_BGR2RGB)

    # Upscale for better segmentation
    h, w = img_rgb.shape[:2]
    scale = 2
    img_resized = cv2.resize(img_rgb, (w*scale, h*scale), interpolation=cv2.INTER_CUBIC)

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

    result = sn_ocr.ocr(img_rgb)
    if not result or not result[0]:
        return ""
    text_parts = [line[1][0] for line in result[0]]
    return "".join(text_parts).strip()

def extract_text_paddle(cell_img):
    img_rgb = cv2.cvtColor(cell_img, cv2.COLOR_BGR2RGB)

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
    if radius <= 0:
        return ""
    cv2.circle(mask, (cx, cy), radius, 255, -1)

    # Apply mask
    bubble_only = cv2.bitwise_and(thresh, thresh, mask=mask)

    # Compute filled ratio inside circle only
    mask_nonzero = cv2.countNonZero(mask)
    if mask_nonzero == 0:
        return ""
    filled_ratio = cv2.countNonZero(bubble_only) / mask_nonzero
    #print(f"Filled ratio: {filled_ratio:.3f}")

    # Auto-threshold based on ratio
    if filled_ratio > 0.35:   # Adjust between 0.3–0.4 depending on scans
        return "Yes"
    return ""

# --------------------
# TrOCR OCR (renamed get_comments to accept image or path and return structured dict)
# --------------------
def get_comments(cell_img):
    # --- Fast binarization ---
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # --- Fast border cleanup ---
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    clean = cv2.subtract(th, cv2.morphologyEx(th, cv2.MORPH_OPEN, horiz_kernel))
    clean = cv2.subtract(clean, cv2.morphologyEx(clean, cv2.MORPH_OPEN, vert_kernel))

    # --- Connected component analysis for line detection ---
    proj = np.sum(clean, axis=1)
    mask = proj > (0.05 * proj.max())
    labeled, n = label(mask)

    rois = []
    for idx in range(1, n + 1):
        y_coords = np.where(labeled == idx)[0]
        if y_coords.size < 10:
            continue
        y1, y2 = y_coords[0], y_coords[-1]
        roi = cell_img[y1:y2, :]
        if roi.size == 0:
            continue
        if cv2.countNonZero(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)) < 20:
            continue
        rois.append(Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)))

    if not rois:
        return {"pages": []}

    # --- Batch OCR ---
    pixel_values = processor(
        images=rois,
        return_tensors="pt",
        padding=True if len(rois) > 1 else False
    ).pixel_values.to(device)

    if device == "cuda":
        pixel_values = pixel_values.half()

    with torch.inference_mode():  # faster + safer than torch.no_grad()
        generated_ids = model.generate(
            pixel_values,
            num_beams=1,          # greedy → fastest
            max_new_tokens=12,    # cap output length
            do_sample=False,      # disable sampling
            use_cache=True,       # speed up decoding
            return_dict_in_generate=False,  # don’t return extra stuff
            pad_token_id=processor.tokenizer.eos_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
            early_stopping=True,          # stop at EOS
            output_attentions=False,
            output_hidden_states=False,
        )

    texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
    return {"pages": [t.upper().replace("#", "").strip() for t in texts if t.strip()]}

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

    # If first row has only 1 cell, skip it
    if cells and len(cells[0]) == 1:
        cells = cells[1:]

    # If last row has only 1 cell, remove it
    if cells and len(cells[-1]) == 1:
        cells = cells[:-1]

    # If last 2 rows both have 2 cells, remove only the last row
    if len(cells) >= 2 and len(cells[-1]) == 2 and len(cells[-2]) == 2:
        cells = cells[:-1]

    work_cells = cells[2:-3] + cells[-1:]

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
            group1 = [cell for i, cell in enumerate(row) if i in [1,3,5,7,10,13,16,19,22]]
            group2 = [cell for i, cell in enumerate(row) if i in [0,2,4,6,8,11,14,17,20]]
            group3 = [cell for i, cell in enumerate(row) if i in [9,12,15,18,21]]

            # insert order: group3, group1, group2, next_row
            split_cells.append(group3)
            split_cells.append(group1)
            split_cells.append(group2)
            split_cells.append(next_row)
        else:
            split_cells.append(row)

    results = []
    last_row_index = len(split_cells) - 1
    for row_idx, row in enumerate(split_cells):
        row_data = []

        # determine start_col_idx based on row shape/position
        if len(row) == 5:
            start_col_idx = 4
            row_data.extend([""] * 4)
        elif len(row) == 3 and (row_idx // 2) != 0:
            start_col_idx = 0
        elif len(row) == 3:
            start_col_idx = 3
        elif len(row) == 6:
            start_col_idx = 3
        elif row_idx == 15 and len(row) != 9:
            start_col_idx = 4
        else:
            start_col_idx = 0

        for col_idx, (x, y, w, h) in enumerate(row):
            cell_img = img[y:y+h, x:x+w]
            adj_col_idx = col_idx + start_col_idx  # adjusted column index for logic and save filename
            save_path = os.path.join(output_dir, f"row{row_idx+1}_col{adj_col_idx}.png")
            # save cell image (needed for some OCR calls)
            #cv2.imwrite(save_path, cell_img)

            if row_idx == last_row_index and col_idx == 1: 
                try:
                    Comment_result = get_comments(cell_img)
                    text = " ".join(Comment_result.get("pages", []))
                    row_data.append(text.strip())
                except Exception as e:
                    row_data.append(extract_text_paddle(cell_img))
                    print(f"[WARN] TrOCR failed for {save_path}: {e}")

            else:
                if adj_col_idx == 0 and row_idx >= 2:
                    text = extract_sn_text(cell_img)
                    row_data.append(text)
                elif row_idx == 0:
                    text = extract_text_paddle_row(cell_img)
                    row_data.append(text)
                elif row_idx == 1 or 1 <= adj_col_idx <= 4:
                    text = extract_text_paddle(cell_img)
                    row_data.append(text)
                elif 5 <= adj_col_idx <= 9:
                    tick_status = detect_bubble(cell_img)
                    row_data.append(tick_status)
                else:
                    row_data.append("")
        # Merge into previous row if len(row) == 6
        if len(row) == 6 and results:
            results[-1].extend(row_data)
        else:
            results.append(row_data)

    # Save to DataFrame
    df = pd.DataFrame(results)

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
    output_dir = r"F:\sCANS\OpinionPoll_OCR\OpinionPoll_Output_Data_Trans"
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
                branch_line = df.iloc[0, 0] if df.shape[0] > 1 else ""
                branch_match = re.search(r"BRANCH\s*:\s*([^\s]+)", branch_line)
                course_match = re.search(r"COURSE\s*:\s*([^\s]+)", branch_line)
                group_match = re.search(r"GROUP\s*:\s*([^\s]+)", branch_line)
                section_match = re.search(r"SECTION\s*:\s*([^\s]+)", branch_line)

                branch = branch_match.group(1) if branch_match else ""
                course = course_match.group(1) if course_match else ""
                group = group_match.group(1) if group_match else ""
                section = section_match.group(1) if section_match else ""

                # Process records & comments
                records = []
                comments = []

                for _, row in df.iloc[2:].iterrows():
                    row_values = [str(x).strip() for x in row if not pd.isna(x)]
                    if not row_values:
                        continue    # Skip empty row

                    first_cell = str(row[0]).strip()

                    # Detect comment rows
                    if "comment" in first_cell.lower():
                        comment_text = " ".join(row_values[1:]) if len(row_values) > 1 else ""
                        comments.append(comment_text)
                        continue

                    # Otherwise, treat as record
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

                    # --- Validate Yes count ---
                    yes_count = sum(
                        1 for k in ["Exec", "Good", "Avg", "Poor"] if record[k].strip().lower() == "yes"
                    )

                    if yes_count == 1:
                        record["Status"] = "Valid"
                    else:
                        record["Status"] = "Invalid"

                    # Skip records if all fields (except sno) are empty
                    if all(v == "" for k, v in record.items() if k != "sno"):
                        continue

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

        # Save to single JSON file
        json_path = os.path.join(output_dir, "all_polls.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"polls": all_polls}, f, indent=2, ensure_ascii=False)

        print(f"[SUCCESS] All data saved in {json_path}")

        # end timer
        end_time = time.perf_counter()
        print(f"[INFO] Execution time: {end_time - start_time:.2f} seconds")
    except Exception as e:
        print(f"[ERROR] Extraction failed: {e}")

if __name__ == "__main__":
    # start timer
    start_time = time.perf_counter()
    main()
