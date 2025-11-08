import os
import json
import re
from pathlib import Path
import pdfplumber

def clean_text(text):
    """Clean and normalize extracted text."""
    if not text:
        return ""

    # Fix broken words with spaces in between letters
    # This pattern finds cases like "r eceivables" and fixes them to "receivables"
    text = re.sub(r'\b(\w) ([a-z]{2,})', r'\1\2', text)

    # Fix patterns like "T esting" -> "Testing"
    text = re.sub(r'\b([A-Z]) ([a-z]+)', r'\1\2', text)

    # Normalize multiple spaces to single space
    text = re.sub(r' {2,}', ' ', text)

    # Clean up extra newlines (more than 2 consecutive)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Remove spaces before punctuation
    text = re.sub(r'\s+([.,;:!?])', r'\1', text)

    return text.strip()

def extract_text_from_pdf(pdf_path):
    """Extract text content from a PDF file using pdfplumber."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text_content = []
            metadata = {}

            # Extract metadata if available
            if pdf.metadata:
                metadata = {k: v for k, v in pdf.metadata.items() if v is not None}

            for page_num, page in enumerate(pdf.pages):
                # Extract text with layout preservation
                raw_text = page.extract_text(layout=True, x_tolerance=2, y_tolerance=3)

                # If layout mode doesn't work well, try without layout
                if not raw_text or len(raw_text.strip()) < 10:
                    raw_text = page.extract_text()

                # Clean the extracted text
                cleaned_text = clean_text(raw_text) if raw_text else ""

                text_content.append({
                    "page_number": page_num + 1,
                    "text": cleaned_text,
                    "raw_text": raw_text if raw_text else ""  # Keep original for reference
                })

            return {
                "filename": os.path.basename(pdf_path),
                "filepath": str(pdf_path),
                "total_pages": len(pdf.pages),
                "metadata": metadata,
                "pages": text_content
            }
    except Exception as e:
        return {
            "filename": os.path.basename(pdf_path),
            "filepath": str(pdf_path),
            "error": str(e)
        }

def process_folder(folder_path):
    """Process all PDFs in a folder and create a JSON file."""
    folder_path = Path(folder_path)
    pdf_files = list(folder_path.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {folder_path}")
        return None

    print(f"\nProcessing folder: {folder_path.name}")
    print(f"Found {len(pdf_files)} PDF file(s)")

    extracted_data = {
        "folder_name": folder_path.name,
        "folder_path": str(folder_path),
        "total_pdfs": len(pdf_files),
        "pdfs": []
    }

    for pdf_file in pdf_files:
        print(f"  - Extracting: {pdf_file.name}")
        pdf_data = extract_text_from_pdf(pdf_file)
        extracted_data["pdfs"].append(pdf_data)

    # Save JSON file in the same folder
    json_filename = folder_path / f"{folder_path.name}_extracted.json"
    with open(json_filename, 'w', encoding='utf-8') as json_file:
        json.dump(extracted_data, json_file, indent=2, ensure_ascii=False)

    print(f"  [OK] Created: {json_filename.name}")
    return json_filename

def main():
    """Main function to process all folders."""
    root_dir = Path(__file__).parent

    # Get all subdirectories
    folders = [f for f in root_dir.iterdir() if f.is_dir()]

    print(f"Root directory: {root_dir}")
    print(f"Found {len(folders)} folders to process\n")
    print("=" * 60)

    processed_count = 0
    for folder in folders:
        result = process_folder(folder)
        if result:
            processed_count += 1

    print("\n" + "=" * 60)
    print(f"\nProcessing complete!")
    print(f"Processed {processed_count} folders with PDFs")

if __name__ == "__main__":
    main()
