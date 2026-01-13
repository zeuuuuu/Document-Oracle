from PyPDF2 import PdfReader
from typing import List, Tuple
import os

def extract_text_with_pages(pdf_path: str) -> List[Tuple[str, int]]:
    """Extract text + page number from PDF"""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, 1):
        text = page.extract_text()
        if text and text.strip():
            pages.append((text.strip(), i))
    return pages

def load_all_pdfs(pdf_folder: str = "../PDFs") -> List[Tuple[str, str, int]]:
    """
    Returns list of (text_chunk, filename, page_number)
    """
    documents = []
    pdf_folder = os.path.abspath(pdf_folder)
    for filename in os.listdir(pdf_folder):
        if filename.lower().endswith(".pdf"):
            path = os.path.join(pdf_folder, filename)
            pages = extract_text_with_pages(path)
            for text, page in pages:
                documents.append((text, filename, page))
    return documents