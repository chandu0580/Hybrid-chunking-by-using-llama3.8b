from pathlib import Path
from docling.document_converter import DocumentConverter

def convert_pdf_to_markdown(pdf_path: Path) -> str:
    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    return result.document.export_to_markdown()
