"""Module for collecting and extracting corporate documents.

This module defines a `CorporateDataCollector` class responsible for
downloading and processing corporate documents from various sources.
It includes functionality to extract text from PDFs using PyMuPDF
and placeholder methods for scraping specific repositories such as B3 and
ABNT. The processed documents are returned as a list of dictionaries
containing metadata and the extracted text. This class is intended to
be used as part of the data ingestion pipeline for the corporate AI
system described in the TCC project.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict

import fitz  # PyMuPDF


class CorporateDataCollector:
    """Collects and processes corporate documents.

    The collector is responsible for iterating over PDF files located
    within a specified directory, extracting their text content, and
    returning structured representations of these documents. Placeholder
    methods for scraping external sources (e.g. B3, ABNT) are provided
    for future extension.
    """

    def __init__(self, data_dir: str = "data/raw") -> None:
        """Initializes the data collector.

        Parameters
        ----------
        data_dir: str
            Directory containing raw PDF files. The directory is created
            automatically if it does not exist.
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def extract_pdf_text(self, pdf_path: Path) -> str:
        """Extracts text from a PDF using PyMuPDF.

        Parameters
        ----------
        pdf_path: Path
            Path to the PDF file.

        Returns
        -------
        str
            Concatenated text from all pages of the PDF.
        """
        text = ""
        try:
            with fitz.open(pdf_path) as pdf:
                for page in pdf:
                    # Use get_text() to extract raw text from each page
                    text += page.get_text() + "\n"
        except Exception as exc:
            # If extraction fails, log and continue
            print(f"Erro ao extrair texto de {pdf_path}: {exc}")
        return text

    def scrape_b3_reports(self) -> None:
        """Placeholder for scraping annual reports from the B3.

        This method should be implemented to automate the download of
        corporate annual reports from the Brazilian stock exchange (B3).
        Currently, it does nothing and serves as a stub for future
        development.
        """
        # TODO: Implement logic to scrape B3 annual reports when
        # connectivity and authentication details are available.
        pass

    def scrape_abnt_norms(self) -> None:
        """Placeholder for scraping ABNT standards documents.

        This method should be implemented to automate the download of
        publicly available standards documents from ABNT. In this
        skeleton implementation it does nothing.
        """
        # TODO: Implement logic to scrape ABNT norms when
        # appropriate access details are available.
        pass

    def identify_source(self, filename: str) -> str:
        """Identifies the source of a document based on its filename.

        This helper method examines the filename and returns a
        categorical string describing the likely origin. It can be
        extended to handle additional naming conventions or sources.

        Parameters
        ----------
        filename: str
            Name of the file without directory components.

        Returns
        -------
        str
            Source identifier: 'B3', 'ABNT', 'CVM' or 'UNKNOWN'.
        """
        name_lower = filename.lower()
        if "b3" in name_lower:
            return "B3"
        if "abnt" in name_lower:
            return "ABNT"
        if "cvm" in name_lower:
            return "CVM"
        return "UNKNOWN"

    def process_documents(self) -> List[Dict[str, str]]:
        """Processes all PDF files in the data directory.

        Iterates over all PDF files in the directory specified at
        initialization, extracts text content and metadata, and
        compiles them into a list of document dictionaries.

        Returns
        -------
        List[Dict[str, str]]
            A list of dictionaries with keys: 'filename', 'text',
            'length' (number of characters), and 'source'. Empty list
            if no documents were processed successfully.
        """
        processed_docs: List[Dict[str, str]] = []
        for pdf_file in self.data_dir.glob("*.pdf"):
            text = self.extract_pdf_text(pdf_file)
            if text and len(text.strip()) > 100:
                processed_docs.append({
                    'filename': pdf_file.name,
                    'text': text,
                    'length': len(text),
                    'source': self.identify_source(pdf_file.name)
                })
        return processed_docs


if __name__ == "__main__":
    # Example usage: iterate over PDFs in the default data/raw directory
    collector = CorporateDataCollector()
    docs = collector.process_documents()
    print(f"Processados {len(docs)} documentos")