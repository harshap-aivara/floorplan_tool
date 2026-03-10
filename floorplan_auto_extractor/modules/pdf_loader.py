from pathlib import Path

import numpy as np
from pdf2image import convert_from_path
from pdf2image.exceptions import PDFInfoNotInstalledError


def load_pdf_first_page(pdf_path: Path | str) -> np.ndarray:
    """
    Load the first page of the PDF and convert it into a high-resolution image.

    Parameters
    ----------
    pdf_path : Path | str
        Path to the input PDF file.

    Returns
    -------
    numpy.ndarray
        Image array representing the first page of the PDF in RGB format,
        suitable for OpenCV processing (can be converted to BGR if needed).
    """
    pdf_path = Path(pdf_path)

    try:
        # Convert first page of PDF to a PIL Image at 300 DPI
        pages = convert_from_path(
            str(pdf_path),
            dpi=300,
            first_page=1,
            last_page=1,
            poppler_path=r"D:\lutron\floorplan_tool\poppler-24.08.0\Library\bin",
        )
    except PDFInfoNotInstalledError as e:
        raise RuntimeError(
            "pdf2image requires Poppler. On Windows, install it and add it to PATH, e.g.:\n"
            "  choco install poppler\n"
            "Or download from: https://github.com/oschwartz10612/poppler-windows/releases"
        ) from e

    if not pages:
        raise ValueError(f"No pages were found in PDF: {pdf_path}")

    pil_image = pages[0]

    # Convert PIL Image (RGB) to numpy array (H, W, 3)
    image_array: np.ndarray = np.array(pil_image)

    return image_array
