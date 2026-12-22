from pathlib import Path

import cv2

import pymupdf as fitz

from ..common import clear_dir, save_json

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def run(pdf_path, run_dir, cfg):
    pdf_path = Path(pdf_path)
    dpi = cfg["render"]["dpi"]
    pages = []
    if pdf_path.suffix.lower() in IMAGE_EXT:
        img = cv2.imread(str(pdf_path))
        pdir = Path(run_dir) / "page_0"
        clear_dir(pdir)
        cv2.imwrite(str(pdir / "page_raw.png"), img)
        pages.append({"page": 0, "width": img.shape[1], "height": img.shape[0], "source": "image"})
    else:
        doc = fitz.open(pdf_path)
        for i, page in enumerate(doc):
            pdir = Path(run_dir) / f"page_{i}"
            clear_dir(pdir)
            pix = page.get_pixmap(dpi=dpi)
            pix.save(str(pdir / "page_raw.png"))
            pages.append({"page": i, "width": pix.width, "height": pix.height, "pdf_rotation": page.rotation})
    save_json({"source": pdf_path.name, "dpi": dpi, "n_pages": len(pages), "pages": pages}, Path(run_dir) / "render.json")
    return pages

