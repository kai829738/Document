import gc
import inspect
import math
import os
import re
import tempfile
import zipfile
from pathlib import Path

import gradio as gr
import pymupdf
from PIL import Image, ImageOps
from pypdf import PdfReader, PdfWriter

MM_TO_PT = 72.0 / 25.4

PAPER_SIZES_MM = {
    "A4 (210 × 297 mm)": (210.0, 297.0),
    "Letter (215.9 × 279.4 mm)": (215.9, 279.4),
    "Legal (215.9 × 355.6 mm)": (215.9, 355.6),
    "A3 (297 × 420 mm)": (297.0, 420.0),
    "A5 (148 × 210 mm)": (148.0, 210.0),
}

GRID_PORTRAIT = {
    2: (1, 2),
    4: (2, 2),
    6: (2, 3),
    8: (2, 4),
    9: (3, 3),
    12: (3, 4),
    16: (4, 4),
}


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{num_bytes} B"


def _natural_sort_key(path: str):
    parts = re.split(r"(\d+)", Path(path).name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def _sanitize_filename(name: str, default: str, ext: str) -> str:
    clean = re.sub(r"[^\w\-. ]+", "_", (name or "").strip())
    if not clean:
        clean = default
    if not clean.lower().endswith(ext):
        clean += ext
    return clean


# ---------------------------------------------------------------------------
# MicroXerox Logic
# ---------------------------------------------------------------------------


def parse_page_ranges(range_text: str, total_pages: int) -> list[int]:
    """Return 0-based page indices parsed from a string like '1-5, 8, 10-12'."""
    if not range_text or not range_text.strip():
        return list(range(total_pages))

    pages = []
    tokens = re.split(r"[,\s]+", range_text.strip())
    for token in tokens:
        if not token:
            continue
        if "-" in token:
            parts = token.split("-", 1)
            if parts[0].isdigit() and parts[1].isdigit():
                start, end = int(parts[0]), int(parts[1])
                step = 1 if start <= end else -1
                for p in range(start, end + step, step):
                    if 1 <= p <= total_pages:
                        pages.append(p - 1)
        elif token.isdigit():
            p = int(token)
            if 1 <= p <= total_pages:
                pages.append(p - 1)
    return pages


def get_grid(pages_per_sheet: int, orientation: str, booklet_mode: bool) -> tuple[int, int]:
    effective_n = 2 if booklet_mode else int(pages_per_sheet)
    cols, rows = GRID_PORTRAIT[effective_n]
    if orientation == "Landscape":
        cols, rows = rows, cols
    return cols, rows


def build_sheet_groups(
    selected_pages: list[int],
    pages_per_sheet: int,
    booklet_mode: bool,
) -> list[list[int | None]]:
    """Split selected 0-based page indices into sheets (supports saddle-stitch booklet order)."""
    if not selected_pages:
        return []

    if booklet_mode:
        total = math.ceil(len(selected_pages) / 4) * 4
        padded: list[int | None] = list(selected_pages) + [None] * (total - len(selected_pages))
        sheets = []
        for s in range(total // 4):
            front = [padded[total - 1 - 2 * s], padded[2 * s]]
            back = [padded[2 * s + 1], padded[total - 2 - 2 * s]]
            sheets.append(front)
            sheets.append(back)
        return sheets

    n = int(pages_per_sheet)
    return [selected_pages[i : i + n] for i in range(0, len(selected_pages), n)]


def render_sheet_onto_doc(
    out_doc: pymupdf.Document,
    src_doc: pymupdf.Document,
    sheet_pages: list[int | None],
    paper_size: str,
    orientation: str,
    cols: int,
    rows: int,
    reading_order: str,
    margin_mm: float,
    gap_mm: float,
    outline: bool,
    print_page_num: bool,
):
    w_mm, h_mm = PAPER_SIZES_MM[paper_size]
    if orientation == "Landscape":
        w_mm, h_mm = h_mm, w_mm

    sheet_w = w_mm * MM_TO_PT
    sheet_h = h_mm * MM_TO_PT
    out_page = out_doc.new_page(width=sheet_w, height=sheet_h)

    margin_pt = margin_mm * MM_TO_PT
    gap_pt = gap_mm * MM_TO_PT

    usable_w = max(10.0, sheet_w - 2 * margin_pt - (cols - 1) * gap_pt)
    usable_h = max(10.0, sheet_h - 2 * margin_pt - (rows - 1) * gap_pt)
    cell_w = usable_w / cols
    cell_h = usable_h / rows

    inset = 1.0 if outline else 0.0
    font_size = max(5.5, min(8.5, min(cell_w, cell_h) * 0.05))

    for idx, pno in enumerate(sheet_pages):
        if reading_order == "Across rows":
            row = idx // cols
            col = idx % cols
        else:
            col = idx // rows
            row = idx % rows

        if row >= rows or col >= cols:
            continue

        x0 = margin_pt + col * (cell_w + gap_pt)
        y0 = margin_pt + row * (cell_h + gap_pt)
        cell_rect = pymupdf.Rect(x0, y0, x0 + cell_w, y0 + cell_h)

        if pno is not None:
            src_rect = src_doc[pno].rect
            sw, sh = src_rect.width, src_rect.height

            scale_0 = min(cell_w / sw, cell_h / sh)
            scale_90 = min(cell_w / sh, cell_h / sw)
            rotate = 90 if scale_90 > scale_0 * 1.05 else 0

            inner_rect = pymupdf.Rect(
                cell_rect.x0 + inset,
                cell_rect.y0 + inset,
                cell_rect.x1 - inset,
                cell_rect.y1 - inset,
            )
            out_page.show_pdf_page(
                inner_rect,
                src_doc,
                pno,
                rotate=rotate,
                keep_proportion=True,
            )

        if outline:
            out_page.draw_rect(cell_rect, color=(0.72, 0.72, 0.72), width=0.6)

        if print_page_num and pno is not None:
            label = str(pno + 1)
            tw = pymupdf.get_text_length(label, fontname="helv", fontsize=font_size)
            pad = 2.0
            box_w = tw + pad * 2.4
            box_h = font_size + pad * 1.6
            badge = pymupdf.Rect(
                cell_rect.x1 - box_w - 1.5,
                cell_rect.y1 - box_h - 1.5,
                cell_rect.x1 - 1.5,
                cell_rect.y1 - 1.5,
            )
            out_page.draw_rect(badge, color=None, fill=(1, 1, 1), fill_opacity=0.88)
            out_page.insert_text(
                pymupdf.Point(badge.x0 + pad * 1.2, badge.y1 - pad * 1.1),
                label,
                fontname="helv",
                fontsize=font_size,
                color=(0.25, 0.25, 0.25),
            )


def inspect_and_preview(
    pdf_path,
    pages_per_sheet,
    booklet_mode,
    paper_size,
    orientation,
    page_range,
    reading_order,
    margin_mm,
    gap_mm,
    outline,
    print_page_num,
    preview_sheet_num,
):
    hidden_slider = gr.update(maximum=2, value=1, visible=False)

    if not pdf_path:
        return (
            "Upload a PDF to begin.",
            "",
            None,
            "Upload a PDF to preview the sheet layout.",
            hidden_slider,
        )

    try:
        with pymupdf.open(pdf_path) as src_doc:
            if src_doc.needs_pass:
                return (
                    "Encrypted PDF detected (password-protected PDFs are not supported).",
                    "",
                    None,
                    "",
                    hidden_slider,
                )

            total_pages = len(src_doc)
            file_size = format_size(os.path.getsize(pdf_path))
            file_info = f"**{Path(pdf_path).name}** · {total_pages} pages · {file_size}"

            selected_pages = parse_page_ranges(page_range, total_pages)
            if not selected_pages:
                return (
                    file_info,
                    f"0 of {total_pages} pages selected (check your page range).",
                    None,
                    "No valid pages selected.",
                    hidden_slider,
                )

            selection_info = f"{len(selected_pages)} of {total_pages} pages selected."
            if booklet_mode:
                selection_info += " *(Booklet mode uses 2 pages per side in fold-and-staple order)*"

            cols, rows = get_grid(pages_per_sheet, orientation, booklet_mode)
            sheets = build_sheet_groups(selected_pages, pages_per_sheet, booklet_mode)
            total_sheets = len(sheets)

            sheet_idx = max(1, min(int(preview_sheet_num or 1), total_sheets)) - 1
            current_sheet = sheets[sheet_idx]

            with pymupdf.open() as preview_doc:
                render_sheet_onto_doc(
                    preview_doc,
                    src_doc,
                    current_sheet,
                    paper_size,
                    orientation,
                    cols,
                    rows,
                    reading_order,
                    margin_mm,
                    gap_mm,
                    outline,
                    print_page_num,
                )
                pix = preview_doc[0].get_pixmap(dpi=100)
                preview_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            paper_label = paper_size.split(" ")[0]
            shown_nums = ", ".join(str(p + 1) if p is not None else "Blank" for p in current_sheet)
            summary = (
                f"**{paper_label} {orientation.lower()} · {cols}×{rows}** &nbsp;|&nbsp; "
                f"Sheet {sheet_idx + 1} of {total_sheets} (Pages: {shown_nums}) &nbsp;|&nbsp; "
                f"**{len(selected_pages)} pages → {total_sheets} sheet{'s' if total_sheets != 1 else ''}**"
            )

            slider_update = gr.update(
                maximum=max(2, total_sheets),
                value=sheet_idx + 1,
                visible=total_sheets > 1,
            )

            return (
                file_info,
                selection_info,
                preview_img,
                summary,
                slider_update,
            )
    except Exception as e:
        return f"Error reading PDF: {e}", "", None, "", hidden_slider


def create_micro_xerox_pdf(
    pdf_path,
    quality,
    pages_per_sheet,
    booklet_mode,
    paper_size,
    orientation,
    page_range,
    reading_order,
    margin_mm,
    gap_mm,
    outline,
    print_page_num,
):
    if not pdf_path:
        raise gr.Error("Please upload a PDF first.")

    with pymupdf.open(pdf_path) as src_doc:
        if src_doc.needs_pass:
            raise gr.Error("This PDF is password-protected.")

        selected_pages = parse_page_ranges(page_range, len(src_doc))
        if not selected_pages:
            raise gr.Error("No valid pages selected. Check 'Pages to include'.")

        cols, rows = get_grid(pages_per_sheet, orientation, booklet_mode)
        sheets = build_sheet_groups(selected_pages, pages_per_sheet, booklet_mode)

        with pymupdf.open() as out_doc:
            for sheet_pages in sheets:
                render_sheet_onto_doc(
                    out_doc,
                    src_doc,
                    sheet_pages,
                    paper_size,
                    orientation,
                    cols,
                    rows,
                    reading_order,
                    margin_mm,
                    gap_mm,
                    outline,
                    print_page_num,
                )

            if hasattr(out_doc, "rewrite_images"):
                if quality == "High":
                    out_doc.rewrite_images(
                        dpi_threshold=150, dpi_target=120, quality=72, lossless=False
                    )
                elif quality == "Very high":
                    out_doc.rewrite_images(
                        dpi_threshold=240, dpi_target=200, quality=88, lossless=False
                    )

            stem = Path(pdf_path).stem
            suffix = "booklet" if booklet_mode else f"{int(pages_per_sheet)}up"
            out_dir = tempfile.mkdtemp(prefix="microxerox_")
            out_path = os.path.join(out_dir, f"{stem}_microxerox_{suffix}.pdf")
            out_doc.save(out_path, garbage=4, deflate=True, clean=True)

    out_size = format_size(os.path.getsize(out_path))
    status = (
        f"Ready! Created **{Path(out_path).name}** ({out_size}) — "
        f"{len(selected_pages)} pages arranged onto {len(sheets)} sheet(s)."
    )
    gc.collect()
    return out_path, status


# ---------------------------------------------------------------------------
# Shared Ordered File List Helpers (Used by Merge PDFs & Images → PDF)
# ---------------------------------------------------------------------------


def _build_order_ui(
    file_list: list[str],
    selected_idx: int = 0,
    empty_msg: str = "Upload files to set their order.",
    item_label: str = "file",
):
    if not file_list:
        return gr.update(choices=[], value=None, visible=False), empty_msg

    total_bytes = sum(os.path.getsize(p) for p in file_list if os.path.exists(p))
    choices = [(f"{i + 1}. {Path(p).name}", str(i)) for i, p in enumerate(file_list)]
    clamped = max(0, min(selected_idx, len(file_list) - 1))
    summary = (
        f"**{len(file_list)} {item_label}(s) queued** · {format_size(total_bytes)} total. "
        "Select a file to move or remove it."
    )
    return gr.update(choices=choices, value=str(clamped), visible=True), summary


def _sync_ordered_files(
    uploaded_files,
    current_order,
    empty_msg: str,
    item_label: str,
    auto_sort_initial: bool = False,
):
    uploaded = uploaded_files or []
    existing = current_order or []

    if auto_sort_initial and not existing and uploaded:
        new_order = sorted(uploaded, key=_natural_sort_key)
    else:
        uploaded_set = set(uploaded)
        new_order = [p for p in existing if p in uploaded_set]
        existing_set = set(new_order)
        for p in uploaded:
            if p not in existing_set:
                new_order.append(p)

    radio_update, summary = _build_order_ui(new_order, 0, empty_msg, item_label)
    return new_order, radio_update, summary


def _move_ordered_file(current_order, selected_value, delta: int, empty_msg: str, item_label: str):
    files = list(current_order or [])
    if not files or selected_value is None:
        radio_update, summary = _build_order_ui(files, 0, empty_msg, item_label)
        return files, radio_update, summary

    idx = int(selected_value)
    new_idx = idx + delta
    if 0 <= idx < len(files) and 0 <= new_idx < len(files):
        files[idx], files[new_idx] = files[new_idx], files[idx]
        idx = new_idx

    radio_update, summary = _build_order_ui(files, idx, empty_msg, item_label)
    return files, radio_update, summary


def _remove_ordered_file(current_order, selected_value, empty_msg: str, item_label: str):
    files = list(current_order or [])
    if not files or selected_value is None:
        radio_update, summary = _build_order_ui(files, 0, empty_msg, item_label)
        return files, radio_update, summary

    idx = int(selected_value)
    if 0 <= idx < len(files):
        files.pop(idx)

    radio_update, summary = _build_order_ui(files, max(0, idx - 1), empty_msg, item_label)
    return files, radio_update, summary


def _sort_ordered_files_az(current_order, empty_msg: str, item_label: str):
    files = sorted(list(current_order or []), key=_natural_sort_key)
    radio_update, summary = _build_order_ui(files, 0, empty_msg, item_label)
    return files, radio_update, summary


# ---------------------------------------------------------------------------
# PDF Merger Logic
# ---------------------------------------------------------------------------

MERGE_EMPTY_MSG = "Upload 2 or more PDF files to set their exact merge order."


def merge_pdfs(ordered_files, output_name):
    files = ordered_files or []
    if len(files) < 2:
        raise gr.Error("Please upload at least 2 PDF files to merge.")

    clean_name = _sanitize_filename(output_name, "merged.pdf", ".pdf")
    merger = PdfWriter()
    total_pages = 0

    try:
        for filepath in files:
            reader = PdfReader(filepath)
            if reader.is_encrypted:
                raise gr.Error(
                    f"'{Path(filepath).name}' is password-protected and cannot be merged."
                )
            total_pages += len(reader.pages)
            merger.append(reader)

        out_dir = tempfile.mkdtemp(prefix="pdfmerge_")
        out_path = os.path.join(out_dir, clean_name)
        with open(out_path, "wb") as f:
            merger.write(f)
    finally:
        merger.close()

    out_size = format_size(os.path.getsize(out_path))
    status = (
        f"Ready! Merged **{len(files)} files** ({total_pages} pages total) into "
        f"**{clean_name}** ({out_size})."
    )
    gc.collect()
    return out_path, status, gr.update(interactive=True)


def send_pdf_to_microxerox(pdf_path):
    if not pdf_path:
        raise gr.Error("Generate a PDF first.")
    return pdf_path, gr.update(selected="microxerox")


# ---------------------------------------------------------------------------
# Images <-> PDF Logic (Tab 3)
# ---------------------------------------------------------------------------

IMG_EMPTY_MSG = "Upload images to convert them into a single PDF (sorted naturally by filename)."


def convert_images_to_pdf(ordered_images, output_name):
    files = ordered_images or []
    if not files:
        raise gr.Error("Please upload at least 1 image.")

    clean_name = _sanitize_filename(output_name, "combined_images.pdf", ".pdf")
    out_dir = tempfile.mkdtemp(prefix="img2pdf_")
    out_path = os.path.join(out_dir, clean_name)

    images = []
    try:
        for filepath in files:
            with Image.open(filepath) as img:
                img = ImageOps.exif_transpose(img)
                images.append(img.convert("RGB"))

        images[0].save(out_path, save_all=True, append_images=images[1:])
    except Exception as e:
        raise gr.Error(f"Error converting images to PDF: {e}")
    finally:
        for img in images:
            img.close()

    out_size = format_size(os.path.getsize(out_path))
    status = (
        f"Ready! Combined **{len(files)} image(s)** into "
        f"**{clean_name}** ({out_size})."
    )
    gc.collect()
    return out_path, status, gr.update(interactive=True)


def convert_pdf_to_images_zip(pdf_path, dpi, img_format, zip_filename):
    if not pdf_path:
        raise gr.Error("Please upload a PDF first.")

    clean_name = _sanitize_filename(zip_filename, "pdf_pages.zip", ".zip")
    ext = "png" if img_format == "PNG" else "jpg"

    out_dir = tempfile.mkdtemp(prefix="pdf2img_")
    zip_path = os.path.join(out_dir, clean_name)

    with pymupdf.open(pdf_path) as doc:
        if doc.needs_pass:
            raise gr.Error("This PDF is password-protected.")

        total_pages = len(doc)
        if total_pages == 0:
            raise gr.Error("This PDF contains no pages.")

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, page in enumerate(doc, start=1):
                pix = page.get_pixmap(dpi=int(dpi), alpha=False)
                img_name = f"page_{i:03d}.{ext}"
                img_path = os.path.join(out_dir, img_name)
                pix.save(img_path)
                zf.write(img_path, img_name)
                os.remove(img_path)

    out_size = format_size(os.path.getsize(zip_path))
    status = (
        f"Ready! Converted **{total_pages} page(s)** to {img_format} at {int(dpi)} DPI "
        f"into **{clean_name}** ({out_size})."
    )
    gc.collect()
    return zip_path, status


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

custom_css = """
.gradio-container { max-width: 1120px !important; margin: auto !important; }
.preview-box img { border-radius: 8px; box-shadow: 0 4px 14px rgba(0,0,0,0.12); }
"""
theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")

use_launch_theme = "theme" in inspect.signature(gr.Blocks.launch).parameters
blocks_kwargs = {
    "title": "MicroXerox, PDF Merger & Image Converter",
    "delete_cache": (1800, 1800),
}
if not use_launch_theme:
    blocks_kwargs.update({"theme": theme, "css": custom_css})

with gr.Blocks(**blocks_kwargs) as demo:
    gr.Markdown(
        "# MicroXerox & PDF Toolkit\n"
        "Arrange 2–16 pages per sheet for mini printing, merge PDFs in exact order, "
        "or convert between images and PDF."
    )

    with gr.Tabs() as main_tabs:
        # ---- TAB 1: MICROXEROX ----
        with gr.Tab("MicroXerox & Mini Print", id="microxerox"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    pdf_input = gr.File(
                        label="Choose a PDF",
                        file_types=[".pdf"],
                        type="filepath",
                    )
                    file_info_md = gr.Markdown("Upload a PDF to begin.")

                    quality = gr.Radio(
                        choices=["Original", "High", "Very high"],
                        value="Original",
                        label="Quality",
                        info="Original: lossless print quality | High: smaller file, sharp text | Very high: near-original",
                    )

                    pages_per_sheet = gr.Radio(
                        choices=[2, 4, 6, 8, 9, 12, 16],
                        value=4,
                        label="Pages per sheet",
                    )

                    booklet_mode = gr.Checkbox(
                        value=False,
                        label="Booklet mode",
                        info="Fold-and-staple page order. Print double-sided, fold once, staple the spine.",
                    )

                    paper_size = gr.Dropdown(
                        choices=list(PAPER_SIZES_MM.keys()),
                        value="A4 (210 × 297 mm)",
                        label="Paper size",
                    )

                    orientation = gr.Radio(
                        choices=["Portrait", "Landscape"],
                        value="Portrait",
                        label="Sheet orientation",
                    )

                    page_range = gr.Textbox(
                        label="Pages to include",
                        placeholder="Leave empty for all pages, or e.g. 1-20, 25, 40-48",
                    )
                    selection_info_md = gr.Markdown("")

                    reading_order = gr.Radio(
                        choices=["Across rows", "Down columns"],
                        value="Across rows",
                        label="Reading order",
                    )

                    margin_mm = gr.Slider(0, 25, value=8, step=1, label="Sheet margin (mm)")
                    gap_mm = gr.Slider(0, 15, value=4, step=1, label="Gap between pages (mm)")

                    with gr.Group():
                        gr.Markdown("**Marks**")
                        outline = gr.Checkbox(
                            value=True,
                            label="Outline each page",
                            info="Thin border so pages stay visually separate and cut cleanly.",
                        )
                        print_page_num = gr.Checkbox(
                            value=True,
                            label="Print the original page number",
                            info="Drawn as crisp vector text in the corner of each page.",
                        )

                with gr.Column(scale=6):
                    gr.Markdown("### Sheet Preview")
                    preview_summary = gr.Markdown("Upload a PDF to preview the sheet layout.")
                    preview_image = gr.Image(
                        label="Preview",
                        type="pil",
                        interactive=False,
                        elem_classes=["preview-box"],
                    )
                    preview_sheet_num = gr.Slider(
                        minimum=1,
                        maximum=2,
                        step=1,
                        value=1,
                        visible=False,
                        label="Preview sheet number",
                    )

                    convert_btn = gr.Button("Create mini print PDF", variant="primary", size="lg")
                    status_md = gr.Markdown("")
                    pdf_output = gr.File(label="Download Mini Print PDF", interactive=False)

        # ---- TAB 2: MERGE PDFS ----
        with gr.Tab("Merge PDFs", id="merge"):
            merge_state = gr.State([])

            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    merge_upload = gr.File(
                        label="Upload PDF files",
                        file_count="multiple",
                        file_types=[".pdf"],
                        type="filepath",
                    )
                    merge_order_info = gr.Markdown(MERGE_EMPTY_MSG)
                    merge_order_radio = gr.Radio(
                        choices=[],
                        label="Merge order (top to bottom)",
                        visible=False,
                    )
                    with gr.Row():
                        up_btn = gr.Button("Move Up", size="sm")
                        down_btn = gr.Button("Move Down", size="sm")
                        sort_btn = gr.Button("Sort A–Z", size="sm")
                        remove_btn = gr.Button("Remove", variant="stop", size="sm")

                with gr.Column(scale=5):
                    merged_filename = gr.Textbox(
                        label="Output filename",
                        value="merged.pdf",
                        placeholder="merged.pdf",
                    )
                    merge_btn = gr.Button("Merge PDFs", variant="primary", size="lg")
                    merge_status = gr.Markdown("")
                    merge_output = gr.File(label="Download Merged PDF", interactive=False)
                    send_to_micro_btn = gr.Button(
                        "Send merged PDF to MicroXerox",
                        variant="secondary",
                        interactive=False,
                    )

        # ---- TAB 3: IMAGES <-> PDF ----
        with gr.Tab("Images ↔ PDF", id="img_pdf"):
            img_state = gr.State([])

            with gr.Row(equal_height=False):
                # Left column: Images -> PDF
                with gr.Column(scale=5):
                    gr.Markdown("### Images → PDF")
                    img_upload = gr.File(
                        label="Upload images",
                        file_count="multiple",
                        file_types=[".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"],
                        type="filepath",
                    )
                    img_order_info = gr.Markdown(IMG_EMPTY_MSG)
                    img_order_radio = gr.Radio(
                        choices=[],
                        label="Page order (top to bottom)",
                        visible=False,
                    )
                    with gr.Row():
                        img_up_btn = gr.Button("Move Up", size="sm")
                        img_down_btn = gr.Button("Move Down", size="sm")
                        img_sort_btn = gr.Button("Sort A–Z", size="sm")
                        img_remove_btn = gr.Button("Remove", variant="stop", size="sm")

                    img_pdf_filename = gr.Textbox(
                        label="Output PDF filename",
                        value="combined_images.pdf",
                        placeholder="combined_images.pdf",
                    )
                    img_to_pdf_btn = gr.Button("Convert Images to PDF", variant="primary", size="lg")
                    img_to_pdf_status = gr.Markdown("")
                    img_to_pdf_output = gr.File(label="Download PDF", interactive=False)
                    send_img_pdf_to_micro_btn = gr.Button(
                        "Send PDF to MicroXerox",
                        variant="secondary",
                        interactive=False,
                    )

                # Right column: PDF -> Images (ZIP)
                with gr.Column(scale=5):
                    gr.Markdown("### PDF → Images (ZIP)")
                    pdf2img_input = gr.File(
                        label="Upload a PDF",
                        file_types=[".pdf"],
                        type="filepath",
                    )
                    pdf2img_dpi = gr.Slider(
                        minimum=72,
                        maximum=300,
                        value=200,
                        step=10,
                        label="Image resolution (DPI)",
                        info="Higher DPI = sharper images and larger ZIP file.",
                    )
                    pdf2img_format = gr.Radio(
                        choices=["PNG", "JPG"],
                        value="PNG",
                        label="Image format",
                    )
                    pdf2img_filename = gr.Textbox(
                        label="Output ZIP filename",
                        value="pdf_pages.zip",
                        placeholder="pdf_pages.zip",
                    )
                    pdf_to_img_btn = gr.Button(
                        "Convert PDF to Images (ZIP)", variant="primary", size="lg"
                    )
                    pdf_to_img_status = gr.Markdown("")
                    pdf_to_img_output = gr.File(label="Download Images ZIP", interactive=False)

    # ---- MicroXerox Events ----
    layout_controls = [
        pdf_input,
        pages_per_sheet,
        booklet_mode,
        paper_size,
        orientation,
        page_range,
        reading_order,
        margin_mm,
        gap_mm,
        outline,
        print_page_num,
    ]
    preview_inputs = layout_controls + [preview_sheet_num]
    preview_outputs = [
        file_info_md,
        selection_info_md,
        preview_image,
        preview_summary,
        preview_sheet_num,
    ]

    instant_controls = [
        pdf_input,
        pages_per_sheet,
        booklet_mode,
        paper_size,
        orientation,
        page_range,
        reading_order,
        outline,
        print_page_num,
    ]
    for ctrl in instant_controls:
        ctrl.change(
            fn=inspect_and_preview,
            inputs=preview_inputs,
            outputs=preview_outputs,
        )

    for slider in (margin_mm, gap_mm, preview_sheet_num):
        slider.release(
            fn=inspect_and_preview,
            inputs=preview_inputs,
            outputs=preview_outputs,
        )

    convert_btn.click(
        fn=create_micro_xerox_pdf,
        inputs=layout_controls[:1] + [quality] + layout_controls[1:],
        outputs=[pdf_output, status_md],
        concurrency_id="pdf_cpu",
    )

    # ---- Merge Events ----
    merge_upload.change(
        fn=lambda up, cur: _sync_ordered_files(up, cur, MERGE_EMPTY_MSG, "PDF"),
        inputs=[merge_upload, merge_state],
        outputs=[merge_state, merge_order_radio, merge_order_info],
    )

    up_btn.click(
        fn=lambda files, sel: _move_ordered_file(files, sel, -1, MERGE_EMPTY_MSG, "PDF"),
        inputs=[merge_state, merge_order_radio],
        outputs=[merge_state, merge_order_radio, merge_order_info],
    )

    down_btn.click(
        fn=lambda files, sel: _move_ordered_file(files, sel, 1, MERGE_EMPTY_MSG, "PDF"),
        inputs=[merge_state, merge_order_radio],
        outputs=[merge_state, merge_order_radio, merge_order_info],
    )

    sort_btn.click(
        fn=lambda files: _sort_ordered_files_az(files, MERGE_EMPTY_MSG, "PDF"),
        inputs=[merge_state],
        outputs=[merge_state, merge_order_radio, merge_order_info],
    )

    remove_btn.click(
        fn=lambda files, sel: _remove_ordered_file(files, sel, MERGE_EMPTY_MSG, "PDF"),
        inputs=[merge_state, merge_order_radio],
        outputs=[merge_state, merge_order_radio, merge_order_info],
    )

    merge_btn.click(
        fn=merge_pdfs,
        inputs=[merge_state, merged_filename],
        outputs=[merge_output, merge_status, send_to_micro_btn],
        concurrency_id="pdf_cpu",
    )

    send_to_micro_btn.click(
        fn=send_pdf_to_microxerox,
        inputs=[merge_output],
        outputs=[pdf_input, main_tabs],
    )

    # ---- Tab 3: Images <-> PDF Events ----
    img_upload.change(
        fn=lambda up, cur: _sync_ordered_files(
            up, cur, IMG_EMPTY_MSG, "image", auto_sort_initial=True
        ),
        inputs=[img_upload, img_state],
        outputs=[img_state, img_order_radio, img_order_info],
    )

    img_up_btn.click(
        fn=lambda files, sel: _move_ordered_file(files, sel, -1, IMG_EMPTY_MSG, "image"),
        inputs=[img_state, img_order_radio],
        outputs=[img_state, img_order_radio, img_order_info],
    )

    img_down_btn.click(
        fn=lambda files, sel: _move_ordered_file(files, sel, 1, IMG_EMPTY_MSG, "image"),
        inputs=[img_state, img_order_radio],
        outputs=[img_state, img_order_radio, img_order_info],
    )

    img_sort_btn.click(
        fn=lambda files: _sort_ordered_files_az(files, IMG_EMPTY_MSG, "image"),
        inputs=[img_state],
        outputs=[img_state, img_order_radio, img_order_info],
    )

    img_remove_btn.click(
        fn=lambda files, sel: _remove_ordered_file(files, sel, IMG_EMPTY_MSG, "image"),
        inputs=[img_state, img_order_radio],
        outputs=[img_state, img_order_radio, img_order_info],
    )

    img_to_pdf_btn.click(
        fn=convert_images_to_pdf,
        inputs=[img_state, img_pdf_filename],
        outputs=[img_to_pdf_output, img_to_pdf_status, send_img_pdf_to_micro_btn],
        concurrency_id="pdf_cpu",
    )

    send_img_pdf_to_micro_btn.click(
        fn=send_pdf_to_microxerox,
        inputs=[img_to_pdf_output],
        outputs=[pdf_input, main_tabs],
    )

    pdf_to_img_btn.click(
        fn=convert_pdf_to_images_zip,
        inputs=[pdf2img_input, pdf2img_dpi, pdf2img_format, pdf2img_filename],
        outputs=[pdf_to_img_output, pdf_to_img_status],
        concurrency_id="pdf_cpu",
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    launch_kwargs = {
        "server_name": "0.0.0.0",
        "server_port": port,
        "share": False,
    }
    if use_launch_theme:
        launch_kwargs.update({"theme": theme, "css": custom_css})

    demo.queue(default_concurrency_limit=1, max_size=10)
    demo.launch(**launch_kwargs)
