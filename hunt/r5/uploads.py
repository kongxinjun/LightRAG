"""Upload real and broken files through /documents/upload and watch the server.

    .venv/bin/python hunt/r5/uploads.py --base http://127.0.0.1:19656 --pid <pid> \
        --input-dir /tmp/lightrag-r5/up/inputs --out /tmp/lightrag-r5/uploads.jsonl

Each case is uploaded alone, the pipeline is awaited (bounded), and the row
records: HTTP answer, final doc status and error, wall time, server RSS / fd
delta, files left in INPUT_DIR (and its __parsed__ tree) and new temp files.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_model import Api  # noqa: E402

TEXT = "Alice Chen hired Bob Rivera to lead Project Atlas in Osaka. Acme Corp invested in Zephyr Labs."


def rss_kb(pid: int) -> int:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def peak_children(pid: int) -> list[str]:
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    return out


def fds(pid: int) -> int:
    out = subprocess.run(["lsof", "-p", str(pid)], capture_output=True, text=True).stdout
    return max(0, len(out.splitlines()) - 1)


# ---------------- generators ----------------

def docx_good(nested: bool = True, merged: bool = True) -> bytes:
    import docx

    d = docx.Document()
    d.add_heading("Quarterly Report", 1)
    d.add_paragraph(TEXT)
    t = d.add_table(rows=3, cols=3)
    for i in range(3):
        for j in range(3):
            t.cell(i, j).text = f"r{i}c{j} Acme Corp"
    if merged:
        t.cell(0, 0).merge(t.cell(0, 1))
        t.cell(1, 2).merge(t.cell(2, 2))
    if nested:
        inner = t.cell(2, 0).add_table(rows=2, cols=2)
        for i in range(2):
            for j in range(2):
                inner.cell(i, j).text = f"inner{i}{j} Zephyr Labs"
        deeper = inner.cell(1, 1).add_table(rows=1, cols=1)
        deeper.cell(0, 0).text = "deepest Orion Bank"
    d.add_paragraph("Closing: Erin Walsh signed in Lisbon.")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def docx_deep_nesting(depth: int) -> bytes:
    import docx

    d = docx.Document()
    d.add_paragraph(TEXT)
    t = d.add_table(rows=1, cols=1)
    cell = t.cell(0, 0)
    for k in range(depth):
        cell.text = f"level {k}"
        inner = cell.add_table(rows=1, cols=1)
        cell = inner.cell(0, 0)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def zip_replace(data: bytes, name: str, payload: bytes) -> bytes:
    src = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in src.infolist():
            z.writestr(item, payload if item.filename == name else src.read(item.filename))
    return out.getvalue()


def docx_bomb(mb: int) -> bytes:
    body = b'<w:p><w:r><w:t>' + b"A" * 1000 + b'</w:t></w:r></w:p>'
    doc = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        + body * (mb * 1000)
        + b"</w:body></w:document>"
    )
    return zip_replace(docx_good(False, False), "word/document.xml", doc)


def docx_xxe() -> bytes:
    doc = (
        b'<?xml version="1.0"?><!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/hosts">'
        b'<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;"><!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">'
        b'<!ENTITY e "&c;&c;&c;&c;&c;&c;&c;&c;&c;&c;"><!ENTITY f "&e;&e;&e;&e;&e;&e;&e;&e;&e;&e;"><!ENTITY g "&f;&f;&f;&f;&f;&f;&f;&f;&f;&f;">]>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        b"<w:p><w:r><w:t>hosts: &x; laughs: &g;</w:t></w:r></w:p></w:body></w:document>"
    )
    return zip_replace(docx_good(False, False), "word/document.xml", doc)


def xlsx_good() -> bytes:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["name", "company", "city"])
    ws.append(["Alice Chen", "Acme Corp", "Osaka"])
    ws.append(["Bob Rivera", "Zephyr Labs", "Lisbon"])
    ws.merge_cells("A5:C6")
    ws["A5"] = "merged Orion Bank"
    ws2 = wb.create_sheet("second")
    ws2["B2"] = "=SUM(1,2)"
    ws2["C3"] = "Erin Walsh"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def xlsx_huge_dimension() -> bytes:
    data = xlsx_good()
    src = zipfile.ZipFile(io.BytesIO(data))
    sheet = src.read("xl/worksheets/sheet1.xml")
    import re

    sheet = re.sub(rb'<dimension ref="[^"]*"/>', b'<dimension ref="A1:XFD1048576"/>', sheet)
    return zip_replace(data, "xl/worksheets/sheet1.xml", sheet)


def xlsx_far_cell() -> bytes:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = "Alice Chen"
    ws["XFD1048576"] = "far corner"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def pptx_good() -> bytes:
    from pptx import Presentation
    from pptx.util import Inches

    p = Presentation()
    s = p.slides.add_slide(p.slide_layouts[5])
    s.shapes.title.text = "Acme Corp roadmap"
    tbl = s.shapes.add_table(3, 2, Inches(1), Inches(2), Inches(6), Inches(2)).table
    for i in range(3):
        for j in range(2):
            tbl.cell(i, j).text = f"cell {i}{j} Zephyr Labs | pipe"
    tbl.cell(0, 0).merge(tbl.cell(0, 1))
    s.notes_slide.notes_text_frame.text = "note: Bob Rivera"
    buf = io.BytesIO()
    p.save(buf)
    return buf.getvalue()


def pdf_text(text: str, pages: int = 1, loop: bool = False) -> bytes:
    objs = []
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(pages))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    if loop:
        objs.append(b"<< /Type /Pages /Kids [2 0 R] /Count 1 >>")
    else:
        objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>".encode())
    font_id = 3 + 2 * pages
    for i in range(pages):
        content = f"BT /F1 12 Tf 72 720 Td ({text} page {i}) Tj ET".encode()
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode())
        objs.append(b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + o + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def pdf_encrypted() -> bytes:
    from pypdf import PdfReader, PdfWriter

    w = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf_text(TEXT))))
    w.encrypt("secret")
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def cases() -> list[tuple[str, bytes]]:
    good_docx = docx_good()
    return [
        ("good_nested.docx", good_docx),
        ("good_nested.[legacy].docx", good_docx),
        ("good_nested.[native].docx", good_docx),
        ("deep_nesting_60.docx", docx_deep_nesting(60)),
        ("deep_nesting_60.[legacy].docx", docx_deep_nesting(60)),
        ("truncated.docx", good_docx[: len(good_docx) // 2]),
        ("not_a_zip.docx", b"PK\x03\x04 this is not really a zip" * 10),
        ("missing_document_xml.docx", zip_replace(good_docx, "word/document.xml", b"")),
        ("xxe_billion_laughs.docx", docx_xxe()),
        ("xxe_billion_laughs.[legacy].docx", docx_xxe()),
        ("bomb_100mb.docx", docx_bomb(100)),
        ("good.xlsx", xlsx_good()),
        ("huge_dimension.xlsx", xlsx_huge_dimension()),
        ("far_cell.xlsx", xlsx_far_cell()),
        ("truncated.xlsx", xlsx_good()[:300]),
        ("good.pptx", pptx_good()),
        ("good.[legacy].pptx", pptx_good()),
        ("truncated.pptx", pptx_good()[:500]),
        ("good.pdf", pdf_text(TEXT, pages=3)),
        ("pages_loop.pdf", pdf_text(TEXT, loop=True)),
        ("encrypted.pdf", pdf_encrypted()),
        ("truncated.pdf", pdf_text(TEXT, pages=3)[:200]),
        ("not_pdf.pdf", b"hello, I am text " * 10),
        ("empty.txt", b""),
        ("whitespace.txt", b"   \n\t\n  "),
        ("latin1.txt", "Café Zürich — Alice Chen".encode("latin-1", errors="replace")),
        ("gbk.txt", "北辰科技与张伟签约。Alice Chen".encode("gbk")),
        ("utf16_bom.txt", "﻿Alice Chen hired Bob Rivera.".encode("utf-16")),
        ("nul_bytes.txt", b"Alice Chen\x00\x00 hired\x00 Bob Rivera."),
        ("lone_surrogate.txt", b"Alice \xed\xa0\x80 Chen"),
        ("big_40mb.txt", (TEXT + "\n").encode() * (40 * 1024 * 1024 // (len(TEXT) + 1))),
        ("one_long_line_5mb.txt", b"x" * (5 * 1024 * 1024)),
        ("bad.json", b'{"a": [1, 2,'),
        ("bad.csv", b'a,b\n"unterminated,1\n'),
        ("empty.docx", b""),
        ("empty.pdf", b""),
        ("bad.epub", b"PK\x03\x04garbage"),
        ("bad.odt", b"PK\x03\x04garbage"),
        ("bad.rtf", b"{\\rtf1 {{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{{ unbalanced"),
    ]


def snapshot_dir(p: Path) -> set[str]:
    if not p.exists():
        return set()
    return {str(x.relative_to(p)) for x in p.rglob("*")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--idle-timeout", type=float, default=300)
    args = ap.parse_args()
    api = Api(args.base)
    input_dir = Path(args.input_dir)
    tmp = Path(tempfile.gettempdir())
    for name, data in cases():
        if args.only and args.only not in name:
            continue
        api.wait_idle(args.idle_timeout)
        api.retry_busy(lambda: api.req("DELETE", "/documents"), "clear")
        api.wait_idle(args.idle_timeout)
        before_tmp = {p.name for p in tmp.iterdir()}
        before_in = snapshot_dir(input_dir)
        rss0, fd0 = rss_kb(args.pid), fds(args.pid)
        t = time.time()
        row: dict = {"name": name, "bytes": len(data)}
        try:
            r = api.http.post("/documents/upload", files={"file": (name, data, "application/octet-stream")}, timeout=600)
            row["http"] = r.status_code
            row["resp"] = r.text[:300]
        except httpx.HTTPError as e:
            row["http_error"] = repr(e)[:300]
        peak = rss0
        deadline = time.time() + args.idle_timeout
        idle = False
        while time.time() < deadline:
            peak = max(peak, rss_kb(args.pid))
            p = api.pipeline()
            c = api.counts()
            if not p.get("busy") and not any(c.get(k) for k in ("pending", "parsing", "analyzing", "processing", "preprocessed")):
                idle = True
                break
            time.sleep(0.5)
        row["idle"] = idle
        row["secs"] = round(time.time() - t, 1)
        docs, _ = api.all_docs()
        mine = docs
        row["docs"] = [{"file_path": d.get("file_path"), "status": d["status"], "error": (d.get("error_msg") or "")[:300], "chunks": d.get("chunks_count"), "len": d.get("content_length")} for d in mine]
        row["rss_mb"] = {"before": rss0 // 1024, "peak": peak // 1024, "after": rss_kb(args.pid) // 1024}
        row["fd_delta"] = fds(args.pid) - fd0
        row["new_tmp"] = sorted({p.name for p in tmp.iterdir()} - before_tmp)[:10]
        row["new_inputs"] = sorted(snapshot_dir(input_dir) - before_in)[:20]
        with open(args.out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({k: row[k] for k in ("name", "http", "idle", "secs", "rss_mb", "fd_delta")} | {"docs": [(d["status"], d["error"][:80]) for d in row["docs"]]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
