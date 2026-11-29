#!/usr/bin/env python3
"""
Convert MINOR_PROJECT_REPORT.md to a beautifully styled Microsoft Word (.docx) document.
Applies NIT Uttarakhand institutional styling:
- Font: Times New Roman
- Body: 12pt, 1.3 line spacing
- Headings: 18pt / 14pt / 12.5pt bold
- Tables: Styled borders and centered headers
- Code Blocks / ASCII Diagrams: Consolas 9.0pt
- Proper Page Breaks for Front Matter and Chapters
"""

import re
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

def sanitize_text(text: str) -> str:
    """Strip XML-incompatible control characters."""
    if not text:
        return ''
    return "".join(ch for ch in text if ch in ('\t', '\n', '\r') or ord(ch) >= 32)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def set_cell_background(cell, color_hex):
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)

def convert_md_to_docx(md_path: Path, docx_path: Path):
    doc = docx.Document()

    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1.0)

    style_normal = doc.styles['Normal']
    style_normal.font.name = 'Times New Roman'
    style_normal.font.size = Pt(12)
    style_normal.font.color.rgb = RGBColor(0x20, 0x20, 0x20)
    style_normal.paragraph_format.line_spacing = 1.3
    style_normal.paragraph_format.space_after = Pt(4)

    with open(md_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    in_table = False
    table_lines = []
    in_code_block = False
    code_lines = []

    def flush_table():
        nonlocal in_table, table_lines
        if not table_lines:
            return
        rows_data = []
        for line in table_lines:
            line_str = line.strip()
            if line_str.startswith('|') and line_str.endswith('|'):
                cells = [c.strip() for c in line_str[1:-1].split('|')]
                if all(re.match(r'^:?-+:?$', c) for c in cells if c):
                    continue
                rows_data.append(cells)
            elif line_str.startswith('+') and line_str.endswith('+'):
                continue
            elif '|' in line_str:
                cells = [c.strip() for c in line_str.strip('|').split('|')]
                rows_data.append(cells)

        if rows_data:
            num_cols = max(len(r) for r in rows_data)
            table = doc.add_table(rows=len(rows_data), cols=num_cols)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = True

            for r_idx, row in enumerate(rows_data):
                for c_idx, cell_value in enumerate(row):
                    if c_idx < num_cols:
                        cell = table.cell(r_idx, c_idx)
                        cell.text = sanitize_text(cell_value)
                        set_cell_margins(cell, top=80, bottom=80, left=120, right=120)
                        
                        p = cell.paragraphs[0]
                        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                        p.paragraph_format.space_after = Pt(2)
                        p.paragraph_format.space_before = Pt(2)
                        for run in p.runs:
                            run.font.name = 'Times New Roman'
                            if r_idx == 0:
                                run.font.bold = True
                                run.font.size = Pt(10.5)
                            else:
                                run.font.size = Pt(10)
                        
                        if r_idx == 0:
                            set_cell_background(cell, "EAECEF")
                        elif r_idx % 2 == 1:
                            set_cell_background(cell, "F9FAFB")

            doc.add_paragraph()
        table_lines = []
        in_table = False

    def flush_code():
        nonlocal in_code_block, code_lines
        if not code_lines:
            return
        code_text = "".join(code_lines)
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.2)
        p.paragraph_format.right_indent = Inches(0.2)
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.05
        run = p.add_run(sanitize_text(code_text))
        run.font.name = 'Consolas'
        run.font.size = Pt(9.0)
        run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
        code_lines = []
        in_code_block = False

    for line in lines:
        stripped = line.strip()

        # Handle Code Blocks
        if stripped.startswith('```'):
            if in_code_block:
                flush_code()
            else:
                if in_table:
                    flush_table()
                in_code_block = True
            continue

        if in_code_block:
            code_lines.append(line)
            continue

        # Handle Tables
        if stripped.startswith('|') or (stripped.startswith('+') and '-+' in stripped):
            in_table = True
            table_lines.append(line)
            continue
        elif in_table:
            flush_table()

        # Handle Page Breaks
        if stripped == '---':
            doc.add_page_break()
            continue

        # Handle Headings
        if stripped.startswith('# '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.keep_with_next = True
            run = p.add_run(sanitize_text(stripped[2:]))
            run.font.name = 'Times New Roman'
            run.font.size = Pt(18)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
            if any(term in stripped for term in ['DECLARATION', 'CERTIFICATE', 'ACKNOWLEDGEMENT', 'ABSTRACT', 'TABLE OF CONTENTS', 'CHAPTER']):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            continue

        if stripped.startswith('## '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            run = p.add_run(sanitize_text(stripped[3:]))
            run.font.name = 'Times New Roman'
            run.font.size = Pt(14)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)
            continue

        if stripped.startswith('### '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            run = p.add_run(sanitize_text(stripped[4:]))
            run.font.name = 'Times New Roman'
            run.font.size = Pt(12.5)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0x37, 0x41, 0x51)
            continue

        # Bullet points
        if stripped.startswith('- ') or stripped.startswith('* '):
            p = doc.add_paragraph(style='List Bullet')
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.25
            content = stripped[2:]
            
            parts = re.split(r'(\*\*.*?\*\*)', content)
            for part in parts:
                if part.startswith('**') and part.endswith('**'):
                    r = p.add_run(sanitize_text(part[2:-2]))
                    r.font.bold = True
                else:
                    p.add_run(sanitize_text(part))
            continue

        # Numbered list
        num_match = re.match(r'^(\d+)\.\s+(.*)', stripped)
        if num_match:
            p = doc.add_paragraph(style='List Number')
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.25
            content = num_match.group(2)
            parts = re.split(r'(\*\*.*?\*\*)', content)
            for part in parts:
                if part.startswith('**') and part.endswith('**'):
                    r = p.add_run(sanitize_text(part[2:-2]))
                    r.font.bold = True
                else:
                    p.add_run(sanitize_text(part))
            continue

        # Empty lines
        if not stripped:
            continue

        # Normal Paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.3
        
        parts = re.split(r'(\*\*.*?\*\*|\*.*?\*)', stripped)
        for part in parts:
            if part.startswith('**') and part.endswith('**'):
                r = p.add_run(sanitize_text(part[2:-2]))
                r.font.bold = True
            elif part.startswith('*') and part.endswith('*'):
                r = p.add_run(sanitize_text(part[1:-1]))
                r.font.italic = True
            else:
                p.add_run(sanitize_text(part))

    if in_table:
        flush_table()
    if in_code_block:
        flush_code()

    doc.save(str(docx_path))
    print(f"Successfully generated: {docx_path}")

if __name__ == '__main__':
    md = Path('MINOR_PROJECT_REPORT.md')
    docx_out = Path('MINOR_PROJECT_REPORT.docx')
    convert_md_to_docx(md, docx_out)
