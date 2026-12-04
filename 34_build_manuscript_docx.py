from pathlib import Path
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / 'journal_of_cheminformatics_submission'


def set_font(run, name='Times New Roman', size=11, bold=None, italic=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn('w:ascii'), name)
    run._element.get_or_add_rPr().rFonts.set(qn('w:hAnsi'), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld = OxmlElement('w:fldSimple')
    fld.set(qn('w:instr'), 'PAGE')
    run._r.addnext(fld)


def add_line_numbering(section):
    sectPr = section._sectPr
    ln = OxmlElement('w:lnNumType')
    ln.set(qn('w:countBy'), '1')
    ln.set(qn('w:restart'), 'continuous')
    ln.set(qn('w:distance'), '360')
    sectPr.append(ln)


def configure(doc):
    sec = doc.sections[0]
    sec.top_margin = Inches(.85)
    sec.bottom_margin = Inches(.85)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    add_line_numbering(sec)
    page_number(sec.footer.paragraphs[0])

    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal._element.rPr.rFonts.set(qn('w:ascii'), 'Times New Roman')
    normal._element.rPr.rFonts.set(qn('w:hAnsi'), 'Times New Roman')
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 2.0
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.widow_control = True

    title = doc.styles['Title']
    title.font.name = 'Arial'
    title._element.rPr.rFonts.set(qn('w:ascii'), 'Arial')
    title._element.rPr.rFonts.set(qn('w:hAnsi'), 'Arial')
    title.font.size = Pt(17)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.paragraph_format.space_after = Pt(16)
    ppr = title._element.get_or_add_pPr()
    for child in list(ppr):
        if child.tag == qn('w:pBdr'):
            ppr.remove(child)

    for style_name, size in [('Heading 1', 13), ('Heading 2', 11.5), ('Heading 3', 11)]:
        st = doc.styles[style_name]
        st.font.name = 'Arial'
        st._element.rPr.rFonts.set(qn('w:ascii'), 'Arial')
        st._element.rPr.rFonts.set(qn('w:hAnsi'), 'Arial')
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.space_before = Pt(12)
        st.paragraph_format.space_after = Pt(5)


def add_inline(paragraph, text):
    parts = re.split(r'(\*\*.*?\*\*|(?<!\*)\*[^*]+?\*(?!\*)|`.*?`)', text)
    for part in parts:
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            r = paragraph.add_run(part[2:-2]); set_font(r, bold=True)
        elif part.startswith('*') and part.endswith('*'):
            r = paragraph.add_run(part[1:-1]); set_font(r, italic=True)
        elif part.startswith('`') and part.endswith('`'):
            r = paragraph.add_run(part[1:-1]); set_font(r, name='Courier New', size=9.5)
        else:
            r = paragraph.add_run(part); set_font(r)


def markdown_to_docx(md_path, out_path, append_md_path=None):
    doc = Document()
    configure(doc)
    lines = md_path.read_text(encoding='utf-8').splitlines()
    if append_md_path is not None:
        appended = append_md_path.read_text(encoding='utf-8').splitlines()
        if appended and appended[0].startswith('# '):
            appended = appended[1:]
        lines += ['', '## Figure legends'] + appended
    in_refs = False
    # Only the main manuscript has centered author/affiliation front matter.
    # Standalone legend files should render inline Markdown immediately.
    in_front_matter = not md_path.name.startswith('FINAL_SUPPLEMENTARY_')
    for line in lines:
        line = line.rstrip()
        if not line:
            continue
        if line.startswith('# '):
            p = doc.add_paragraph(style='Title')
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(line[2:]); set_font(r, name='Arial', size=17, bold=True)
        elif line.startswith('## '):
            heading = line[3:]
            if heading == 'Abstract':
                in_front_matter = False
            in_refs = heading == 'References'
            doc.add_heading(heading, level=1)
        elif line.startswith('### '):
            doc.add_heading(line[4:], level=2)
        elif line.startswith('**Keywords:**'):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            add_inline(p, line)
        elif re.match(r'^\d+\. ', line) and in_refs:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(.25)
            p.paragraph_format.first_line_indent = Inches(-.25)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(3)
            add_inline(p, line)
        else:
            p = doc.add_paragraph()
            if in_front_matter:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(3)
                r = p.add_run(line)
                set_font(r, size=10.5)
            else:
                add_inline(p, line)
    doc.core_properties.title = lines[0].lstrip('# ')
    doc.core_properties.subject = 'Journal of Cheminformatics manuscript draft'
    doc.core_properties.author = ''
    doc.core_properties.last_modified_by = ''
    doc.core_properties.comments = ''
    doc.save(out_path)


def cover_letter(md_path, out_path):
    doc = Document()
    configure(doc)
    sec = doc.sections[0]
    sec.top_margin = Inches(.65)
    sec.bottom_margin = Inches(.65)
    sec.left_margin = Inches(.9)
    sec.right_margin = Inches(.9)
    normal = doc.styles['Normal']
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(4)
    # Cover letters do not need line numbers.
    for node in list(sec._sectPr):
        if node.tag == qn('w:lnNumType'):
            sec._sectPr.remove(node)
    p = doc.add_paragraph(style='Title')
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run('Cover letter'); set_font(r, name='Arial', size=16, bold=True)
    for raw in md_path.read_text(encoding='utf-8').splitlines():
        if not raw.strip():
            continue
        p = doc.add_paragraph()
        add_inline(p, raw)
    doc.core_properties.title = 'Cover letter'
    doc.core_properties.author = ''
    doc.core_properties.last_modified_by = ''
    doc.core_properties.comments = ''
    doc.save(out_path)


if __name__ == '__main__':
    markdown_to_docx(
        SUB / 'MANUSCRIPT_FINAL.md',
        SUB / 'Manuscript_Journal_of_Cheminformatics.docx',
        SUB / 'FINAL_FIGURE_LEGENDS.md',
    )
    cover_letter(SUB / 'COVER_LETTER_FINAL.md', SUB / 'Cover_Letter_Journal_of_Cheminformatics.docx')
    markdown_to_docx(SUB / 'FINAL_SUPPLEMENTARY_FIGURE_LEGENDS.md', SUB / 'Supplementary_Figure_Legends_Journal_of_Cheminformatics.docx')
    print(SUB / 'Manuscript_Journal_of_Cheminformatics.docx')
    print(SUB / 'Cover_Letter_Journal_of_Cheminformatics.docx')
    print(SUB / 'Supplementary_Figure_Legends_Journal_of_Cheminformatics.docx')
