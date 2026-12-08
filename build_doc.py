"""Собирает Word-документ проекта из заметки/текст-работы.md.

Оформление — под требования к исследовательским работам учащихся 9–11 классов
(Times New Roman 14, интервал 1.5, выравнивание по ширине, абзацный отступ 1.25 см,
поля 3/1.5/2/2 см, заголовки по центру прописными, нумерация страниц снизу по центру,
титульный лист без номера). Структура заголовков и таблиц — как в образце
(Downloads/Виртуальная экскурсия Тростенец.pdf).

Запуск:  код/.venv/bin/python код/build_doc.py
Результат: Tehnopark-RAG/Проект-RAG.docx  (открыть в Word → обновить оглавление (F9) → «Сохранить как PDF»)
"""

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "заметки" / "текст-работы.md"
SCREENS_DIR = ROOT / "сборка"          # сюда класть скриншоты: сборка/widget_corpus.png, сборка/widget_upload.png
OUT = ROOT / "сборка" / "Проект-RAG.docx"


# порядковые подписи к таблицам (в порядке появления в тексте)
TABLE_CAPTIONS = [
    "Таблица 3.1 – Результаты раннего эксперимента",
    "Таблица 3.2 – Попадание эталонной статьи в выдачу",
]


# ─────────────────────────── низкоуровневые помощники ───────────────────────────

def set_cell_text(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    if align == WD_ALIGN_PARAGRAPH.LEFT:
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    run.bold = bold


def add_field(paragraph, instr):
    """Вставляет поле Word (напр. PAGE или TOC) — значение подставит сам Word."""
    fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText"); instr_el.set(qn("xml:space"), "preserve"); instr_el.text = instr
    fld_sep = OxmlElement("w:fldChar"); fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
    run = paragraph.add_run()
    for el in (fld_begin, instr_el, fld_sep, fld_end):
        run._r.append(el)


def set_page_start(section, start):
    sectPr = section._sectPr
    pgNumType = sectPr.find(qn("w:pgNumType"))
    if pgNumType is None:
        pgNumType = OxmlElement("w:pgNumType"); sectPr.append(pgNumType)
    pgNumType.set(qn("w:start"), str(start))


INLINE_RE = re.compile(r"(\*\*.+?\*\*|`.+?`)")


def add_runs(paragraph, text):
    for part in INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = paragraph.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = paragraph.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(12)
        else:
            paragraph.add_run(part)


# ─────────────────────────────── стили документа ───────────────────────────────

def build_styles(doc):
    from docx.shared import RGBColor

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(14)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = normal.paragraph_format
    pf.line_spacing = 1
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.first_line_indent = Cm(1.25)

    # заголовки — на встроенных стилях Word, иначе поле СОДЕРЖАНИЕ (TOC) будет пустым
    h1 = doc.styles["Heading 1"]
    h1.font.name = "Times New Roman"
    h1.font.size = Pt(16)
    h1.font.bold = True
    h1.font.color.rgb = RGBColor(0, 0, 0)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.first_line_indent = Cm(0)
    h1.paragraph_format.space_before = Pt(0)
    h1.paragraph_format.space_after = Pt(12)
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.line_spacing = 1

    h2 = doc.styles["Heading 2"]
    h2.font.name = "Times New Roman"
    h2.font.size = Pt(14)
    h2.font.bold = True
    h2.font.italic = False
    h2.font.color.rgb = RGBColor(0, 0, 0)
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h2.paragraph_format.first_line_indent = Cm(0)
    h2.paragraph_format.space_before = Pt(6)
    h2.paragraph_format.space_after = Pt(12)
    h2.paragraph_format.keep_with_next = True
    h2.paragraph_format.line_spacing = 1


def setup_section(section):
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3)
    section.right_margin = Cm(1.5)
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)


# ─────────────────────────────── блоки документа ───────────────────────────────

def para(doc, text="", *, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=Cm(1.25),
         bold=False, size=14, caps=False, space_after=0, keep_with_next=False):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.first_line_indent = indent
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = keep_with_next
    if text:
        r = p.add_run(text.upper() if caps else text)
        r.bold = bold
        r.font.size = Pt(size)
    return p


def heading(doc, text, *, new_page=True):
    p = doc.add_paragraph(text.upper(), style="Heading 1")
    if new_page:
        p.paragraph_format.page_break_before = True
    return p


def subheading(doc, text):
    doc.add_paragraph(text, style="Heading 2")


def code_block(doc, lines):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run("\n".join(lines))
    run.font.name = "Consolas"
    run.font.size = Pt(9)


def figure(doc, img_path: Path, caption: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.keep_together = True
    if img_path.exists():
        run = p.add_run()
        run.add_picture(str(img_path), width=Cm(15))
    else:
        r = p.add_run(f"[ здесь скриншот: {img_path.name} — файл ещё не добавлен ]")
        r.italic = True
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Cm(0)
    cap.paragraph_format.space_after = Pt(12)
    cap.paragraph_format.keep_together = True
    cr = cap.add_run(caption.replace("`", "").replace("**", ""))
    cr.font.size = Pt(14)


def md_table(doc, rows, caption):
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cp.paragraph_format.first_line_indent = Cm(0)
    cp.paragraph_format.space_before = Pt(6)
    cp.paragraph_format.keep_with_next = True
    cp.add_run(caption).font.size = Pt(14)

    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER
    align = WD_ALIGN_PARAGRAPH.CENTER
    widths = None
    if len(rows[0]) == 4:
        if rows[0][0] == "№":
            widths = (Cm(1), Cm(10.3), Cm(2.6), Cm(2.6))
        elif rows[0][0] == "Операция":
            widths = (Cm(3), Cm(3.4), Cm(4.4), Cm(5.7))
            align = WD_ALIGN_PARAGRAPH.LEFT
    if widths:
        table.autofit = False
        for column, width in zip(table.columns, widths):
            column.width = width
    for i, row in enumerate(rows):
        properties = table.rows[i]._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if i == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            if widths:
                cell.width = widths[j]
            set_cell_text(cell, val, bold=(i == 0), align=align)
    doc.add_paragraph().paragraph_format.space_after = Pt(6)


# ───────────────────────────── титул и оглавление ─────────────────────────────

def title_page(doc, title):
    def line(text, bold=True, size=14, after=0, before=0):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.space_before = Pt(before)
        r = p.add_run(text); r.bold = bold; r.font.size = Pt(size)
        return p

    line("МИНИСТЕРСТВО ОБРАЗОВАНИЯ РЕСПУБЛИКИ БЕЛАРУСЬ", bold=False)
    line("Учреждение образования", bold=False, before=12)
    line("«Национальный детский технопарк»", bold=False)
    line("Образовательное направление", bold=False, before=42)
    line("«Информационные и компьютерные технологии»", bold=False)
    line("«Интеллектуальная веб-разработка»", bold=False, before=12)
    line("Исследовательский проект", bold=False, after=14, before=78)
    line(f"«{title.upper()}»", size=16, after=52)

    right = doc.add_paragraph()
    right.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    right.paragraph_format.first_line_indent = Cm(0)
    right.paragraph_format.line_spacing = 1.15
    for txt, bold in [
        ("Исполнитель:", False),
        ("[Фамилия Имя],", True),
        ("учащийся УО «Национальный детский технопарк»", False),
        ("", False),
        ("Руководители проекта:", False),
        ("[ФИО руководителей]", True),
    ]:
        r = right.add_run(txt + "\n"); r.bold = bold; r.font.size = Pt(14)

    tail = doc.add_paragraph()
    tail.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tail.paragraph_format.first_line_indent = Cm(0)
    tail.paragraph_format.space_before = Pt(40)
    tail.add_run("Минск, 2026").font.size = Pt(14)


def toc_page(doc):
    p = para(doc, "СОДЕРЖАНИЕ", align=WD_ALIGN_PARAGRAPH.CENTER, indent=Cm(0),
             bold=True, space_after=12)
    p.paragraph_format.page_break_before = True
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    add_field(p, 'TOC \\o "1-2" \\h \\z \\u')
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    doc.settings.element.append(update)


def footer_page_numbers(section):
    section.different_first_page_header_footer = True
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(p, "PAGE")
    for run in p.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(12)


# ──────────────────────────────── парсер MD ────────────────────────────────

def parse_and_render(doc, text):
    lines = text.splitlines()
    i = 0
    table_idx = 0
    in_comment = False
    section_start = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if "<!--" in stripped:
            in_comment = "-->" not in stripped
            i += 1
            continue
        if in_comment:
            in_comment = "-->" not in stripped
            i += 1
            continue

        if not stripped or stripped == "---":
            i += 1
            continue

        # заголовок документа (# ) — пропускаем, он на титуле
        if stripped.startswith("# "):
            i += 1
            continue

        # ## — раздел верхнего уровня
        if stripped.startswith("## "):
            name = stripped[3:].strip()
            m = re.match(r"Глава\s+(\d+)\.\s*(.+)", name)
            if m:
                name = f"ГЛАВА {m.group(1)}. {m.group(2)}"
            heading(doc, name, new_page=not section_start)
            section_start = name in {"Теоретическая часть", "Практическая часть", "Приложения"}
            i += 1
            continue

        # ### — подзаголовок (Приложение X — на новой странице, как раздел)
        if stripped.startswith("### "):
            txt = stripped[4:].strip()
            if txt.startswith("Приложение"):
                heading(doc, txt, new_page=not section_start)
                section_start = False
            else:
                subheading(doc, txt)
            i += 1
            continue
        if stripped.startswith("#### "):
            subheading(doc, stripped[5:].strip())
            i += 1
            continue

        # код
        if stripped.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            code_block(doc, buf)
            continue

        caption = None
        if stripped.startswith("Таблица "):
            next_line = i + 1
            while next_line < len(lines) and not lines[next_line].strip():
                next_line += 1
            if next_line < len(lines) and lines[next_line].lstrip().startswith("|"):
                caption = stripped
                i = next_line
                stripped = lines[i].strip()

        # таблица
        if stripped.startswith("|"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                buf.append(lines[i].strip())
                i += 1
            rows = []
            for r_i, raw in enumerate(buf):
                cells = [c.strip() for c in raw.strip("|").split("|")]
                if r_i == 1 and set("".join(cells)) <= set("-: "):
                    continue
                rows.append(cells)
            if caption is None:
                caption = (TABLE_CAPTIONS[table_idx] if table_idx < len(TABLE_CAPTIONS)
                           else f"Таблица {table_idx + 1}")
            md_table(doc, rows, caption)
            table_idx += 1
            continue

        # скриншот-плейсхолдер (+ подпись из предыдущего абзаца "Рисунок ...")
        m = re.match(r"\{\{СКРИНШОТ:\s*(.+?)\}\}", stripped)
        if m:
            i += 1
            continue  # обрабатывается вместе с абзацем "Рисунок ..." ниже

        # абзац "Рисунок ..." — ищем следующий {{СКРИНШОТ}}
        if stripped.startswith("Рисунок ") and i + 2 < len(lines):
            look = i + 1
            while look < len(lines) and not lines[look].strip():
                look += 1
            ms = re.match(r"\{\{СКРИНШОТ:\s*(.+?)\}\}", lines[look].strip()) if look < len(lines) else None
            if ms:
                figure(doc, SCREENS_DIR / ms.group(1), stripped)
                i = look + 1
                continue

        # маркированный список
        if stripped.startswith("- "):
            buf = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                buf.append(lines[i].strip()[2:])
                i += 1
            for item in buf:
                p = doc.add_paragraph(style="List Bullet")
                p.paragraph_format.first_line_indent = Cm(0)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                add_runs(p, item)
            continue

        # нумерованный список (библиография) — сохраняем номера из текста
        if re.match(r"\d+\.\s", stripped):
            buf = []
            while i < len(lines) and re.match(r"\d+\.\s", lines[i].strip()):
                buf.append(lines[i].strip())
                i += 1
            for item in buf:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.left_indent = Cm(1.0)
                p.paragraph_format.first_line_indent = Cm(-1.0)  # висячий отступ: номер у поля
                p.paragraph_format.space_after = Pt(4)
                add_runs(p, item)
            continue

        # обычный абзац (может занимать несколько строк подряд)
        buf = [stripped]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
            r"(#{1,4}\s|```|\||-\s|\d+\.\s|\{\{СКРИНШОТ)", lines[i].strip()
        ):
            buf.append(lines[i].strip())
            i += 1
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(1.25)
        add_runs(p, " ".join(buf))


# ──────────────────────────────────── main ────────────────────────────────────

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    source = SRC.read_text(encoding="utf-8")
    title = source.splitlines()[0].removeprefix("# ").strip()
    doc = Document()
    build_styles(doc)
    setup_section(doc.sections[0])
    footer_page_numbers(doc.sections[0])   # титул без номера, со 2-й страницы — «2», «3», …

    title_page(doc, title)
    toc_page(doc)
    parse_and_render(doc, source)

    doc.save(OUT)
    print(f"готово: {OUT}")


if __name__ == "__main__":
    main()
