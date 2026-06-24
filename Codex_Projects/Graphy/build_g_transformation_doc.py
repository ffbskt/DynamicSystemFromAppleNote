from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "G_transformation.docx"


def set_run_font(run, size: int | float | None = None, bold: bool | None = None) -> None:
    run.font.name = "Arial"
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_para(doc: Document, text: str = "", style: str | None = None):
    paragraph = doc.add_paragraph(style=style)
    if text:
        run = paragraph.add_run(text)
        set_run_font(run, 10.5)
    return paragraph


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        run = paragraph.add_run(item)
        set_run_font(run, 10)
        paragraph.paragraph_format.space_after = Pt(3)


def add_image(doc: Document, image_path: Path, caption: str, width: float = 6.9) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(image_path), width=Inches(width))
    caption_paragraph = doc.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = caption_paragraph.add_run(caption)
    set_run_font(run, 9)
    run.italic = True
    caption_paragraph.paragraph_format.space_after = Pt(8)


def add_image_grid(doc: Document, images: list[tuple[str, Path]], columns: int = 4) -> None:
    table = doc.add_table(rows=0, cols=columns)
    table.autofit = False
    image_width = Inches(1.45)
    for row_start in range(0, len(images), columns):
        image_row = table.add_row().cells
        caption_row = table.add_row().cells
        for column, item in enumerate(images[row_start : row_start + columns]):
            caption, image_path = item
            image_cell = image_row[column]
            caption_cell = caption_row[column]
            paragraph = image_cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.add_run().add_picture(str(image_path), width=image_width)
            caption_paragraph = caption_cell.paragraphs[0]
            caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = caption_paragraph.add_run(caption)
            set_run_font(run, 7.5)
            run.italic = True

    for row in table.rows:
        for cell in row.cells:
            cell.width = Inches(1.7)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(1)


def add_reserved_table(doc: Document) -> None:
    rows = [
        ("node", "ordinary graph node label/type used in examples"),
        ("$X", "wildcard value used by matcher for any label or type"),
        ("$Ep", "pattern container node created by Model.add_pattern"),
        ("$Ea", "aggregation node created by glue_patterns for each match"),
        ("func", "function node resolved by get_f_output when transformation output is inspected"),
        ("$E", "edge-occurrence node expected by get_f_output"),
        ("$T", "transform node expected by get_f_output"),
        ("N", "next-letter graph edge used in examples: a -N-> b"),
        ("F", "function/application edge: $Ep -F-> func, or input $Ea -F-> output $Ea"),
        ("T", "technical edge connecting pattern/match/transform helper nodes"),
        ("Tr", "transformation-output edge; skipped by get_f_output when collecting output graph"),
    ]
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    header = table.rows[0].cells
    header[0].text = "Reserved name"
    header[1].text = "Meaning in current code"
    for cell in header:
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                set_run_font(run, 9.5, True)
                run.font.color.rgb = RGBColor(31, 41, 55)

    for name, meaning in rows:
        cells = table.add_row().cells
        cells[0].text = name
        cells[1].text = meaning
        for cell in cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    set_run_font(run, 9)


def build() -> None:
    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(10.5)
    styles["Title"].font.name = "Arial"
    styles["Title"].font.size = Pt(22)
    styles["Heading 1"].font.name = "Arial"
    styles["Heading 1"].font.size = Pt(15)
    styles["Heading 2"].font.name = "Arial"
    styles["Heading 2"].font.size = Pt(12)

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title.add_run("G_transformation")
    set_run_font(title_run, 22, True)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.add_run("Short note on pattern search, storage, and glue in Graphy")
    set_run_font(subtitle_run, 11)
    subtitle_run.font.color.rgb = RGBColor(75, 85, 99)

    doc.add_heading("Core Idea", level=1)
    add_para(
        doc,
        "The model keeps one growing directed graph. Base nodes, pattern nodes, and glue nodes are all added to the same Model.G_base, and every node is also registered in Model.NC. Nothing is removed during search or glue; the operation only appends structure that explains what was found.",
    )
    add_para(
        doc,
        "A pattern is a small NetworkX DiGraph. Search finds every subgraph whose node and edge attributes match the pattern. The wildcard value $X means 'accept any value' for that attribute.",
    )

    doc.add_heading("How Glue Works", level=1)
    add_bullets(
        doc,
        [
            "Create a pattern graph, for example one node with label a, or two nodes a -N-> b.",
            "Run find_pattern(G_base, pattern). NetworkX proposes isomorphic subgraphs; wildcard_matcher checks labels, types, and edge attributes.",
            "Call Model.add_pattern(pattern). The pattern nodes are copied into G_base, collected in NC, and attached to a new $Ep pattern node with T edges.",
            "For every match, glue_patterns creates a new $Ea aggregation node in NC and G_base.",
            "Each matched graph node points to that $Ea node with a T edge, and the $Ea node points to the $Ep pattern node with another T edge.",
            "The original graph remains present. The glued graph is the original graph plus pattern memory plus match aggregation nodes.",
        ],
    )

    doc.add_heading("Reserved Node And Edge Types", level=1)
    add_reserved_table(doc)

    doc.add_heading("Methods Used In manual_run.py", level=1)
    add_bullets(
        doc,
        [
            "make_ab_model builds the initial a -N-> b graph from Model.G_base.",
            "make_label_sequence_model builds a longer chain, used here as a -N-> b -N-> c -N-> a -N-> b.",
            "node_pattern and ab_pattern create search patterns.",
            "find_pattern returns PatternMatch objects with pattern-node to graph-node mapping.",
            "Model.add_pattern stores the searched pattern inside the same graph as a $Ep node.",
            "glue_patterns adds $Ea match aggregation nodes and T edges linking matches to the stored pattern.",
            "visualize_glued_graph renders the current graph after glue.",
        ],
    )

    doc.add_heading("Graphs And Glue Examples", level=1)
    examples = [
        ("initial a-b", ROOT / "glued_graphs" / "initial_ab.png"),
        ("initial a-b-c-a-b", ROOT / "glued_graphs" / "initial_abcab.png"),
        ("ab: label a", ROOT / "glued_graphs" / "ab_glue_label_a.png"),
        ("ab: a-N-b", ROOT / "glued_graphs" / "ab_glue_ab.png"),
        ("ab: $X/$X", ROOT / "glued_graphs" / "ab_glue_wildcard_label_type.png"),
        ("abcab: label a", ROOT / "glued_graphs" / "abcab_glue_label_a.png"),
        ("abcab: a-N-b", ROOT / "glued_graphs" / "abcab_glue_ab.png"),
        ("abcab: $X/$X", ROOT / "glued_graphs" / "abcab_glue_wildcard_label_type.png"),
    ]
    add_image_grid(doc, examples, columns=4)

    doc.save(OUT)


if __name__ == "__main__":
    build()
    print(OUT)
