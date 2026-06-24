from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUT = Path("/Users/mushroom/Documents/Codex/Project_DS/HoTT_Graph_Instruction.docx")


def set_spacing(paragraph, *, before: int = 0, after: int = 8, line: float = 1.15) -> None:
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line


def set_run(run, *, size: int = 11, bold: bool = False, color: str = "000000", font: str = "Arial") -> None:
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def set_style_font(style, *, size: int, color: str = "000000", bold: bool = False, font: str = "Arial") -> None:
    style.font.name = font
    style._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)


def shade(paragraph, fill: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


def keep_with_next(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_pr.append(OxmlElement("w:keepNext"))


def title(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    set_spacing(paragraph, before=0, after=3)
    run = paragraph.add_run(text)
    set_run(run, size=26, bold=False)


def subtitle(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    set_spacing(paragraph, before=0, after=14)
    run = paragraph.add_run(text)
    set_run(run, size=11, color="555555")


def heading(doc: Document, text: str, level: int = 1) -> None:
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    paragraph.add_run(text)
    if level == 1:
        set_spacing(paragraph, before=20, after=6)
    elif level == 2:
        set_spacing(paragraph, before=18, after=6)
    else:
        set_spacing(paragraph, before=16, after=4)
    keep_with_next(paragraph)


def para(doc: Document, text: str = ""):
    paragraph = doc.add_paragraph()
    set_spacing(paragraph)
    if text:
        run = paragraph.add_run(text)
        set_run(run)
    return paragraph


def label_para(doc: Document, label: str, text: str) -> None:
    paragraph = doc.add_paragraph()
    set_spacing(paragraph)
    run = paragraph.add_run(label)
    set_run(run, bold=True)
    run = paragraph.add_run(text)
    set_run(run)


def bullet(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph(style="List Bullet")
    set_spacing(paragraph, after=4)
    run = paragraph.add_run(text)
    set_run(run)


def number(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph(style="List Bullet")
    set_spacing(paragraph, after=4)
    run = paragraph.add_run(text)
    set_run(run)


def code(doc: Document, text: str) -> None:
    for line in text.strip("\n").splitlines():
        if not line.strip():
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Inches(0.25)
            set_spacing(paragraph, before=0, after=2, line=1.0)
            continue
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.25)
        set_spacing(paragraph, before=0, after=0, line=1.0)
        shade(paragraph, "F8F9FA")
        run = paragraph.add_run(line.rstrip())
        set_run(run, size=9, font="Courier New", color="202124")
    spacer = doc.add_paragraph()
    set_spacing(spacer, after=6)


def configure_doc(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    set_style_font(doc.styles["Normal"], size=11)
    normal = doc.styles["Normal"].paragraph_format
    normal.space_before = Pt(0)
    normal.space_after = Pt(8)
    normal.line_spacing = 1.15

    for name, size, color in [
        ("Heading 1", 20, "000000"),
        ("Heading 2", 16, "000000"),
        ("Heading 3", 14, "434343"),
    ]:
        set_style_font(doc.styles[name], size=size, color=color, bold=False)

    for name in ["List Bullet", "List Number"]:
        set_style_font(doc.styles[name], size=11)
        doc.styles[name].paragraph_format.space_after = Pt(4)
        doc.styles[name].paragraph_format.line_spacing = 1.15


def build() -> None:
    doc = Document()
    configure_doc(doc)

    title(doc, "HoTT Graph Instruction")
    subtitle(doc, "Project_DS semantics for paths, aggregation, transfer, and graph-editing functions")

    heading(doc, "Purpose", 1)
    para(
        doc,
        "This document merges the graph-first instruction with the HoTT/path ideas. "
        "It corrects the older wording where Ea was treated as a simple set. "
        "Here Ea is a path object, path family, composition object, loop object, or canonical path object, depending on its stype.",
    )

    heading(doc, "Core Thesis", 1)
    number(doc, "All behavior is graph behavior: a function consumes paths/graphs and edits graph output.")
    number(doc, "A path is the central object. Nodes and edges matter because they participate in paths.")
    number(doc, "Ea is not merely a set. Ea is the graph object that names a path, path family, loop, composition, or normal form.")
    number(doc, "Gluing is equality evidence. Transformation is transfer/transport along that evidence.")
    number(doc, "Policies must also be graph objects when they decide equality, generation, binding, or compression.")

    heading(doc, "Ea Semantics", 1)
    para(
        doc,
        "Ea may have T-edges to nodes, En nodes, other Ea objects, or evidence nodes. "
        "Those T-edges describe the body, witnesses, members, or components of the path object. "
        "They do not mean that Ea is only a mathematical set.",
    )
    label_para(doc, "Single node path: ", "One node can be represented by Ea as a degenerate path.")
    label_para(doc, "Identity path: ", "A loop at a node is the HoTT-style id path for that node, with count evidence when repetition is relevant.")
    label_para(doc, "Loop over Ea: ", "A loop to an Ea node means repeat the whole path aggregated by that Ea, not only repeat one child node.")
    label_para(doc, "Composition: ", "An Ea can compose other Ea paths. Composition is itself a path object.")
    label_para(doc, "Family: ", "An Ea_family names a generator of many possible concrete paths.")

    code(
        doc,
        """
Ea_path        exact concrete path object
Ea_loop        identity/repeated path object
Ea_family      family/generator of possible paths
Ea_comp        composition of paths
Ea_norm        canonical representative under a policy

component -T-> Ea   component is evidence/body of the path object
Ea_left -N-> En -N-> Ea_right   high-level composition bridge
        """,
    )

    heading(doc, "HoTT Mapping", 1)
    code(
        doc,
        """
HoTT point/type inhabitant      Graphy semantic node
path p : a = b                 Ea_path or explicit path object
idp                            loop/identity path
inverse p^-1                   reversed path object
trans p q                      Ea_comp containing p then q
transport along p              transformation/transfer along matched path evidence
higher equality p = q          equality object between path objects
normal form                    Ea_norm under an explicit policy
family of paths                Ea_family with En/count transitions
        """,
    )

    heading(doc, "Equality Levels", 1)
    para(
        doc,
        "The graph must not collapse every kind of sameness into one edge type. "
        "Different equality claims require different evidence.",
    )
    bullet(doc, "Exact equality: two path objects expand to the same concrete path.")
    bullet(doc, "Family membership: a concrete path is generated by an Ea_family.")
    bullet(doc, "Policy equality: two paths behave the same under a named observation or compression policy.")
    bullet(doc, "Higher equality: an explicit graph object relates two equality proofs or two path objects.")

    heading(doc, "Aggregation, Glue, And Transfer", 1)
    para(
        doc,
        "The current Project_DS transformation chain is compatible with this view if we read it as transfer along path/equality evidence.",
    )
    code(
        doc,
        """
current graph node -M-> pattern node -Tr-> transfer/transform node -M-> final new node

matched path/body -T-> input Ea
input Ea -T-> Ep
Ep -Tr-> Etr
transfer nodes -T-> Etr
final path/body -T-> output Ea
Etr -O-> output Ea
input Ea -Tr-> output Ea
        """,
    )
    para(
        doc,
        "The important idea is not that a transform returns a value. "
        "A transform edits the graph and creates a new graph/path object with traceable evidence.",
    )

    heading(doc, "Transport As Transformation", 1)
    para(
        doc,
        "Transport is the operation that carries structure across matched path evidence. "
        "In implementation language, this is the transformation step. In HoTT language, it is transport along equality/path.",
    )
    number(doc, "Search a pattern/path family in the current graph.")
    number(doc, "Glue matches as evidence objects and M links.")
    number(doc, "Attach a transfer structure to the pattern through Tr links.")
    number(doc, "Instantiate transfer nodes from matched graph data.")
    number(doc, "Emit final graph edits and aggregate the result as a new Ea path object.")

    heading(doc, "Function Behavior Rule", 1)
    para(
        doc,
        "Every function in the system should have graph/path input and graph-edit output. "
        "A Python function can be the interpreter, but the behavior it performs must be recoverable from graph nodes, edges, policies, and transformation traces.",
    )
    bullet(doc, "Input is a graph, path object, path family, or matched/glued evidence graph.")
    bullet(doc, "Output is graph edits: nodes, edges, Ea objects, En/count objects, M/Tr/O evidence, or policy objects.")
    bullet(doc, "The graph after execution should contain enough trace to explain why the edit happened.")
    bullet(doc, "Hidden Python state must not be the semantic source of truth.")

    heading(doc, "Paths And Loops", 1)
    para(
        doc,
        "A loop is not a Python loop. It is a path object with identity/repetition semantics. "
        "A loop attached to a semantic node speaks about that node's identity path. "
        "A loop attached to an Ea repeats the whole path represented by Ea.",
    )
    code(
        doc,
        """
node_a -N-> En_id -N-> node_a
En_id -N-> count(1 or loop)

Ea_body -N-> En_repeat -N-> Ea_body
En_repeat -N-> count(<3 or inf)
        """,
    )

    heading(doc, "Policies", 1)
    para(
        doc,
        "Compression, generation, matching, and canonicalization depend on policy. "
        "When a policy changes behavior, it should be represented in the graph.",
    )
    bullet(doc, "Binding policy chooses how wildcard variables bind to matched graph/path objects.")
    bullet(doc, "Generation policy chooses which concrete edges or paths are emitted.")
    bullet(doc, "Compression policy chooses whether repeated nodes, repeated pairs, or repeated subpaths are merged.")
    bullet(doc, "Canonicalization policy chooses an Ea_norm when many representations are equivalent.")

    heading(doc, "Canonicality Warning", 1)
    para(
        doc,
        "A compressed graph is not automatically a canonical proof. "
        "The same raw path can have many valid compressed forms, so the graph must record the policy used before claiming normal form.",
    )
    code(
        doc,
        """
raw: 1 - 2 - 1 - 2

possible forms:
loop(1-2, n=2)
1 - loop(2-1, n=1) - 2
loop(1-2-1-2, n=1)
        """,
    )

    heading(doc, "Minimal Implementation Invariants", 1)
    number(doc, "Every Ea has an stype or an equivalent explicit role: path, loop, family, composition, norm, or evidence.")
    number(doc, "Every usable En has a count or explicit policy saying why no count is needed.")
    number(doc, "Every final output created by transformation is linked back through transform node -M-> output node.")
    number(doc, "Every transform application has input Ea -Tr-> output Ea.")
    number(doc, "Every function can be audited as graph/path input plus graph-edit output.")
    number(doc, "Every equality claim states whether it is exact, family membership, policy equality, or higher equality.")

    heading(doc, "Project_DS Reading", 1)
    para(
        doc,
        "Project_DS currently implements the practical spine: search, glue, and transformation materialization. "
        "The next semantic improvement is to add explicit Ea stype values and policy/equality objects so the implementation fully matches the HoTT reading.",
    )
    label_para(doc, "Implemented spine: ", "find_pattern -> glue_patterns -> add_transform -> apply_transformation.")
    bullet(doc, "Needed semantic layer: explicit Ea stype values.")
    bullet(doc, "Policy nodes for binding, generation, compression, and canonicalization.")
    bullet(doc, "Equality/evidence nodes for exact equality, family membership, policy equality, and higher equality.")
    bullet(doc, "Path-family expansion, membership checks, and transport trace objects.")

    doc.save(OUT)


if __name__ == "__main__":
    build()
    print(OUT)
