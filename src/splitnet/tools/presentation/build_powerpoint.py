"""Build slides/presentation.pptx from slides/source/content.json with python-pptx.

A Python port of author_powerpoint.mjs (same 1280x720 layout, fonts, colors, table widths and
speaker-note format), for machines without the @oai/artifact-tool runtime.
Run from the repository root: python -m splitnet.tools.presentation.build_powerpoint   (requires python-pptx)
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Pt

from splitnet._paths import PROJECT_ROOT
ROOT = PROJECT_ROOT
PX = 9525  # EMU per pixel at 96 dpi
INK, MUTED, HEADER, BORDER = "142B3C", "52616A", "E8F0F2", "D9E1E6"


def px(value):
    return Emu(int(value * PX))


def textbox(slide, value, x, y, w, h, size=25, bold=False, color=INK):
    frame = slide.shapes.add_textbox(px(x), px(y), px(w), px(h)).text_frame
    frame.word_wrap = True
    for index, line in enumerate(value.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        run = paragraph.add_run()
        run.text = line
        run.font.name, run.font.size, run.font.bold = "Arial", Pt(size * 0.75), bold
        run.font.color.rgb = RGBColor.from_string(color)


def table(slide, values):
    rows, cols = len(values), len(values[0])
    height = 340 if rows >= 7 else min(300, rows * 58)
    widths = {2: [360, 792], 3: [530, 310, 312], 4: [410, 245, 245, 252]}.get(cols, [335, 145, 224, 224, 224])
    shape = slide.shapes.add_table(rows, cols, px(64), px(160), px(1152), px(height))
    grid = shape.table
    grid.first_row = True
    for c, width in enumerate(widths):
        grid.columns[c].width = px(width)
    for r in range(rows):
        grid.rows[r].height = px(height / rows)
        for c in range(cols):
            cell = grid.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(HEADER if r == 0 else "FFFFFF")
            cell.text = str(values[r][c])
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.name = "Arial"
                    run.font.size = Pt((21 if cols >= 5 else 23) * 0.75)
                    run.font.bold = r == 0
                    run.font.color.rgb = RGBColor.from_string(INK)
    # Thin solid borders, as in the original deck.
    from pptx.oxml.ns import qn
    from lxml import etree
    for r in range(rows):
        for c in range(cols):
            properties = grid.cell(r, c)._tc.get_or_add_tcPr()
            # Schema order: borders (lnL, lnR, lnT, lnB) precede the cell fill in a:tcPr.
            for index, side in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
                line = etree.Element(qn(side), w=str(PX), cap="flat", cmpd="sng", algn="ctr")
                fill = etree.SubElement(line, qn("a:solidFill"))
                etree.SubElement(fill, qn("a:srgbClr"), val=BORDER)
                properties.insert(index, line)
    return 160 + height + 24


def main():
    content = json.loads((ROOT / "slides/source/content.json").read_text())
    deck = Presentation()
    deck.slide_width, deck.slide_height = px(1280), px(720)
    blank = deck.slide_layouts[6]
    for number, item in enumerate(content, 1):
        slide = deck.slides.add_slide(blank)
        textbox(slide, item["title"], 64, 35, 1152, 104, 37, True)
        body_top = 175
        if item["table"]:
            body_top = table(slide, item["table"])
        if item["image"]:
            path = ROOT / "slides/source/figures" / item["image"]
            picture = slide.shapes.add_picture(str(path), px(64), px(145))
            scale = min(1152 * PX / picture.width, 395 * PX / picture.height)
            picture.width, picture.height = int(picture.width * scale), int(picture.height * scale)
            picture.left = px(64) + (px(1152) - picture.width) // 2
            picture.top = px(145) + (px(395) - picture.height) // 2
            picture._element.nvPicPr.cNvPr.set("descr", item["title"])
            body_top = 555
        gap = 45 if item["image"] else 64 if item["table"] else 120
        for j, line in enumerate(item["body"]):
            textbox(slide, line, 70, body_top + j * gap, 1130,
                    48 if item["image"] else 64 if item["table"] else 110,
                    23 if item["image"] else 24 if item["table"] else 30)
        textbox(slide, item["source"] or "", 64, 668, 1080, 28, 14, False, MUTED)
        textbox(slide, str(number), 1170, 668, 50, 28, 14)
        slide.notes_slide.notes_text_frame.text = (
            f"{item['notes']}\nSources: {item['source']}\n"
            "Corresponding report sections follow the same three contributions.")
    output = ROOT / "slides/presentation.pptx"
    deck.save(output)
    print("Exported", len(content), "slides to", output.relative_to(ROOT))


if __name__ == "__main__":
    main()
