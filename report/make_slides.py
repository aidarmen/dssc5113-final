# Build the 5 defense slides (report/slides.pptx). Numbers are copied from results/analysis_output.txt.
# Usage: python report/make_slides.py (after analysis.py, failures.py and report/make_figures.py)
from pptx import Presentation
from pptx.util import Inches, Pt

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]


def add_slide(title):
    slide = prs.slides.add_slide(blank)
    box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.9))
    p = box.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(32)
    p.font.bold = True
    return slide


def add_text(slide, lines, left, top, width, height, size=18):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    for i, line in enumerate(lines):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.space_after = Pt(6)


def add_picture(slide, path, left, top, width=None, height=None):
    kw = {}
    if width:
        kw["width"] = Inches(width)
    if height:
        kw["height"] = Inches(height)
    slide.shapes.add_picture(path, Inches(left), Inches(top), **kw)


def add_table(slide, rows, left, top, width, height, size=16):
    table = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width),
                                   Inches(height)).table
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = value
            cell.text_frame.paragraphs[0].font.size = Pt(size)


s = add_slide("Can a web-trained classifier work on my phone photos?")
add_text(s, [
    "8 classes: ukulele, violin, kettle, mug, extension cord, headphones, spoon, fork.",
    "Train and validation: 2,252 Wikimedia Commons images, 550 removed by a CLIP filter, split 1,345 / 357 by "
    "uploader-day groups and near-duplicates.",
    "Test: 273 of my own iPhone photos, one object per class, pushed to GitHub before any training (commit 82894fa).",
], 0.5, 1.1, 12.3, 2.0, size=18)
add_picture(s, "report/examples.png", 0.6, 3.3, width=12.1)
add_text(s, ["Top: web training images. Bottom: my phone photos."], 0.6, 6.85, 12, 0.5, size=14)

s = add_slide("Two models, one protocol")
add_text(s, [
    "Baseline: small CNN from scratch (4 blocks of 2 conv + batch norm + ReLU, max-pool, 32 to 256 channels).",
    "Main: ResNet-18 pretrained on ImageNet, new 8-way layer, all layers fine-tuned.",
    "Same for both: cross-entropy loss, AdamW, cosine schedule, batch 32, 224x224, crop / flip / colour jitter.",
    "3 seeds each (0, 1, 2). Best epoch picked by validation macro-F1.",
    "Temperature T and abstain threshold chosen on validation only. Phone test set used once, at the end.",
    "Main CI: paired bootstrap over the 273 phone photos (10,000 resamples).",
    "Domain drop CI: validation and phone resampled independently.",
], 0.5, 1.2, 12.3, 5.5, size=22)

s = add_slide("Result: fine-tuning wins, and there is no domain drop")
add_table(s, [
    ["Model", "Val macro-F1", "Phone macro-F1", "Domain drop [95% CI]"],
    ["Scratch CNN", "0.3879 (SD 0.0073)", "0.1628 (SD 0.044)", "0.225 [0.1676, 0.2834]"],
    ["ResNet-18", "0.8042 (SD 0.0198)", "0.8048 (SD 0.0211)", "-0.0006 [-0.0528, 0.0514]"],
], 0.5, 1.3, 12.3, 1.5, size=18)
add_text(s, [
    "ResNet-18 minus scratch on phone: 0.6419, 95% CI [0.5898, 0.6945]. Hypothesis 1 holds.",
    "Scratch CNN is close to guessing on phone photos (1 in 8 = 0.125).",
    "I predicted a drop of 0.05 to 0.15 for ResNet-18. Wrong: the CI rules out a drop above about 0.05.",
    "My guess why: web validation images are harder (people, shop shelves, close-ups), my photos are clean.",
    "Caveat: one object per class, so photos are not independent and the CIs are too narrow.",
], 0.5, 3.2, 12.3, 4.0, size=20)

s = add_slide("Does it know when it is unsure? Only partly")
add_picture(s, "results/figures/reliability.png", 0.3, 1.2, width=7.8)
add_picture(s, "results/figures/coverage.png", 8.3, 1.15, width=4.5)
add_text(s, [
    "Threshold 0.7487 from validation: 95% target met there (0.9514 at coverage 0.6919).",
    "Negative result: on phone photos only 0.8824 at coverage 0.685 (0.7875 without abstaining).",
    "Temperature scaling (T 1.016 to 1.267) lowered validation ECE in 4 of 6 runs, raised it in 2.",
], 0.5, 5.0, 12.3, 2.3, size=18)

s = add_slide("Where it fails: 58 errors of ResNet-18 seed 0")
add_picture(s, "report/failures_small.png", 1.45, 1.1, width=10.4)
add_text(s, [
    "Top mistakes: fork -> spoon 18, mug -> spoon 11, extension_cord -> headphones 10.",
    "Angle 21 and look-alike 20 explain most errors; dim light only 3. No label errors.",
    "All 5 kettle errors are blurred photos, but from one table series: blur and background mixed up.",
    "Next: more phone photos from many objects, and a threshold checked on phone validation photos.",
], 0.5, 5.35, 12.3, 2.0, size=17)

prs.save("report/slides.pptx")
print("saved: report/slides.pptx")
