import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

# Colourblind-safe Design System
NAVY_HEX   = "0F2B46"
TEAL_HEX   = "0E9F8E"
TEAL_BG    = "E6F7F5"
AMBER_HEX  = "F2A93B"
AMBER_BG   = "FEF6E7"
GREY_HEX   = "8A94A6"
GREY_BG    = "F1F5F9"
ZEBRA_BG   = "F8FAFC"
BORDER_HEX = "CBD5E1"

NAVY_RGB  = RGBColor(0x0F, 0x2B, 0x46)
TEAL_RGB  = RGBColor(0x0E, 0x9F, 0x8E)
AMBER_RGB = RGBColor(0xB4, 0x53, 0x09)
DARK_RGB  = RGBColor(0x1E, 0x29, 0x3B)
MUTED_RGB = RGBColor(0x64, 0x74, 0x8B)
WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)


def shd(cell, fill):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill}"/>'))


def margins(cell, t=70, b=70, l=100, r=100):
    tcMar = OxmlElement("w:tcMar")
    for k, v in [("top", t), ("bottom", b), ("left", l), ("right", r)]:
        n = OxmlElement(f"w:{k}")
        n.set(qn("w:w"), str(v))
        n.set(qn("w:type"), "dxa")
        tcMar.append(n)
    cell._tc.get_or_add_tcPr().append(tcMar)


def fix_width(table, widths_in):
    total = int(round(sum(widths_in) * 1440))
    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    old_g = table._tbl.find(qn("w:tblGrid"))
    if old_g is not None:
        table._tbl.remove(old_g)
    grid = OxmlElement("w:tblGrid")
    for w in widths_in:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w * 1440))))
        grid.append(gc)
    tblPr.addnext(grid)
    for row in table.rows:
        for cell, w in zip(row.cells, widths_in):
            tcPr = cell._tc.get_or_add_tcPr()
            ow = tcPr.find(qn("w:tcW"))
            if ow is not None:
                tcPr.remove(ow)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(w * 1440))}" w:type="dxa"/>'))


def set_borders(table, color=BORDER_HEX):
    table._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    ))


def add_field(run, text):
    for xml in [
        r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"),
        r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls("w"), text),
        r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"),
        r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"),
    ]:
        run._r.append(parse_xml(xml))


def sec_header(doc, title, takeaway):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r_dot = p.add_run("●  ")
    r_dot.font.name, r_dot.font.size, r_dot.font.color.rgb = "Calibri", Pt(12), TEAL_RGB
    r_t = p.add_run(title)
    r_t.font.name, r_t.font.size, r_t.font.bold, r_t.font.color.rgb = "Calibri", Pt(14), True, NAVY_RGB

    p2 = doc.add_paragraph()
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(6)
    p2.paragraph_format.keep_with_next = True
    r2 = p2.add_run(takeaway)
    r2.font.name, r2.font.size, r2.font.italic, r2.font.color.rgb = "Calibri", Pt(9.8), True, MUTED_RGB


def body(doc, text, bold_lead=None, after=5, size=10.2, mono=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    font = "Consolas" if mono else "Calibri"
    if bold_lead:
        rb = p.add_run(bold_lead)
        rb.font.name, rb.font.size, rb.font.bold, rb.font.color.rgb = font, Pt(size), True, NAVY_RGB
    r = p.add_run(text)
    r.font.name, r.font.size, r.font.color.rgb = font, Pt(size), DARK_RGB
    return p


def bullet(doc, lead, text, size=9.8):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.14
    if lead:
        rb = p.add_run(lead)
        rb.font.name, rb.font.size, rb.font.bold, rb.font.color.rgb = "Calibri", Pt(size), True, NAVY_RGB
    r = p.add_run(text)
    r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(size), DARK_RGB


def callout(doc, label, text, kind="teal"):
    styles = {
        "teal":  (TEAL_HEX, TEAL_BG, NAVY_RGB),
        "amber": (AMBER_HEX, AMBER_BG, AMBER_RGB),
        "grey":  (GREY_HEX, GREY_BG, NAVY_RGB),
    }
    b_col, bg, t_col = styles[kind]
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    fix_width(tbl, [6.70])
    c = tbl.cell(0, 0)
    shd(c, bg)
    margins(c, 95, 95, 140, 120)
    c._tc.get_or_add_tcPr().append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{b_col}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    ))
    p = c.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.14
    rl = p.add_run(label + ": ")
    rl.font.name, rl.font.size, rl.font.bold, rl.font.color.rgb = "Calibri", Pt(9.6), True, t_col
    rt = p.add_run(text)
    rt.font.name, rt.font.size, rt.font.color.rgb = "Calibri", Pt(9.6), DARK_RGB
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)


def fig(doc, path, takeaway, w=6.68):
    if not os.path.exists(path):
        body(doc, f"[Missing figure: {path}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Inches(w))
    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_after = Pt(6)
    r = pc.add_run(takeaway)
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Calibri", Pt(8.8), True, NAVY_RGB


def table(doc, headers, rows, widths, hl="KAIROS", size=8.6):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_borders(tbl)
    fix_width(tbl, widths)
    hdr = tbl.rows[0]
    hdr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for j, h in enumerate(headers):
        c = hdr.cells[j]
        shd(c, NAVY_HEX)
        margins(c, 75, 75, 70, 70)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Calibri", Pt(size), True, WHITE_RGB
    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        joined = " ".join(str(x) for x in rdata)
        is_hl = bool(hl) and (hl in joined) and ("Shield OFF" not in joined)
        bg = TEAL_BG if is_hl else (ZEBRA_BG if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(rdata):
            c = row.cells[j]
            shd(c, bg)
            margins(c, 60, 60, 70, 70)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name, r.font.size, r.font.bold = "Calibri", Pt(size), is_hl or (j == 0 and "Total" in str(val))
            r.font.color.rgb = NAVY_RGB if is_hl else DARK_RGB
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def card_row(doc, items, bg=GREY_BG, accent=TEAL_HEX):
    n = len(items)
    w = 6.70 / n
    tbl = doc.add_table(rows=1, cols=n)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    fix_width(tbl, [w] * n)
    for j, (big, small) in enumerate(items):
        c = tbl.cell(0, j)
        shd(c, bg)
        margins(c, 80, 80, 75, 75)
        c._tc.get_or_add_tcPr().append(parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="18" w:space="0" w:color="{accent}"/>'
            f'<w:left w:val="single" w:sz="4" w:space="0" w:color="FFFFFF"/>'
            f'<w:right w:val="single" w:sz="4" w:space="0" w:color="FFFFFF"/>'
            f'<w:bottom w:val="none"/>'
            f'</w:tcBorders>'
        ))
        p1 = c.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.space_after = Pt(2)
        r1 = p1.add_run(big)
        r1.font.name, r1.font.size, r1.font.bold, r1.font.color.rgb = "Calibri", Pt(11.5), True, NAVY_RGB
        p2 = c.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_after = Pt(0)
        r2 = p2.add_run(small)
        r2.font.name, r2.font.size, r2.font.color.rgb = "Calibri", Pt(8.2), MUTED_RGB
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def build():
    doc = Document()
    doc.core_properties.title = "KAIROS: Adaptive Traffic Signals Without Digging the Road"
    doc.core_properties.author = "Team UNCHARTED (VIT Chennai)"
    doc.core_properties.comments = ""
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)  # A4
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(0.78)  # ~20 mm
    sec.different_first_page_header_footer = True

    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rh = hp.add_run("KAIROS  |  Team UNCHARTED (VIT Chennai)  |  2027 WFEO Hackathon Challenge 3")
    rh.font.name, rh.font.size, rh.font.color.rgb = "Calibri", Pt(8.5), MUTED_RGB

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for txt in ("Page ", None, " of ", None):
        r = fp.add_run(txt or "")
        r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(8.5), MUTED_RGB
        if txt is None:
            add_field(r, "PAGE" if len(fp.runs) == 2 else "NUMPAGES")

    # ==================== PAGE 1: COVER + 10-SECOND SUMMARY ====================
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    fix_width(banner, [6.70])
    bc = banner.cell(0, 0)
    shd(bc, NAVY_HEX)
    margins(bc, 200, 200, 200, 200)
    p = bc.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("KAIROS")
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Calibri", Pt(28), True, WHITE_RGB
    p2 = bc.add_paragraph()
    p2.paragraph_format.space_after = Pt(2)
    r2 = p2.add_run("Adaptive traffic signals without digging the road")
    r2.font.name, r2.font.size, r2.font.bold, r2.font.color.rgb = "Calibri", Pt(13.5), True, TEAL_RGB
    p3 = bc.add_paragraph()
    p3.paragraph_format.space_after = Pt(6)
    r3 = p3.add_run("The right moment to turn green.")
    r3.font.name, r3.font.size, r3.font.italic, r3.font.color.rgb = "Calibri", Pt(10.5), True, RGBColor(0xE2, 0xE8, 0xF0)
    p4 = bc.add_paragraph()
    p4.paragraph_format.space_after = Pt(0)
    r4 = p4.add_run("In Greek, kairos means the right moment. KAIROS is adaptive signal control on existing roadside CCTV, with video kept local and safety rules in charge.")
    r4.font.name, r4.font.size, r4.font.color.rgb = "Calibri", Pt(9.2), RGBColor(0xCB, 0xD5, 0xE1)

    gap = doc.add_paragraph()
    gap.paragraph_format.space_after = Pt(4)

    body(doc, "Team UNCHARTED  |  Vellore Institute of Technology, Chennai, India  |  2027 WFEO Hackathon, Challenge 3  |  UN SDGs: 9, 11, 13, 3.6", bold_lead="Submission: ", size=9.2)
    body(doc, "Satyam Sharma (CSE Data Science), Jignesh Mishra (CSE AI & Robotics), Tanmay Soni (CSE AIML), Naman (CSE Data Science)", bold_lead="Team: ", size=9.0, after=6)

    card_row(doc, [
        ("No digging.", "Reuses existing CCTV poles.\nZero asphalt cutting."),
        ("No raw video leaving.", "Frames processed & discarded\ninside the roadside cabinet."),
        ("No unchecked AI.", "AI proposes, rules decide.\nDeterministic Safety Shield."),
    ], bg=TEAL_BG, accent=TEAL_HEX)

    body(doc, "One conventional adaptive junction costs as much as 11+ KAIROS retrofits, and KAIROS needs no road cutting at all. In our Chennai OMR peak-hour simulation, fixed-time signals hold ambulances for 533 s. KAIROS clears them in 101 s, using an emergency-vehicle flag plus the cameras already at the intersection.", size=10.5, after=6)

    card_row(doc, [
        ("-11.3% to -22.9%", "Held-out delay (p<0.02)"),
        ("15% to 81%*", "Ambulance transit (rule + AI)*"),
        ("+11.8% to +24.9%", "Completed trips"),
        ("3.56 ms", "Policy CPU (57 junc)"),
        ("~94% lower", "5-yr TCO (retrofit)"),
    ], bg=GREY_BG, accent=NAVY_HEX)

    doc.add_picture("assets/pipeline_strip.png", width=Inches(6.6))
    callout(doc, "Status", "Validated in a SUMO digital twin and a working shadow-mode software prototype. A field pilot is the next phase. *Ambulance averages include trips still unfinished at the 1,200 s cap. Costs are team estimates.", kind="grey")

    # ==================== PAGE 2: PROBLEM -> OUR ANSWER ====================
    doc.add_page_break()
    sec_header(doc, "1. Problem and Our Answer", "Adaptive control is out of reach not for lack of algorithms, but for lack of affordable sensing and trusted safety.")

    card_row(doc, [
        ("High Cost", "$15k-$32k+ per junction\nfor loop/ATCS installations\n(est.; e.g., [16])."),
        ("Fragile Sensors", "Buried loops fail under\npotholes, monsoons, and\nmixed Indian traffic."),
    ], bg=GREY_BG, accent=NAVY_HEX)
    card_row(doc, [
        ("Trust & Privacy", "Cloud video exposes PII;\ncities reject black-box\nAI on live signals."),
        ("Vendor Lock-In", "Proprietary cabinets\nblock incremental sensor\nand software upgrades."),
    ], bg=GREY_BG, accent=NAVY_HEX)

    callout(doc, "Key Takeaway", "Retrofitting existing roadside cameras removes the main capital barrier to adaptive signal control.", kind="teal")

    body(doc, "Our Answer in Three Moves", bold_lead="", size=11.5, after=4)
    bullet(doc, "1. No digging (Existing Cameras): ", "Reuse overhead CCTV poles already standing at urban intersections. Extract numerical queue counts locally rather than cutting pavement for inductive loops [1, 5].")
    bullet(doc, "2. AI proposes, physics anchors: ", "Start from a traffic-theory Physics Prior and apply bounded Graph Residual adjustments (alpha = 0.5) so one compact model transfers cleanly across unseen Indian networks.")
    bullet(doc, "3. Deterministic Safety Shield + Watchdog: ", "Every candidate phase passes a deterministic Safety Shield and a three-tier Watchdog. Physical relay actuation stays unconditionally disabled in this software prototype.")

    body(doc, "", bold_lead="Related Work", size=10.6, after=2)
    body(doc, "Classical adaptive systems such as SCOOT [12], SCATS [13], and decentralized SURTRAC [14] (surveyed in [6]) pioneered responsive control using dedicated roadside detectors, while Indian municipal ATCS deployments often carry high per-junction hardware costs. Software-only tools such as Google Project Green Light [15] (piloted in Kolkata, Bengaluru, and Hyderabad) provide offline timing recommendations from aggregated Maps trends without new hardware, but do not run real-time closed-loop switching or live preemption. In RL control, CoLight [7], PressLight [8], MPLight [9], and MaxPressure [4] (building on Webster [10]) advance multi-junction coordination. KAIROS differentiates itself by combining edge-local 4 s closed-loop control on existing CCTV, a bounded residual over a traffic-theory prior, and an external deterministic Safety Shield.")

    # ==================== PAGE 3: ARCHITECTURE ====================
    # page break removed to avoid blank space
    sec_header(doc, "2. Four-Layer Architecture (Output 1)", "See -> Protect -> Decide -> Guard: clean separation between perception, privacy, AI, and safety.")
    fig(doc, "paper_figures_v2/fig1_architecture.png", "Figure 1: KAIROS modular four-layer ITS architecture separating sensing, privacy, AI, and safety.")

    bullet(doc, "Layer 1 (See - Sensing): ", "Single-junction CCTV prototype extracts approach counts, queues, and occupancy into a unified 82-dimensional numeric schema. The schema is sensor-flexible: radar, loops or V2X feeds can be added through an adapter with site calibration.")
    bullet(doc, "Layer 2 (Protect - Privacy-by-Design): ", "Video frames are processed locally inside the roadside cabinet and discarded in volatile memory by default. Encrypted inter-junction transport is specified for field deployment, and JSONL decision logging (v1.0) is already implemented.")
    bullet(doc, "Layer 3 (Decide - Traffic-Theory + Graph AI): ", "Combines a Physics Prior with a shared-parameter GATv2 [3] + GRU Graph Residual (67,075 FP32 trainable parameters, ~268 KB raw weights; 832.9 KB serialized PyTorch checkpoint including critic/metadata).")
    bullet(doc, "Layer 4 (Guard - Safety Shield + Watchdog): ", "Deterministic rules enforce clearances, spillback/wrong-side vetoes, and emergency preemption in simulation. A three-tier software Watchdog handles latency overruns, malformed inputs, and stale feeds.")
    callout(doc, "Hard Boundary", "Neural output never drives a signal head directly. AI proposes, rules decide.", kind="teal")

    # ==================== PAGE 4: THE BRAIN + THE GUARD ====================
    # page break removed to avoid blank space
    sec_header(doc, "3. The Brain and the Guard", "A traffic-theory anchor prevents overfitting, while rule-based guards and a traffic-light Watchdog provide clear fallback paths.")
    fig(doc, "paper_figures_v2/fig2_brain_watchdog.png", "Figure 2: Hybrid decision flow (Physics Prior + 0.5x Graph Residual) and three-tier Watchdog state machine.")

    body(doc, "", bold_lead="Training Summary (Recurrent PPO [11])", size=10.5, after=2)
    bullet(doc, "Multi-topology curriculum: ", "Trained for 600 episodes across 16 networks (3 real OSM Indian corridors + 13 synthetic grids) under 0.45x to 1.75x demand scaling.")
    bullet(doc, "Why alpha = 0.5: ", "Scaling learned residuals by 0.5 at inference preserves multi-junction coordination while curbing post-anchor drift on unseen radial and linear layouts (Appendix D).")
    bullet(doc, "Emission metric clarity: ", "Training uses a fast count-based proxy; all evaluation CO2 values in this report come directly from SUMO's vehicular emission model [2].")

    body(doc, "", bold_lead="Safety Shield Rules (Implemented in Simulation)", size=10.5, after=2)
    bullet(doc, "1. Emergency Priority: ", "Polls emergency approaches every 2 s and clears green corridors through mandatory clearance intervals. In deployment, emergency vehicles are identified through a dispatch/GPS feed or V2X/RFID priority tag, not camera images alone; the Safety Shield consumes a simple emergency-approach flag, so the source can be swapped.")
    bullet(doc, "2. Spillback & Blockage Veto: ", "Masks out green phases feeding saturated or blocked downstream links.")
    bullet(doc, "3. Wrong-Side Protection: ", "Vetoes conflicting greens when wrong-side counter-flow hazards appear.")
    bullet(doc, "4. Clearance & Emergency-Aware Soft Max-Red Cap: ", "Enforces 3 s yellow, 5 s min-green, 8 s / 11 s switch gaps, and a 150 s soft max-red cap that explicitly defers during active emergency preemption or wrong-side hazards. This cuts worst-case Chennai starvation from 1,200 s to 247 s (and Bengaluru to 481 s when emergencies hold corridors) without overriding safety; hard pedestrian min-walk and IRC:93 timings are committed for Phase 2.")

    # ==================== PAGE 5: PROOF 1 - DELAY & THROUGHPUT ====================
    # page break removed to avoid blank space
    sec_header(doc, "4. Proof 1: Delay and Throughput (Output 3)", "Lowest mean delay in 3 of 4 cities, and the only controller that beats Fixed-Time in all four.")

    callout(doc, "Simulation Setup", "Training networks: 3 real OSM Indian corridors (Kolkata Park Street, Ahmedabad CG Road, Mumbai Fort) + 13 synthetic grids. Evaluation networks: 4 OSM-derived Indian cities excluded from gradient training. Strictly untouched headline cities are Hyderabad Abids (-22.9%) and Chennai OMR (-11.3%); Delhi CP† (radial ring) and Bengaluru MG Rd† (linear arterial) were used to select alpha = 0.5 across opposite geometries rather than a single-city validation split. Demand: oversaturated peak-window stress scenarios (not calibrated to field traffic counts) with mixed Indian classes over 1,200 s, seeds 42-46 [2]; reported time loss averages include both arrived and still-active vehicles at t = 1,200 s. Baselines use default OSM/SUMO Fixed-Time and gap-out Actuated parameters without site-specific Webster retuning (explaining why Actuated degrades in Delhi radial queues), plus MaxPressure [4] and Prior-Only (alpha = 0).", kind="grey")

    body(doc, "", bold_lead="Table 1: Mean vehicle time loss (s, mean +/- SD across 5 seeds; † used for alpha = 0.5 selection).", size=9.2, after=2)
    table(doc,
          ["Controller", "Delhi CP† (s)", "Hyderabad (s)", "Chennai (s)", "Bengaluru† (s)"],
          [
              ["Fixed-Time", "387.6 +/- 16.6", "422.0 +/- 3.9", "631.3 +/- 14.4", "500.9 +/- 22.8"],
              ["Actuated (Loop)", "491.3 +/- 38.1", "361.9 +/- 8.2", "602.9 +/- 20.2", "407.8 +/- 31.9"],
              ["MaxPressure", "516.4 +/- 35.9", "367.1 +/- 12.3", "614.5 +/- 19.6", "518.4 +/- 12.7"],
              ["Prior-Only (a=0)", "529.2 +/- 20.6", "349.6 +/- 35.8", "579.7 +/- 10.2", "386.1 +/- 14.9"],
              ["KAIROS (a=0.5)", "336.8 +/- 12.6", "325.2 +/- 18.1", "559.6 +/- 19.2", "419.0 +/- 14.7"],
          ],
          [1.50, 1.30, 1.30, 1.30, 1.30], hl="KAIROS")

    fig(doc, "paper_figures_v2/fig3_consistency_dotplot.png", "Figure 3: KAIROS is the only controller consistently faster than Fixed-Time across all four cities (5 seeds; † used to select alpha).")
    body(doc, "The learned residual's biggest win is Delhi (-36.4%), where the Prior alone is 36.5% slower than Fixed-Time. It adds smaller gains in Hyderabad (-7.0%) and Chennai (-3.5%). Bengaluru is the one city where Prior-Only is faster (386.1 s vs 419.0 s). Across all four cities, KAIROS lifts completed trips by +11.8% to +24.9% and achieves statistically significant delay reductions vs. Fixed-Time (paired 5-seed t-test, p < 0.02 in every city: Delhi p = 0.0175, Hyderabad p = 0.0002, Chennai p = 0.0016, Bengaluru p = 0.0049).", bold_lead="Value of the Learned Residual: ")

    # ==================== PAGE 6: PROOF 2 - EMERGENCIES & SAFETY ====================
    # page break removed to avoid blank space
    sec_header(doc, "5. Proof 2: Emergencies and Safety", "Rules, not neurons, handle emergencies and wrong-side traffic. That supports a staged deployment pathway.")

    fig(doc, "paper_figures_v2/fig4_ambulance_dumbbell.png", "Figure 4: Emergency-aware control cuts ambulance transit 15.3% to 81.0% across all four cities with 3.0/3.0 completed trips in Delhi, Hyderabad, and Chennai († used to select alpha; * includes right-censored trips).")
    body(doc, "Emergency gains come primarily from rule-based emergency preemption (which Fixed-Time lacks) paired with learned corridor coordination. A like-for-like Fixed-Time + preemption benchmark is the next test. Across 5 seeds, KAIROS completes 3.0/3.0 emergency trips (0 censored) in Delhi (147.8 s vs 183.2 s, -19.3%), Hyderabad (99.9 s vs 241.5 s, -58.6%), and Chennai (101.3 s vs 533.2 s, -81.0%, where Fixed-Time leaves 0.4 trips/seed right-censored, inflating its mean). In Bengaluru, KAIROS matches Fixed-Time completion (2.8/3.0) while cutting mean transit by -15.3% (485.0 s vs 572.6 s) and completed-trip median from 459.2 s to 375.1 s.")

    fig(doc, "paper_figures_v2/fig5_chaos_shield.png", "Figure 5: In Bengaluru compound chaos, enabling the Safety Shield cuts delay 7.5%, ambulance transit 22.2%, and wrong-side exposure to 0.0 junction-seconds (by construction, given hazard flag).")
    callout(doc, "Key Takeaway", "Emergency gains come mostly from rule-based preemption plus learned corridor coordination. In Bengaluru chaos, the Shield brings wrong-side exposure to 0.0 junction-seconds by construction, given the hazard flag. The Delhi trade-off is in Appendix B.", kind="teal")

    # ==================== PAGE 7: PROOF 3 - ROBUSTNESS & HONEST SCOPE ====================
    # page break removed to avoid blank space
    sec_header(doc, "6. Proof 3: Robustness and Edge Cases", "Holds up under 30% synthetic perception noise, with edge cases and next steps.")

    fig(doc, "paper_figures_v2/fig6_noise_curve.png", "Figure 6: Synthetic noise stress test on Delhi CP (5 seeds). KAIROS beats clean Fixed-Time even at 30% noise / 20% lane drops.")
    body(doc, "Fixed-Time uses no sensors and is unaffected by perception noise (shown as a flat reference). At moderate noise (15% / 10% drop), KAIROS (325.7 +/- 9.1 s) is statistically indistinguishable from clean operation (336.8 +/- 12.6 s). The single-junction CCTV adapter is a shape-compatible 82-dim approximation whose bounding-box occupancy and zero-approximated downstream pressure require site-specific calibration in Phase 1.", bold_lead="Noise & Sim-to-Real Note: ")

    table(doc,
          ["Area", "Result", "What it means / Next step"],
          [
              ["Bengaluru MG Rd", "Bengaluru is the one city where simpler controllers are faster on average (Prior-Only 386.1 s, Actuated 407.8 s, KAIROS 419.0 s). KAIROS still beats Fixed-Time by 16.4% (p = 0.0049) and stays stable in all four cities.", "Prior-Only falls behind Fixed-Time in Delhi (+36.5%)."],
              ["Wait-Time Gini", "Higher than Fixed-Time in Hyderabad (0.500 vs 0.468), Chennai (0.442 vs 0.377), and Bengaluru (0.506 vs 0.413).", "KAIROS cuts average delay, but wait times are less even in 3 of 4 cities. Phase 2: evaluate a fairness penalty in the reward."],
              ["Phase Starvation", "The 150 s soft cap cut Chennai's worst-case phase wait from 1,200 s to 247 s (156 s Delhi, 181 s Hyderabad, 481 s Bengaluru).", "Hard IRC limits are tuned in Phase 2."],
              ["Pedestrians", "Not explicitly modeled in current SUMO demand.", "Pedestrian phases are the first Phase 2 item: fixed minimum walk and clearance intervals, independent of the AI."],
          ],
          [1.30, 2.50, 2.90], hl=None, size=8.4)

    # ==================== PAGE 8: CAN A CITY AFFORD IT? ====================
    # page break removed to avoid blank space
    sec_header(doc, "7. Can a City Afford It? (Output 2)", "One loop-based junction's upfront budget retrofits 11+ junctions using existing municipal CCTV.")

    fig(doc, "paper_figures_v2/fig7_cost_tco.png", "Figure 7: Estimated 5-year TCO per junction (planning ranges).")

    table(doc,
          ["Cost Item (Per Junction, Est. USD)", "Scenario A: CCTV Retrofit", "Scenario B: New Cameras", "Conventional Loops"],
          [
              ["Edge Compute + Cabinet (IP65, NC relay, UPS)", "450 - 900", "600 - 1,100", "4,000 - 8,000"],
              ["Sensors / Pole Cameras (4x IP if absent)", "0 (Existing CCTV)", "600 - 1,200", "8,000 - 16,000"],
              ["Installation, Cabling & Calibration", "200 - 450", "400 - 800", "3,000 - 8,000"],
              ["Total Estimated Upfront CAPEX", "650 - 1,350", "1,600 - 3,100", "15,000 - 32,000+"],
              ["5-Year Power, 4G & Maintenance", "750 - 1,750", "1,050 - 2,100", "8,500 - 22,500"],
              ["Total Estimated 5-Year TCO", "1,400 - 3,100", "2,650 - 5,200", "23,500 - 54,500+"],
          ],
          [2.45, 1.40, 1.40, 1.45], hl="Total Estimated", size=8.3)

    card_row(doc, [
        ("67,075 Params", "~268 KB FP32 weights\n832.9 KB .pt checkpoint"),
        ("3.56 ms CPU", "57-junc policy mean\n(>730x headroom at p99)"),
        ("37.4 kbps Raw", "<1% of representative\n4,000 kbps 1080p stream"),
    ], bg=TEAL_BG, accent=TEAL_HEX)

    bullet(doc, "Roadside Hardware Resilience: ", "IP65/IP66 fanless aluminum enclosure (45-50 C Indian summers), DIN-rail surge protection + 12V/24V mini-UPS, and opto-isolated normally-closed (NC) bypass relay that mechanically hands control back to legacy cabinet timers on power loss or hang.")
    callout(doc, "Cost basis", "Team estimates from typical commercial ranges, with a public Indian tender [16] as a reference point. Final figures come from local municipal tenders. [16] implies about INR 23 lakh (roughly USD 26k to 27k) per junction (INR 7.46 crore over 32 junctions).", kind="grey")

    # ==================== PAGE 9: ROLLOUT + IMPACT ====================
    # page break removed to avoid blank space
    sec_header(doc, "8. Rollout Plan and Societal Impact", "Gated three-phase deployment backed by five engineering disciplines and measurable SDG alignment.")

    fig(doc, "paper_figures_v2/fig8_rollout_timeline.png", "Figure 8: Three-phase rollout from passive Shadow Mode to full adaptive corridor control.")

    body(doc, "", bold_lead="Multidisciplinary Maintenance (5 Disciplines)", size=10.0, after=2)
    body(doc, "Current hackathon team is CS/AI; field deployment is structured across 5 municipal partner disciplines: AI/Software (audit logs), Electronics (NC bypass relays/UPS interfacing with legacy controllers via opto-isolated advisory I/O), Civil/Traffic (IRC timings & pedestrian intervals), Telecom (police/municipal CCTV RTSP tap & 4G telemetry), and Cybersecurity (zero-PII local compliance).", size=9.4, after=6)

    card_row(doc, [
        ("SDG 9", "Inclusive ITS upgrade\n11+ retrofits per\n1 loop junction."),
        ("SDG 11", "+11.8% to +24.9%\nmore completed trips\nin congested cores."),
        ("SDG 3.6", "15.3% to 81.0%*\nfaster amb (rule+AI);\nwrong-side veto guard."),
        ("SDG 13", "-3.9% to -10.9% CO2\nper 20-min peak window\n(SUMO emission model)."),
    ], bg=GREY_BG, accent=TEAL_HEX)

    body(doc, "Per-window SUMO emissions drop 3.9% to 10.9% across the four cities (e.g., 121.8 kg saved per 20-minute peak window on Hyderabad Abids, 1,112.6 kg to 990.8 kg). Depending on actual daily congested hours (1.5 to 4 peak hours/day over 300 days), this corresponds to an illustrative range of ~160 to 438 tonnes CO2/year per corridor.", size=9.0)

    # ==================== PAGE 10: RUBRIC + SCOPE + CONCLUSION ====================
    # page break removed to avoid blank space
    sec_header(doc, "9. WFEO Rubric Alignment, Scope and Conclusion", "How KAIROS maps to the WFEO judging criteria and where the current prototype stops.")

    table(doc,
          ["WFEO Criterion", "KAIROS Evidence", "Where to Verify"],
          [
              ["Innovation (15%)", "Traffic-theory Physics Prior + bounded 0.5x Graph Residual + external Safety Shield.", "Sec 2-3, Fig 1-2"],
              ["Design / Technical (20%)", "5-seed benchmarks (4 cities, 2 held out), Shield ablation, 30% noise test, 22/22 local pytests.", "Sec 4-6, App A-C"],
              ["Feasibility (20%)", "3.56 ms CPU policy, 37.4 kbps raw payload, IP65 + NC bypass cabinet, 3-phase rollout.", "Sec 7-8, Fig 8, App E"],
              ["Affordability & Sust. (15%)", "Team BOM: ~94.0-94.3% lower 5-yr TCO (retrofit) / ~88.7-90.5% (new cameras).", "Sec 7, Fig 7"],
              ["Inclusiveness / Impact (20%)", "Zero-trenching access for Tier-2/3 cities, faster ambulances, higher trip throughput.", "Sec 5 & 8, Fig 4"],
              ["Prototype (10%)", "Runnable SUMO twin, SUMO-free advisory edge runtime, 82-dim CCTV prototype.", "Sec 4-6, App C"],
          ],
          [1.30, 4.15, 1.25], hl=None, size=8.4)

    callout(doc, "Scope", "What is proven today and what comes next. (1) Proven: SUMO digital twin plus an advisory shadow-mode prototype with the relay output hard-locked off. Next: a live field pilot. (2) The CCTV adapter produces the same 82-dim schema. Matching its values to simulator features is the first Phase 1 calibration task. (3) Ambulance averages include unfinished trips at the 1,200 s cap, and per-city counts are in Sec 5 and Appendix A. (4) Pedestrians, IRC cabinet timings and encrypted inter-cabinet links are Phase 2 milestones.", kind="grey")

    body(doc, "", bold_lead="Conclusion", size=10.8, after=2)
    body(doc, "Smart urban mobility should not require multi-million-dollar road trenching. By combining existing cameras, a traffic-theory anchor, and deterministic safety rules, KAIROS delivers reliable congestion and emergency gains within the budget of growing cities. AI proposes, rules decide: the right moment to turn green.", size=10.2, after=4)
    body(doc, "Code Repository: [Insert GitHub URL]   |   5-Minute Demo Video: [Insert Video URL]", bold_lead="Links: ", size=9.2)

    # ==================== PAGE 11: REFERENCES ====================
    # page break removed to avoid blank space
    sec_header(doc, "10. References", "Literature, technical handbooks, and public municipal benchmarks cited above.")
    refs = [
        "[1] World Federation of Engineering Organizations (WFEO), 2027 WFEO Hackathon on Sustainable Transport Engineering: Challenge 3, 2026. https://worldengineeringday.net/",
        "[2] Lopez, P. A., et al., Microscopic Traffic Simulation using SUMO, IEEE ITSC, pp. 2575-2582, 2018.",
        "[3] Brody, S., Alon, U., and Yahav, E., How Attentive are Graph Attention Networks? (GATv2), ICLR, 2022.",
        "[4] Varaiya, P., Max Pressure Controller for Arbitrary Networks of Signalized Intersections, Transportation Research Part C, vol. 36, pp. 177-195, 2013.",
        "[5] Klein, L. A., Mills, M. K., and Gibson, D. R. P., Traffic Detector Handbook (3rd Ed.), FHWA-HRT-06-108, U.S. DOT, Oct. 2006.",
        "[6] Wei, H., Zheng, G., Gayah, V., and Li, Z., A Survey on Traffic Signal Control Methods, arXiv:1904.08117 (v3), Jan. 2020.",
        "[7] Wei, H., et al., CoLight: Learning Network-level Cooperation for Traffic Signal Control, ACM CIKM, pp. 1913-1922, 2019.",
        "[8] Wei, H., et al., PressLight: Learning Max Pressure Control to Coordinate Traffic Signals in Arterial Network, ACM KDD, pp. 1290-1298, 2019.",
        "[9] Chen, C., et al., Toward a Thousand Lights: Decentralized Deep Reinforcement Learning for Large-Scale Traffic Signal Control (MPLight), AAAI, 2020.",
        "[10] Webster, F. V., Traffic Signal Settings, Road Research Technical Paper No. 39, HMSO, London, 1958.",
        "[11] Schulman, J., et al., Proximal Policy Optimization Algorithms, arXiv:1707.06347, 2017.",
        "[12] Hunt, P. B., et al., SCOOT - A Traffic Responsive Method of Coordinating Signals, TRRL Laboratory Report 1014, 1981.",
        "[13] Sims, A. G., and Dobinson, K. W., The Sydney Coordinated Adaptive Traffic (SCAT) System Philosophy and Benefits, IEEE Trans. Veh. Technol., 1980.",
        "[14] Smith, S., Barlow, G., Xie, X.-F., and Rubinstein, Z., SURTRAC: Scalable Urban Traffic Control, Proc. TRB 92nd Annual Meeting, Jan. 2013.",
        "[15] Google Research, Project Green Light: Using AI to Reduce Traffic Emissions, https://sites.research.google/gr/greenlight/ (piloted in Kolkata, Bengaluru, Hyderabad).",
        "[16] PTI (via ThePrint), Gurugram to get smart traffic lights at 32 key junctions (GMDA Phase 2, INR 7.46 crore), Oct. 17, 2024. https://theprint.in/india/gurugram-to-get-smart-traffic-lights-at-32-key-junctions/2315213/",
    ]
    for r in refs:
        body(doc, r, size=9.0, after=2.5)

    # ==================== APPENDIX ====================
    doc.add_page_break()
    sec_header(doc, "Appendix: Extended Tables, Implementation Details & Training Diagnostics", "Complete 5-seed metrics, chaos ablation, CPU latency, and software test inventory.")

    body(doc, "Appendix A: Extended 5-Seed Metrics (Means Across Seeds 42-46; p95 = Mean of Seed-Level 95th-Percentile Vehicle TimeLoss)", bold_lead="", size=9.8, after=3)
    table(doc,
          ["City (KAIROS vs Fixed)", "p95 (s)", "CO2 (kg)", "Amb (s)", "Arrived", "Gini", "MaxStarve (s)"],
          [
              ["Delhi CP† - Fixed", "937.5", "1,180.0", "183.2", "956.4", "0.477", "~90-120*"],
              ["Delhi CP† - KAIROS", "701.7", "1,114.8", "147.8 (3/0)", "1,069.2", "0.433", "156"],
              ["Hyderabad - Fixed", "958.2", "1,112.6", "241.5", "893.8", "0.468", "~90-120*"],
              ["Hyderabad - KAIROS", "756.1", "990.8", "99.9 (3/0)", "1,060.0", "0.500", "181"],
              ["Chennai - Fixed", "1,098.8", "1,237.9", "533.2", "423.4", "0.377", "~90-120*"],
              ["Chennai - KAIROS", "1,081.0", "1,189.9", "101.3 (3/0)", "528.8", "0.442", "247"],
              ["Bengaluru† - Fixed", "971.5", "1,247.4", "572.6", "744.0", "0.413", "~90-120*"],
              ["Bengaluru† - KAIROS", "941.1", "1,139.5", "485.0 (2.8/0.2)", "848.8", "0.506", "481"],
          ],
          [1.80, 0.78, 0.85, 0.78, 0.82, 0.72, 0.95], hl="KAIROS", size=8.0)

    body(doc, "*Fixed-Time cycles all phases continuously (~90-120 s configured cycle length, not measured); † used for alpha = 0.5 selection.", size=8.3, after=6)
    body(doc, "", bold_lead="Appendix B: Delhi CP Chaos Ablation (5 Seeds, Blockage + Wrong-Side)", size=9.8, after=2)
    body(doc, "Unlike Bengaluru, Delhi Shield ON reduces wrong-side exposure by 18% (58.8 to 48.2 junc-s, close to Actuated at 47.0) with a +3.4% delay trade-off vs Shield OFF (336.9 vs 325.9 s). Delhi ambulance transit (150.5 s) is unchanged from clean Delhi under the configured incident timing.", size=8.6, after=3)
    table(doc,
          ["Controller", "TimeLoss (s)", "p95 (s)", "CO2 (kg)", "Amb (s)", "Wrong-Side (junc-s)"],
          [
              ["Actuated (Loop)", "494.3 +/- 41.4", "877.3", "1,359.2", "165.7", "47.0"],
              ["KAIROS (Shield OFF)", "325.9 +/- 15.8", "718.8", "1,093.6", "159.7", "58.8"],
              ["KAIROS (Shield ON)", "336.9 +/- 14.5", "717.5", "1,113.5", "150.5", "48.2"],
          ],
          [1.65, 1.25, 0.85, 0.95, 0.85, 1.15], hl="Shield ON", size=8.2)

    body(doc, "Appendix C: Implementation Files, Flags & 22-Test Automated Suite", bold_lead="", size=9.8, after=2)
    body(doc, "Core modules: src/model/unified_policy.py | src/env/safety_shield.py | src/edge/runtime.py | src/edge/cctv_adapter.py | tests/test_edge_runtime.py", size=8.6, mono=True, after=2)
    body(doc, "Key constants: DECISION_INTERVAL=4s, YELLOW_DURATION=3s, MIN_GREEN_ACTUAL=5s, MAX_GREEN_PHASES=12, alpha=0.5, schema_version=1.0, actuate_relays=False (unconditional).", size=8.6, mono=True, after=2)
    body(doc, "Verification: python -m pytest -q passes 22/22 seeded local CPU and randomized fuzz tests covering Watchdog config validation, strict Boolean shadow_mode and mask dtypes, integer-dtype edge_index, complex/ragged container rejection, GRU hidden-state reset on Tier 2/3 fallback, mask-checked emergency advisories, versioned JSONL audit logs, and 82-dim CCTV shape compatibility. Tests run on Python 3.14. Packaging for Python 3.10-3.12 is the next step.", size=8.6, after=4)

    body(doc, "Appendix D: Training Convergence and Cross-City Alpha Pareto", bold_lead="", size=9.8, after=2)
    fig(doc, "paper_figures_pro/06_training_and_alpha_pareto.png", "Figure A1: 600-episode R-PPO convergence (left) and cross-city alpha calibration Pareto frontier (right).", w=3.85)

    body(doc, "Appendix E: CPU Policy Inference Latency (200 Timed Passes; 720p E2E CPU: 13.48 ms MOG2 / 77.11 ms YOLOv8n)", bold_lead="", size=9.8, after=2)
    table(doc,
          ["Corridor Scale", "Params (Raw FP32)", "Checkpoint (.pt)", "Mean CPU (ms)", "p99 CPU (ms)", "Headroom vs 4s"],
          [
              ["12 Junctions", "67,075 (~268 KB)", "832.9 KB", "2.27", "3.64", "> 1,090x"],
              ["25 Junctions", "67,075 (~268 KB)", "832.9 KB", "2.83", "4.49", "> 890x"],
              ["57 Junctions", "67,075 (~268 KB)", "832.9 KB", "3.56", "5.41", "> 730x"],
          ],
          [1.15, 1.25, 1.05, 1.05, 1.05, 1.15], hl=None, size=8.2)

    out = "UNCHARTED_KAIROS_WFEO2027.docx"
    doc.save(out)
    print(f"[DONE] Redesigned submission saved -> {os.path.abspath(out)}")


if __name__ == "__main__":
    build()
