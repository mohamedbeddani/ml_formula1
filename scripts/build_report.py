"""Builds report/F1_incident_risk_report.pdf (project condition 6).

python scripts/build_report.py
Figures come from presentation/images/ (exported from the notebooks); numbers from models/ and processed/.
"""
from pathlib import Path

import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image as RLImage, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "presentation" / "images"
OUT = ROOT / "report" / "F1_incident_risk_report.pdf"

# ------------------------------------------------------------------ fonts and styles
F = "C:/Windows/Fonts/"
for name, file in [("Body", "calibri.ttf"), ("Body-B", "calibrib.ttf"), ("Body-I", "calibrii.ttf"),
                   ("Body-BI", "calibriz.ttf"), ("Mono", "consola.ttf")]:
    pdfmetrics.registerFont(TTFont(name, F + file))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-B", italic="Body-I", boldItalic="Body-BI")

RED = colors.HexColor("#E10600")
DARK = colors.HexColor("#15151E")
GREY = colors.HexColor("#5D6070")
LIGHT = colors.HexColor("#F3F3F5")

st = {
    "body": ParagraphStyle("body", fontName="Body", fontSize=10.5, leading=14.2, alignment=TA_JUSTIFY, spaceAfter=6),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=10.5, leading=14, leftIndent=14, bulletIndent=4,
                             spaceAfter=2),
    "h1": ParagraphStyle("h1", fontName="Body-B", fontSize=19, leading=23, textColor=DARK, spaceBefore=4,
                         spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName="Body-B", fontSize=13.5, keepWithNext=1, leading=17, textColor=RED, spaceBefore=10,
                         spaceAfter=5),
    "h3": ParagraphStyle("h3", fontName="Body-B", fontSize=11, keepWithNext=1, leading=14, textColor=DARK, spaceBefore=6,
                         spaceAfter=3),
    "cap": ParagraphStyle("cap", fontName="Body-I", fontSize=9, leading=11.5, textColor=GREY, alignment=TA_CENTER,
                          spaceBefore=3, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=9, leading=11),
    "cellb": ParagraphStyle("cellb", fontName="Body-B", fontSize=9, leading=11, textColor=colors.white),
    "eq": ParagraphStyle("eq", fontName="Body-I", fontSize=10.5, leading=15, alignment=TA_CENTER, spaceBefore=2,
                         spaceAfter=8),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.5, leading=11, backColor=LIGHT, borderPadding=6,
                           leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=10),
    "toc1": ParagraphStyle("toc1", fontName="Body-B", fontSize=11, leading=16, leftIndent=0),
    "toc2": ParagraphStyle("toc2", fontName="Body", fontSize=10, leading=13, leftIndent=16),
}


class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2.2 * cm,
                         bottomMargin=2 * cm, title="F1 Incident Risk: predicting crashes before they happen",
                         author="[Group members]", subject="Machine learning mini-project report")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("cover", [frame], onPage=cover_page),
                               PageTemplate("body", [frame], onPage=body_page)])

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            level = 0 if f.style.name == "h1" else 1
            text = f.getPlainText()
            key = f"h{self.seq.nextf('heading')}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=level, closed=level > 0)
            self.notify("TOCEntry", (level, text, self.page, key))


def cover_page(c, doc):
    w, h = A4
    c.setFillColor(DARK)
    c.rect(0, h - 9.5 * cm, w, 9.5 * cm, fill=1, stroke=0)
    c.setFillColor(RED)
    c.rect(0, h - 9.8 * cm, w, 0.3 * cm, fill=1, stroke=0)
    # chequered strip
    s = 0.45 * cm
    for i in range(int(w / s) + 1):
        for j in range(2):
            if (i + j) % 2 == 0:
                c.setFillColor(colors.white)
                c.rect(i * s, h - 9.8 * cm - (j + 1) * s, s, s, fill=1, stroke=0)
    c.setFillColor(DARK)
    for i in range(int(w / s) + 1):
        for j in range(2):
            if (i + j) % 2 == 1:
                c.rect(i * s, h - 9.8 * cm - (j + 1) * s, s, s, fill=1, stroke=0)


def body_page(c, doc):
    w, h = A4
    c.setStrokeColor(RED)
    c.setLineWidth(1.2)
    c.line(doc.leftMargin, h - 1.5 * cm, w - doc.rightMargin, h - 1.5 * cm)
    c.setFont("Body-B", 8.5)
    c.setFillColor(DARK)
    c.drawString(doc.leftMargin, h - 1.3 * cm, "F1 INCIDENT RISK")
    c.setFont("Body", 8.5)
    c.setFillColor(GREY)
    c.drawRightString(w - doc.rightMargin, h - 1.3 * cm, "Machine learning mini-project report")
    c.drawCentredString(w / 2, 1.1 * cm, str(doc.page))


# ------------------------------------------------------------------ helpers
story = []
FIG = [0]
TAB = [0]


def P(text, style="body"):
    story.append(Paragraph(text, st[style]))


def H1(text):
    story.append(PageBreak())
    P(text, "h1")


def bullets(items):
    for it in items:
        story.append(Paragraph(it, st["bullet"], bulletText="•"))
    story.append(Spacer(1, 4))


def fig(name, width_cm, caption):
    FIG[0] += 1
    path = IMG / name
    iw, ih = Image.open(path).size
    w = width_cm * cm
    img = RLImage(str(path), width=w, height=w * ih / iw)
    story.append(KeepTogether([img, Paragraph(f"<b>Figure {FIG[0]}.</b> {caption}", st["cap"])]))


def table(rows, widths, caption, highlight=None, align_right_from=1):
    """rows[0] = header. highlight = index of a row to emphasise."""
    TAB[0] += 1
    data = [[Paragraph(str(c), st["cellb"]) for c in rows[0]]]
    for r in rows[1:]:
        data.append([Paragraph(str(c), st["cell"]) for c in r])
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), DARK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
             ("LINEBELOW", (0, 0), (-1, 0), 1.2, RED), ("LINEBELOW", (0, -1), (-1, -1), 0.6, GREY),
             ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    if highlight is not None:
        style += [("BACKGROUND", (0, highlight), (-1, highlight), colors.HexColor("#FFE3E1"))]
    t.setStyle(TableStyle(style))
    story.append(KeepTogether([Paragraph(f"<b>Table {TAB[0]}.</b> {caption}", st["cap"]), t, Spacer(1, 10)]))


def f3(x):
    return f"{x:.3f}"


# ------------------------------------------------------------------ numbers from the result files
val = pd.read_csv(ROOT / "models" / "validation_comparison.csv", index_col=0)
rot = pd.read_csv(ROOT / "models" / "hybrid" / "rotation_results.csv")
hp = pd.read_csv(ROOT / "models" / "hparam_search" / "search_results.csv")
final = pd.read_csv(ROOT / "models" / "hparam_search" / "final_test.csv", index_col=0)
p2f = pd.read_csv(ROOT / "models" / "hybrid" / "past_to_future_results.csv", index_col=0)
rules = pd.read_csv(ROOT / "processed" / "association_rules" / "rules_checked.csv")
clean = pd.read_csv(ROOT / "processed" / "clean" / "cleaning_log.csv")

# ================================================================== COVER
story.append(Spacer(1, 1.2 * cm))
story.append(Paragraph("MACHINE LEARNING · MINI-PROJECT", ParagraphStyle(
    "k", fontName="Body-B", fontSize=10, textColor=RED, leading=14)))
story.append(Spacer(1, 6))
story.append(Paragraph("F1 Incident Risk", ParagraphStyle("t", fontName="Body-B", fontSize=36, leading=40,
                                                          textColor=colors.white)))
story.append(Paragraph("Predicting crashes before they happen from public race telemetry", ParagraphStyle(
    "st", fontName="Body", fontSize=15, leading=20, textColor=colors.HexColor("#D0D0D8"))))
story.append(Spacer(1, 6.3 * cm))
cover_rows = [["Group members", "Mohamed Beddani · Boutera Ahmed Yassine · Trari Nour El Fouad"],
              ["Module", "Machine Learning"], ["School", "ESI-SBA"],
              ["Date", "December 2026"]]
ct = Table([[Paragraph(f"<b>{a}</b>", st["body"]), Paragraph(b, st["body"])] for a, b in cover_rows],
           colWidths=[4 * cm, 12.5 * cm])
ct.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDDE2")),
                        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
story.append(ct)
story.append(Spacer(1, 1.2 * cm))
P("<b>Learning types used:</b> weakly supervised (incident labels built automatically from three noisy "
  "sources), self-supervised (a model of normal driving trained without any incident label), unsupervised "
  "(anomaly scores and association rules). <b>Deliverables:</b> Jupyter notebooks 03–11, this report, the "
  "presentation and a web application.")
story.append(NextPageTemplate("body"))

# ================================================================== ABSTRACT + TOC
story.append(PageBreak())
P("Abstract", "h3")
P("Formula 1 incidents (spins, collisions, cars stopping on track) are rare and sudden. We ask whether public "
  "telemetry can warn, for every car and every second, that an incident is likely to <i>start within the next 5 "
  "seconds</i>. We collected all races from 2018 to 2026 (154 million telemetry samples, 191 races), cleaned "
  "them in 11 steps, and built incident labels automatically from race-control messages, official results and "
  "telemetry signatures (800 incidents, weak supervision). On top of 39 telemetry and context features we "
  "trained a self-supervised model of <i>normal driving</i> (quantile regression of the speed range) and turned "
  "its output into 8 anomaly scores. Association rules (Apriori) on 200,000 laps exposed risky combinations of "
  "conditions and showed how many apparent patterns are chance. We compared logistic regression, gradient "
  "boosting and random forests, validated with a time split and a 9-fold season rotation, and tuned the best "
  "model with an 18-run grid search. The final model, a tuned hybrid random forest, reaches a ROC-AUC of "
  "<b>0.777</b> on 2025–2026, seasons never used for training or tuning, and its riskiest 1 % of seconds "
  "contain about 10 times more pre-incident seconds than chance. The model is deployed in a web application "
  "that replays races, lets users change the situation, and scores uploaded data.")
story.append(Spacer(1, 10))
P("Contents", "h3")
toc = TableOfContents()
toc.levelStyles = [st["toc1"], st["toc2"]]
story.append(toc)

# ================================================================== 1 INTRODUCTION
H1("1. Introduction")
P("1.1 Problem", "h2")
P("An F1 race produces a continuous stream of public telemetry for each of the 20 cars: speed, throttle, brake, "
  "gear, engine speed, position on track and the distance to the car ahead, together with weather, tyre and "
  "race-control information. Incidents are rare: in our data there is <b>one pre-incident second for about "
  "9,500 normal seconds</b>. The goal of this project is a model that gives, for every car and every second, a "
  "<b>risk score</b> for the event “an incident starts within the next 5 seconds” (target <font name='Mono'>y_5s</font>; "
  "a 10-second variant <font name='Mono'>y_10s</font> is also built).")
P("1.2 Why a few seconds ahead?", "h2")
P("A few seconds is too short for a driver to react to a model, but it is useful elsewhere: race control can "
  "prepare marshals and the Safety Car, broadcasters can switch camera before the incident, and teams can "
  "anticipate a Safety Car and plan a cheaper pit stop (pit loss ≈ 20.7 s under green flag, ≈ 13.4 s under "
  "Safety Car in our data). The risk curve is also an analysis tool: which situations are dangerous, and why.")
P("1.3 Requirements of the project and how we meet them", "h2")
table([["#", "Requirement", "Where in this project"],
       ["1", "Not plain supervised: unsupervised, semi-, weakly or self-supervised",
        "Weak labels (ch. 5), self-supervised normal-driving model (7.3), unsupervised anomaly scores (7.4) and "
        "association rules (6.2)"],
       ["2", "Datasets", "Jolpica-F1, OpenF1, TracingInsights telemetry archives (ch. 3)"],
       ["3", "Preprocessing", "11-step cleaning pipeline, resampling, features, leakage fix (ch. 4–5)"],
       ["4", "Several trainings varying algorithms or hyperparameters",
        "5 algorithms/baselines, hybrid vs old, 9-fold season rotation, 18-run grid search (ch. 7)"],
       ["5", "Deploy the best model in an application", "Flask web app: replay, try-it-yourself, CSV upload (ch. 9)"],
       ["6", "Report: theory, before/after preprocessing, comparison, best model", "This document"]],
      [0.8, 5.6, 10.2], "Project requirements.")

# ================================================================== 2 THEORY
H1("2. Theoretical background")
P("2.1 Learning paradigms", "h2")
P("In <b>supervised learning</b> every example comes with a reliable label given by a human. Here no such label "
  "exists: nobody annotated the exact second at which each of the 800 incidents started. We therefore combine "
  "three other paradigms:")
bullets([
    "<b>Weak supervision</b> (Zhou, 2018) learns from labels that are <i>incomplete</i> (some incidents are never "
    "reported), <i>inexact</i> (a message gives a lap, not a second) or <i>inaccurate</i> (a message can be wrong "
    "or duplicated). Labels are produced by programmatic rules over several noisy sources and carry a confidence "
    "level (Ratner et al., 2017).",
    "<b>Self-supervised learning</b> creates its own target from the data. Our normal-driving model predicts the "
    "car's own speed from the context (usual speed at this point of the lap, weather, tyres, gap ahead...), using "
    "millions of normal seconds and no incident label at all.",
    "<b>Unsupervised learning</b> finds structure without labels: anomaly scores measure how far a car is from "
    "its normal range, and association rules mine frequent combinations of conditions.",
    "<b>Semi-supervised learning</b> (a few labels + many unlabelled examples) is discussed as future work for a "
    "Safety-Car model (self-training on 1996–2017 laps without Safety-Car labels)."])
P("2.2 Association rules and Apriori", "h2")
P("A <b>transaction</b> is a set of items; here one lap of one driver, whose items are conditions known at the "
  "start of the lap (lap 1, rain, P16+, new tyres...) plus the item INCIDENT. For a rule X → Y:")
P("support(X) = P(X)&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;confidence(X → Y) = P(Y | X)&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;lift(X → Y) = P(Y | X) / P(Y)", "eq")
P("A lift of 1 means X and Y are independent; a lift of 3 means the incident rate is three times the normal "
  "rate when X holds. <b>Apriori</b> (Agrawal &amp; Srikant, 1994) uses the anti-monotone property “every subset "
  "of a frequent itemset is frequent” to prune the search level by level. Because INCIDENT is far below any "
  "useful minimum support (0.35 % of laps), we mine frequent <i>condition</i> sets first (≥ 500 laps) and then "
  "compute the rules X → INCIDENT (<b>target-constrained rules</b>, ≥ 15 incidents). Testing hundreds of rules "
  "creates a <b>multiple-testing</b> problem: some rules look strong by chance, so every rule is re-measured on "
  "seasons that were not used to mine it.")
P("2.3 Decision trees and Random Forest", "h2")
P("A decision tree splits the data with questions such as “speed &lt; 120 km/h?”, choosing at each node the split "
  "that most reduces the Gini impurity G = 1 − Σ<sub>k</sub> p<sub>k</sub><super>2</super>. A single deep tree "
  "memorises its training data. A <b>Random Forest</b> (Breiman, 2001) averages many trees, each trained on a "
  "bootstrap sample and allowed to look at only a random subset of features at each split "
  "(<font name='Mono'>max_features</font>), which decorrelates the trees and reduces variance. Its main "
  "hyperparameters are the number of trees, the maximum depth and the minimum number of samples in a leaf; "
  "<font name='Mono'>class_weight='balanced_subsample'</font> re-weights the rare class inside every bootstrap.")
P("2.4 Gradient Boosting", "h2")
P("Gradient Boosting (Friedman, 2001) builds trees one after the other; each new tree fits the gradient of the "
  "loss of the current ensemble, and its contribution is scaled by a <b>learning rate</b>:")
P("F<sub>m</sub>(x) = F<sub>m−1</sub>(x) + η · h<sub>m</sub>(x)", "eq")
P("We use scikit-learn's histogram-based implementation (<font name='Mono'>HistGradientBoosting</font>), which bins "
  "features into 255 values and handles missing values natively. It is usually stronger than a forest on "
  "tabular data, but also easier to over-fit with few positive examples.")
P("2.5 Quantile regression", "h2")
P("To learn a <i>range</i> of normal speed instead of a single value, we minimise the <b>pinball loss</b> "
  "(Koenker &amp; Bassett, 1978) for a quantile τ:")
P("L<sub>τ</sub>(y, q) = τ · (y − q) if y ≥ q,&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(1 − τ) · (q − y) otherwise", "eq")
P("Its minimiser is the τ-quantile of y given x. Three Gradient Boosting models (τ = 0.1, 0.5, 0.9) give the "
  "lower bound, the typical value and the upper bound of a car's speed in the current situation; 80 % of normal "
  "seconds should fall inside [p10, p90].")
P("2.6 Logistic regression", "h2")
P("A linear baseline: P(y = 1 | x) = σ(w·x + b) with σ(z) = 1 / (1 + e<super>−z</super>). It can only draw a "
  "linear boundary, which tells us how much the non-linear models add.")
P("2.7 Class imbalance", "h2")
P("With one positive for 9,500 negatives, a model that always answers “no incident” is 99.99 % accurate and "
  "useless. We (i) <b>undersample</b> the training set: all positive seconds and 3–5 % of the negative seconds; "
  "(ii) use <b>class weights</b>; (iii) always evaluate on the <b>full</b>, non-sampled test seasons with "
  "metrics that ignore the easy negatives.")
P("2.8 Evaluation metrics", "h2")
bullets([
    "<b>ROC-AUC</b>: probability that a random positive second is scored higher than a random negative one "
    "(0.5 = chance, 1 = perfect). Insensitive to imbalance, hence optimistic.",
    "<b>PR-AUC</b> (average precision): area under the precision–recall curve. Its chance level equals the "
    "positive rate (≈ 0.0001), so we also report <b>PR-AUC / chance</b>. It is the hardest and most relevant "
    "metric here (Saito &amp; Rehmsmeier, 2015).",
    "<b>Alarm budgets</b>: if we raise an alarm on the riskiest 0.1 %, 1 % or 5 % of car-seconds, what is the "
    "precision, the <b>lift</b> over chance, and the share of <b>incidents caught</b> (at least one alarm in the 5 "
    "seconds before the onset)? This is how the model would be used in practice."])
P("2.9 Validation, season rotation and data leakage", "h2")
P("Seconds of the same race are strongly correlated, so a random split would leak information. We split by "
  "<b>time</b>: train 2018–2023, validation 2024 (model choice), test 2025–2026 (used once). For a more stable "
  "comparison we also use <b>season rotation</b>, a grouped cross-validation where each of the 9 seasons is "
  "hidden in turn. <b>Data leakage</b> (Kaufman et al., 2012) happens when a feature contains information that "
  "would not be known at prediction time; chapter 5 describes the leak we found and fixed.")
P("2.10 Hyperparameter search", "h2")
P("<b>Grid search</b> trains every combination of a small grid; <b>random search</b> samples combinations from "
  "wide ranges and is more efficient when only a few hyperparameters matter (Bergstra &amp; Bengio, 2012). With "
  "four hyperparameters and runs of several minutes, a grid is sufficient. Choosing the best of many runs on a "
  "noisy validation metric also selects some luck (the <b>winner's curse</b>), which is why the chosen model is "
  "tested once on unseen seasons.")

# ================================================================== 3 DATA
H1("3. Data")
P("All data are public. FastF1 requires an F1 account, so we used its sources directly.")
table([["Source", "Content", "Used for"],
       ["Jolpica-F1 (Ergast successor), CSV dump + API", "1950–2026: seasons, circuits, races, results, "
        "qualifying, laps, pit stops, standings", "Official status of every car (accident, collision...), "
        "history export (Excel, 17 sheets)"],
       ["TracingInsights archives (GitHub)", "2018–2026, per driver and lap: telemetry (~4 Hz), lap times, "
        "race-control messages, weather, track status", "Telemetry, weather, tyres, race-control incident messages"],
       ["OpenF1 API", "2023+: car data, positions, race control", "Cross-checks"]],
      [4.6, 6.5, 5.5], "Data sources.")
table([["Item", "Value"],
       ["Races (2018–2026)", "191"],
       ["Raw files downloaded", "30.8 GB"],
       ["Telemetry samples before cleaning", f"{int(clean.rows_before.sum()):,}"],
       ["Telemetry samples after cleaning", f"{int(clean.rows_after.sum()):,} "
        f"({clean.rows_after.sum() / clean.rows_before.sum():.1%})"],
       ["Car-seconds with features", "17,681,563"],
       ["Incidents labelled (weak labels)", "800, of which 398 aligned to the second"],
       ["Pre-incident seconds (y_5s = 1)", "1,861 (0.0105 %)"],
       ["Laps for association rules", "≈ 200,000 green-flag laps"]],
      [8, 8.6], "Data volumes.")
P("Telemetry channels: speed (km/h), RPM, throttle (%), brake (on/off), gear, DRS, position (x, y, z), "
  "accelerations (computed by the archive), distance driven and distance to the car ahead. Context: lap number, "
  "tyre compound and age, position, weather (air and track temperature, humidity, rain, wind), track status "
  "(green, yellow, Safety Car, VSC, red flag).")

# ================================================================== 4 PREPROCESSING
H1("4. Preprocessing")
P("Raw JSON files were converted to one Parquet file per race (typed columns, nullable integers for gear and DRS), "
  "then cleaned by a single function <font name='Mono'>clean_race()</font> applied race by race. A backup of the "
  "data was taken before each stage that changes data, and the raw files are never modified. The order of the "
  "steps matters: for example, rows without a timestamp must be removed before duplicates, because "
  "<font name='Mono'>drop_duplicates</font> treats missing times as equal.")
s = clean.drop(columns=["year", "race"]).sum()
table([["Step", "Rule", "Rows affected"],
       ["1. Missing time", "Drop rows with no session time", f"{int(s.s1_missing_time_removed):,} removed"],
       ["2. Duplicates", "Keep the first sample per driver and timestamp", f"{int(s.s2_duplicates_removed):,} removed"],
       ["3. Throttle", "Clip to 0–100 % (raw values up to 104)", f"{int(s.s3_throttle_clipped):,} clipped"],
       ["4. Gear", "Mask impossible gears (up to 128), forward-fill per driver", f"{int(s.s4_gear_fixed):,} fixed"],
       ["5. Acceleration", "Clip sensor noise to ±60 m/s², keep the row",
        f"{int(s.s5_acc_x_clipped + s.s5_acc_y_clipped + s.s5_acc_z_clipped):,} clipped"],
       ["6. Gap ahead", "Distances over 10 km set to missing", f"{int(s.s6_dist_ahead_set_nan):,} set to NaN"],
       ["7. Distance", "Negative distances (grid) clipped at 0", f"{int(s.s7_distance_clipped):,} clipped"],
       ["8. Frozen sensor", "Remove constant-speed streaks over 3 s while moving", f"{int(s.s8_frozen_removed):,} removed"],
       ["9. Track status", "Remove red flag, Safety Car / VSC and parked periods",
        f"{int(s.s9_red_flag_removed + s.s9_sc_vsc_removed + s.s9_parked_removed):,} removed"],
       ["10. Pit laps", "Keep, add in-lap / out-lap flags", f"{int(s.s10_pit_lap_rows_flagged):,} flagged"],
       ["11. After the crash", "Drop data after a car has stopped (leakage)", f"{int(s.s11_after_crash_removed):,} removed"],
       ["Total", "", f"{int(s.rows_before):,} → {int(s.rows_after):,}"]],
      [3.2, 8.4, 5], "The 11 cleaning steps and their effect on all 191 races.", highlight=12)
fig("cleaning_before_after.png", 16.5, "Before / after cleaning for one driver (Verstappen, Australia 2023): the red "
    "flag (minutes 77–92, car standing still), the Safety-Car periods and the frozen samples are removed; 48,996 → "
    "35,115 samples.")
fig("cleaning_value_fixes.png", 16.5, "Before (grey) / after (red) distributions for the value-fixing steps, each on "
    "the race with the most fixes: throttle above 100 %, impossible gears up to 128, vertical acceleration beyond "
    "±60 m/s², gaps to the car ahead of up to 250 km (log scale).")
fig("cleaning_deleted_rows.png", 13.5, "Rows deleted per step. Neutralised periods (Safety Car, VSC, red flag) "
    "dominate: the cars are not racing there, so these seconds would only teach the model that slow driving is "
    "normal.")
P("4.1 Resampling and windows", "h2")
P("Telemetry arrives at irregular times (~4 Hz). Each car is resampled to a regular 0.25 s grid with "
  "sample-and-hold (a value is held for at most 0.5 s). Features are computed on a rolling <b>10-second window</b> "
  "(at least 30 of the 40 grid points must be present) and kept once per second, giving 17.7 million car-seconds. "
  "The 30 seconds after an incident onset are removed, so the model never learns from the crash itself.")

# ================================================================== 5 LABELS AND FEATURES
H1("5. Weak labels and features")
P("5.1 Building incident labels without a human", "h2")
P("Three noisy sources are combined:")
bullets([
    "<b>Race-control messages</b> (e.g. “TURN 5 INCIDENT INVOLVING CARS 10 (GAS) AND 27”): regular expressions "
    "classify them as stopped car, spin, collision, off-track or forced off; steward follow-ups and repeated "
    "messages within 3 laps are merged.",
    "<b>Official results</b>: a car classified “Accident” or “Collision” is an incident even if no message exists; "
    "“Damage” upgrades the level of a nearby event.",
    "<b>Telemetry signatures</b>: an abrupt stop, a data cut at speed (frozen speed ≥ 3 s above 100 km/h) or a "
    "gradual stop, distinguishing crashes from mechanical retirements and pit stops."])
table([["Level", "Meaning", "Examples", "Count"],
       ["3", "Car stopped / retired after an accident", "crash into the wall, collision retirement", "197"],
       ["2", "Contact or loss of control", "spin, collision", "≈ 410"],
       ["1", "Minor", "off track, forced off", "193"],
       ["Total", "", "", "800"]],
      [1.4, 5.5, 6.5, 3.2], "Incident severity levels (weak labels).")
P("Each label gets a confidence (high when two sources agree). The <b>onset second</b> is found in the telemetry: "
  "the start of the speed loss compared with the driver's usual speed at this point of the lap, stepped back to "
  "the last speed peak. This alignment succeeds for 398 incidents; the others (no telemetry around the event) are "
  "kept as context but not used as timed positives. The 264 timed incidents of 2018–2023 give 1,305 positive "
  "training seconds: this small number is the main limit of the project.")
fig("albon_timeline.png", 15, "Albon, Australia 2023: speed, usual speed and the detected onset. The five seconds "
    "before the onset are labelled y_5s = 1.")
P("5.2 Features", "h2")
table([["Group", "Features (computed over the last 10 s unless stated)"],
       ["Speed", "speed, mean, min, max, std, change over 2 s and 10 s"],
       ["Driver inputs", "throttle mean and std, brake share, throttle–brake overlap, RPM, gear, gear changes, DRS"],
       ["Car dynamics", "min/max longitudinal acceleration, max lateral acceleration, std lateral and vertical"],
       ["Traffic", "gap to the car ahead now and minimum over 10 s, position at the previous lap"],
       ["Race context", "lap, position on the lap, out-lap flag, tyre compound (5 one-hot) and age"],
       ["Weather", "air and track temperature, humidity, rainfall, wind speed"],
       ["Usual behaviour", "speed deficit vs the driver's usual speed here, max deficit over 10 s"],
       ["Anomaly (ch. 7)", "z, above, below, their 10 s maxima, mean |z|, share outside, normal-range width"]],
      [3.4, 13.2], "The 39 base features + 8 anomaly scores = 47 model inputs.")
P("5.3 A data leak we found and fixed", "h2")
P("The first model reached a suspicious ROC-AUC of 0.99, and <font name='Mono'>position</font> was by far its "
  "most important feature. The position is written at the <i>end</i> of each lap, and a car that crashes never "
  "finishes its lap: the position was empty in 74 % of the rows before level-3 incidents. The model was reading the "
  "future. We replaced it by <font name='Mono'>position_prev_lap</font>, known at that moment; the honest "
  "ROC-AUC fell to 0.74. Lesson: a near-perfect score on a hard problem must be checked feature by feature.")
fig("feature_histograms.png", 16.5, "Distributions of selected features for normal seconds and the 5 seconds "
    "before an incident.")

# ================================================================== 6 EXPLORATION
H1("6. Exploratory analysis")
P("6.1 Hypotheses", "h2")
P("Before modelling, we tested hypotheses on the lap table: the incident rate under a condition divided by the "
  "rate without it, and, to avoid confounding (good drivers start in front), the same ratio <i>within the same "
  "driver</i>.")
table([["Factor", "Risk ratio", "Verdict"],
       ["Lap 1", "6.0×", "confirmed"], ["Laps 2–5", "3.7×", "confirmed"], ["Out-lap (cold tyres)", "2.6×", "confirmed"],
       ["Rain", "1.8×", "confirmed"], ["Position 16 or lower (same driver)", "1.75×", "confirmed"],
       ["Car ahead closer than 5 m", "3.8×", "confirmed"], ["Slower than usual for 10 s", "4.2×", "confirmed"],
       ["Faster than usual", "1.2×", "not confirmed"], ["Old tyres (21+ laps)", "0.55×", "opposite"],
       ["New tyres (start excluded)", "1.5×", "confirmed"]],
      [8, 3.5, 5.1], "Hypothesis tests on 2018–2026 laps.")
fig("hypotheses_factors.png", 16.5, "Incident rate by factor.")
P("6.2 Association rules", "h2")
vc = rules.verdict.value_counts()
P(f"Apriori found 526 frequent condition sets on 2018–2023 and {len(rules)} rules X → INCIDENT with at least 15 "
  f"incidents. Checked on 2024–2026, only <b>{vc.get('holds on new seasons', 0)}</b> keep a lift ≥ 1.5, "
  f"{vc.get('weaker', 0)} are weaker, <b>{vc.get('does not hold', 0)}</b> fall below 1.1 and "
  f"{vc.get('? too few incidents in 2024-26', 0)} have too few incidents to judge. Example of luck: "
  "{lap 1 + soft tyres} had a lift of 8.6 on 2018–2023 and zero incidents on 2024–2026.")
rob = rules[(rules.verdict == "holds on new seasons") & rules.adds_over_parts].head(8)
table([["Rule (→ INCIDENT)", "Laps", "Incidents", "Lift 2018–23", "Lift 2024–26"]] +
      [[r.rule.replace("  ->  INCIDENT", ""), f"{r.laps:,}", r.incidents, f"{r.lift:.2f}", f"{r.test_lift:.2f}"]
       for r in rob.itertuples()],
      [7.6, 1.8, 2, 2.6, 2.6], "Rules that hold on new seasons and add something over their parts.")
P("The robust rules confirm the hypotheses (start of the race, rain, back of the grid) and add combinations we "
  "had not tested: <b>new tyres on a cold track</b> and <b>the back of the grid during laps 2–5</b> (lift 3.8 in both "
  "periods). The out-lap effect fell from 3.0× to 1.1×: rules drift over time.")

# ================================================================== 7 MODELS
H1("7. Models and comparative study")
P("7.1 Protocol", "h2")
P("Train on 2018–2023 (undersampled), choose on the full 2024 season, test once on the full 2025–2026 seasons. "
  "All models use the same features and the same rows.")
P("7.2 Algorithms on the base features", "h2")
names = {"random": "Random scores", "rule: slower than usual": "Rule: slower than usual",
         "logistic_regression": "Logistic regression", "gradient_boosting": "Gradient Boosting",
         "random_forest": "Random Forest"}
rows = [["Model", "ROC-AUC", "PR-AUC / chance", "Lift top 1 %", "Incidents caught top 1 %", "top 5 %"]]
for k in ["random", "rule: slower than usual", "logistic_regression", "gradient_boosting", "random_forest"]:
    r = val.loc[k]
    rows.append([names[k], f3(r["ROC-AUC"]), f"{r['PR-AUC / chance']:.1f}", f"{r['top 1.0%: lift']:.1f}",
                 f"{r['top 1.0%: incidents caught']:.0%}", f"{r['top 5.0%: incidents caught']:.0%}"])
table(rows, [4.6, 2, 2.6, 2.3, 3.2, 1.9], "Comparison on the validation season 2024 (39 incidents).", highlight=5)
P("The Random Forest wins on every metric: the trees capture interactions (low speed matters on lap 1 but not in "
  "the pit lane) that a linear model cannot, and averaging many trees is more robust than boosting with only "
  "1,305 positive seconds. On the test seasons it reached 0.740 (train 0.999): a large <b>over-fitting</b> gap, "
  "because about five consecutive seconds of each incident are near-duplicates.")
fig("pr_curves_incidents.png", 16, "Precision–recall curves and incidents caught versus alarm budget (validation 2024).")
P("7.3 Self-supervised model of normal driving", "h2")
P("18 quantile Gradient Boosting models (one per season 2018–2023 × p10/p50/p90, trained on 11.3 million normal "
  "seconds) predict the normal speed range from 18 context inputs. A race is always scored with the models of the "
  "<i>other</i> seasons. On test seasons 71.5 % of seconds fall inside the range (target 80 %) and 16.7 % above it: "
  "the 2026 cars are faster than the model learned (data drift). The model discovered alone that rain widens the "
  "normal range from 16 to 28 km/h and that following within 20 m widens it from 15 to 29 km/h.")
fig("normal_range_albon.png", 16, "Normal range predicted for Albon (Australia 2023): purple = [p10, p90], red = "
    "outside the range.")
P("7.4 Anomaly scores (unsupervised)", "h2")
P("Eight scores measure the distance to the normal range (in range widths) now and over the last 10 seconds. "
  "Alone, without a single incident label, they reach a ROC-AUC of 0.60. Our initial hypothesis that driving "
  "<i>faster</i> than normal precedes incidents was <b>not</b> confirmed (ROC-AUC 0.49); driving <i>slower</i> "
  "than normal by more than half a range multiplies the risk by 1.9.")
fig("anomaly_above_below.png", 16, "Incident rate by distance above / below the normal range.")
P("7.5 Hybrid model and season rotation", "h2")
P("The <b>hybrid</b> model adds the 8 anomaly scores to the 39 base features (stacking), and the forest learns when "
  "to trust them. Both models were compared with a 9-fold season rotation (3 % of the negatives in training, the "
  "full hidden season in testing).")
a, cc = rot[rot.model == "A old"].set_index("held_out"), rot[rot.model == "C hybrid"].set_index("held_out")
rows = [["Hidden season", "Incidents", "ROC old", "ROC hybrid", "Caught top 1 % old", "hybrid"]]
for y in a.index:
    rows.append([y, a.loc[y, "incidents"], f3(a.loc[y, "ROC-AUC"]), f3(cc.loc[y, "ROC-AUC"]),
                 f"{a.loc[y, 'top 1.0%: incidents caught']:.0%}", f"{cc.loc[y, 'top 1.0%: incidents caught']:.0%}"])
rows.append(["Mean", int(a.incidents.sum()), f3(a["ROC-AUC"].mean()), f3(cc["ROC-AUC"].mean()),
             f"{a['top 1.0%: incidents caught'].mean():.1%}", f"{cc['top 1.0%: incidents caught'].mean():.1%}"])
table(rows, [3, 2.2, 2.4, 2.6, 3.4, 3], "Season rotation: the hybrid wins 7 of 9 hidden seasons.", highlight=10)
fig("rotation_results.png", 16, "ROC-AUC per hidden season, old model versus hybrid.")
P("7.6 Hyperparameter search", "h2")
P("We varied the hybrid forest's depth (8, 12, 16), minimum leaf size (50, 200) and features per split (√47 ≈ 7 "
  "or 30 %), then the number of trees (50, 150, 300) for the best setting, and four Gradient Boosting settings "
  "(learning rate 0.03 / 0.1 × 15 / 63 leaves): 18 runs, trained on 2018–2023 and compared on 2024.")
top = hp.sort_values("PR-AUC", ascending=False)
rows = [["Setting", "PR-AUC (×10<super>−4</super>)", "ROC-AUC", "Train ROC", "Gap", "Minutes"]]
for _, r in top.iterrows():
    rows.append([r["run"], f"{r['PR-AUC'] * 1e4:.1f}", f3(r["ROC-AUC"]), f3(r["train ROC-AUC"]),
                 f3(r["gap (train - val ROC)"]), f"{r['fit minutes']:.1f}"])
cur = [i for i, r in enumerate(rows) if r[0] == "RF depth=12 leaf=50 feat=sqrt trees=150"][0]
table(rows, [6.6, 2.5, 1.8, 1.9, 1.5, 1.7], "All 18 runs, sorted by PR-AUC on 2024. Highlighted: the previous "
      "setting.", highlight=cur)
fig("hparam_search.png", 16.5, "Left and centre: PR-AUC on 2024 by depth and leaf size. Right: training versus "
    "validation ROC-AUC by depth.")
P("Large leaves (200) win at every depth; √p features beat 30 % in 5 of 6 cases and are twice as fast; Gradient "
  "Boosting with a high learning rate over-fits strongly (gap 0.27); 300 trees ≈ 150 trees, 50 is too few. The "
  "best setting is the <b>simplest</b> forest: depth 8, leaf 200, 300 trees.")

# ================================================================== 8 BEST MODEL
H1("8. Best model and selection criteria")
o, t = final["old settings"], final["tuned (best on 2024)"]
fl = lambda v: float(v)
table([["Test 2025–2026 (74 incidents, never seen)", "RF base", "Hybrid RF", "Hybrid RF, old settings",
        "Hybrid RF, tuned"],
       ["ROC-AUC", "0.740", f3(p2f.loc["ROC-AUC", "C hybrid"]), f3(fl(o["ROC-AUC"])), f3(fl(t["ROC-AUC"]))],
       ["PR-AUC / chance", "4.0", f"{p2f.loc['PR-AUC / chance', 'C hybrid']:.1f}", f"{fl(o['PR-AUC / chance']):.1f}",
        f"{fl(t['PR-AUC / chance']):.1f}"],
       ["Lift, riskiest 0.1 %", "21.9", f"{p2f.loc['top 0.1%: lift', 'C hybrid']:.1f}", f"{fl(o['top 0.1%: lift']):.1f}",
        f"{fl(t['top 0.1%: lift']):.1f}"],
       ["Lift, riskiest 1 %", "8.5", f"{p2f.loc['top 1.0%: lift', 'C hybrid']:.1f}", f"{fl(o['top 1.0%: lift']):.1f}",
        f"{fl(t['top 1.0%: lift']):.1f}"],
       ["Incidents caught, top 1 %", "12 %", f"{p2f.loc['top 1.0%: incidents caught', 'C hybrid']:.0%}",
        f"{fl(o['top 1.0%: incidents caught']):.0%}", f"{fl(t['top 1.0%: incidents caught']):.0%}"],
       ["Incidents caught, top 5 %", "36 %", f"{p2f.loc['top 5.0%: incidents caught', 'C hybrid']:.0%}",
        f"{fl(o['top 5.0%: incidents caught']):.0%}", f"{fl(t['top 5.0%: incidents caught']):.0%}"],
       ["Train ROC-AUC (over-fitting)", "0.999", f3(p2f.loc["train ROC-AUC", "C hybrid"]), f3(fl(o["train ROC-AUC"])),
        f3(fl(t["train ROC-AUC"]))]],
      [5.4, 2.4, 2.4, 3.2, 3.2], "Final test on 2025–2026. RF base = 39 features; hybrid = 47 features "
      "(200 trees in chapter 7.5, 150 with the old settings, 300 tuned).")
P("Selected model: <b>tuned hybrid Random Forest</b> (47 features, 300 trees, max depth 8, min leaf 200, √p "
  "features per split, balanced class weights). Selection criteria:")
bullets([
    "<b>Best ROC-AUC on unseen seasons</b>: 0.777 versus 0.744 with the old settings and 0.740 for the base forest.",
    "<b>Less over-fitting</b>: train–test gap 0.19 instead of 0.26; a simpler model generalises better.",
    "<b>No loss on alarms</b>: same share of incidents caught in the riskiest 1 % (15 %), lift ≈ 10.",
    "<b>Validated on many seasons</b>: the hybrid design beats the base model on 7 of 9 hidden seasons.",
    "<b>Uses the self-supervised signal</b>: the normal-range width is the #2 feature of 47."])
P("<b>Honest caveat (winner's curse).</b> On 2024 the tuned forest's PR-AUC was 5 times the old one, but on "
  "2025–2026 the PR-AUC is unchanged and the lift in the riskiest 0.1 % is lower (16 vs 22). With only 39 "
  "validation incidents, PR-AUC is driven by a handful of seconds; picking the best of 18 runs on it also picked "
  "some luck. The gains that held — ROC-AUC and the smaller gap — are the reason for the choice.")
fig("importance_hybrid.png", 11, "Most important features of the hybrid forest.")

# ================================================================== 9 APPLICATION
H1("9. Application")
P("The selected model is deployed in a web application (Flask server + one HTML page in the project's own design "
  "with a 3D car). It runs locally with <font name='Mono'>python app/server.py</font> and opens at "
  "<font name='Mono'>http://localhost:8000</font>. A precomputation step scores every 2025–2026 race and derives "
  "the alarm levels from the 2024 season: yellow = riskiest 5 % of car-seconds, orange = 1 %, red = 0.1 %.")
table([["Page", "What the user does", "What the model returns"],
       ["Replay", "Chooses a 2025–2026 race (never used for training) and a driver",
        "Risk per second with the alarm levels, speed, and the real incidents with the race-control message"],
       ["Try it yourself", "Starts from a typical second or a real second before an incident, moves 10 sliders "
        "(gap, speed, rain, tyres...)", "Risk as a multiple of a typical second and its alarm level, live"],
       ["Upload", "Uploads a CSV of car-seconds with any of the 47 columns",
        "Risk and level for every row, summary, riskiest rows; missing columns filled and listed"]],
      [2.8, 6.8, 7], "Application pages (new samples are introduced by the user in the last two).")
fig("app_replay.jpg", 15, "Replay page: Alonso, Australia 2025 (red line = model risk, grey = speed, dashed = alarm "
    "levels, vertical line = real incident).")
fig("app_try.jpg", 15, "Try-it-yourself page, starting from the real second before a lap-1 collision (Singapore "
    "2025): 3.2 times a typical second, orange alarm.")
P("The score ranks seconds by risk; it is not a calibrated probability (the training set was undersampled and "
  "re-weighted), and the page states it.")

# ================================================================== 10 LIMITS
H1("10. Limitations and future work")
bullets([
    "<b>Few positives.</b> 264 timed training incidents; over-fitting remains visible (train 0.96 vs test 0.78).",
    "<b>Sudden events.</b> Many incidents give no warning in speed or throttle before they happen; the anomaly "
    "scores show that ‘faster than normal’ does not precede them.",
    "<b>Public sensors only.</b> About 4 Hz and 8 channels; teams record hundreds of channels at 1 kHz (steering, "
    "tyre temperatures, suspension) that would sharpen the warning.",
    "<b>Data drift.</b> 2026 regulations make cars faster than the normal-driving model learned; rules also change "
    "(out-lap risk 3.0× → 1.1×). Models and rules must be re-trained each season.",
    "<b>Label noise.</b> Weak labels miss unreported incidents and are only timed for 398 of 800.",
    "<b>Validation noise.</b> 39 incidents in 2024 are too few for reliable model selection; tuning with season "
    "rotation would reduce the winner's curse."])
P("Future work: a <b>semi-supervised Safety-Car model</b> (self-training on 1996–2017 laps without Safety-Car "
  "labels, using our labelled 2018–2026 deployments), probability calibration (isotonic regression on a held-out "
  "season), and per-incident evaluation with event-level metrics.")

# ================================================================== 11 CONCLUSION
H1("11. Conclusion")
P("Without a single hand-made label, we built a pipeline that turns 154 million noisy telemetry samples into a "
  "second-by-second incident risk. Weak supervision produced 800 incident labels; a self-supervised model learned "
  "what normal driving looks like under each condition; unsupervised anomaly scores and association rules turned "
  "that knowledge into signals and readable patterns. A careful evaluation — time split, season rotation, a leak "
  "found and fixed, rules re-checked on new seasons, the winner's curse made visible — gives numbers we can "
  "trust: the tuned hybrid forest reaches a ROC-AUC of 0.777 on seasons it never saw and concentrates "
  "pre-incident seconds about ten times above chance in its riskiest 1 %. Incidents remain hard to foresee "
  "from public data, but the model clearly identifies the dangerous situations: the start of the race, the back "
  "of the grid, cold new tyres, rain, and cars driving slower than they normally would.")

OUT.parent.mkdir(exist_ok=True)
Doc(OUT).multiBuild(story)
print("written", OUT)
