// Builds ACLED_slides.pptx. All scores are average precision (AP), not Spark's areaUnderPR.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");
const REPO = process.env.REPO || "/home/claude/repo";
const csv = (p) => { const [h, ...r] = fs.readFileSync(`${REPO}/${p}`, "utf8").trim().split(/\r?\n/); const k = h.split(",");
  return r.map((l) => Object.fromEntries(l.split(",").map((v, i) => [k[i], v]))); };
const THEME = { name: "ACLED", headFontFace: "Cambria", bodyFontFace: "Calibri", colors: {
  dk1: "16212F", lt1: "FFFFFF", dk2: "0F2742", lt2: "F1F4F7", accent1: "1F7A8C", accent2: "D1495B", accent3: "9AA5B1",
  accent4: "EDAE49", accent5: "30638E", accent6: "6B7A8F", hlink: "1F7A8C", folHlink: "6B7A8F" } };
const H = (k) => THEME.colors[k];
const pres = new pptxgen(); pres.layout = "LAYOUT_WIDE"; pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "Forecasting Conflict Escalation with ACLED"; pres.author = "Mohammad Yassin and Sazan Khalid";
const C = pres.SchemeColor, W = 13.33;
const ph = (color) => ({ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.95, fontFace: "Cambria", fontSize: 30, bold: true, color, valign: "middle", align: "left", margin: 0 }, text: "" } });
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" }, margin: [0.5, 0.6, 0.6, 0.6],
  objects: [ph(H("dk1")), { text: { text: "DSAN 6000  |  Forecasting conflict escalation with ACLED", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: H("accent6"), margin: 0, fontFace: "Calibri" } } }],
  slideNumber: { x: 12.1, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: H("accent6"), fontFace: "Calibri", align: "right" } });
pres.defineSlideMaster({ title: "DARK", background: { color: H("dk2") }, objects: [ph("FFFFFF")] });
pres.defineSlideMaster({ title: "OPENER", background: { color: H("dk2") }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.3, w: 11.5, h: 1.7, fontFace: "Cambria", fontSize: 46, bold: true, color: "FFFFFF", valign: "bottom", margin: 0 }, text: "" } }] });

const txt = (s, t, o) => s.addText(t, { isTextBox: true, fontFace: "Calibri", margin: 0, color: C.text1, ...o });
const card = (s, x, y, w, h, big, label, col = C.accent1, name = "stat") => {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" }, objectName: name + " card" });
  txt(s, big, { x: x + 0.3, y: y + 0.2, w: w - 0.6, h: h * 0.5, fontSize: 40, bold: true, fontFace: "Cambria", color: col, valign: "middle", objectName: name + " value" });
  txt(s, label, { x: x + 0.3, y: y + h * 0.58, w: w - 0.6, h: h * 0.36, fontSize: 15, color: C.text2, valign: "top", objectName: name + " label" });
};
const note = (s, t, y = 6.35) => txt(s, t, { x: 0.6, y, w: 12.1, h: 0.5, fontSize: 14, color: C.text2, objectName: "caption" });
const AX = { catAxisLabelColor: H("accent6"), valAxisLabelColor: H("accent6"), catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", valGridLine: { color: "E3E8ED", size: 0.75 }, catGridLine: { style: "none" },
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 12, dataLabelColor: H("dk1"), legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: H("dk1"),
  titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: H("dk1"), showTitle: true };
const GBT = H("accent1"), RULE = H("accent3"), EMB = H("accent2");
const slide = (sec, title, notes, master = "CONTENT") => { const s = pres.addSlide({ masterName: master, sectionTitle: sec }); s.addText(title, { placeholder: "title" }); s.addNotes(notes); return s; };

pres.addSection({ title: "Setup" });
let s = pres.addSlide({ masterName: "OPENER", sectionTitle: "Setup" });
s.addText("Forecasting Conflict Escalation with ACLED", { placeholder: "title" });
txt(s, "DSAN 6000 Final Project", { x: 0.9, y: 4.3, w: 11, h: 0.5, fontSize: 22, color: "FFFFFF", objectName: "course" });
txt(s, "Mohammad Yassin and Sazan Khalid", { x: 0.9, y: 4.85, w: 11, h: 0.5, fontSize: 20, color: H("accent3"), objectName: "authors" });
s.addNotes("Introduce the question: can recent event history predict a violence spike one month ahead?");

s = slide("Setup", "Can we see a spike in violence one month ahead?", "State the question and define a spike before showing any result.");
[["Unit", "One admin1 region in one calendar month"], ["Spike", "Next month's violent events exceed the past 12 months' mean + 1 SD, and are at least 5"],
 ["Violent", "Battles, explosions/remote violence, violence against civilians"], ["Question", "Does the text of event notes help, especially in calm regions?"]].forEach(([k, v], i) => {
  const y = 1.7 + i * 1.2;
  txt(s, k, { x: 0.6, y, w: 1.6, h: 1.0, fontSize: 18, bold: true, color: C.accent1, valign: "top", objectName: "term " + k });
  txt(s, v, { x: 2.3, y, w: 5.4, h: 1.0, fontSize: 18, valign: "top", objectName: "definition " + k }); });
card(s, 8.4, 1.7, 4.3, 1.45, "6%", "of test region-months are spikes", C.accent2, "rate");
card(s, 8.4, 3.35, 4.3, 1.45, "218,478", "region-months in the modelling table", C.accent1, "panel");
card(s, 8.4, 5.0, 4.3, 1.45, "1 month", "forecast horizon (3 and 6 also tested)", C.accent5, "horizon");

const by = csv("results/by_year.csv"), yrs = by.map((r) => r.year);
s = slide("Setup", "2.78 million events, with coverage that grows over time", "Coverage jumps mean we compare each region with its own history.");
s.addImage({ path: "c1.png", x: 0.6, y: 1.55, w: 6.6, h: 4.6, altText: "Chart 1" });
s.addImage({ path: "c2.png", x: 7.4, y: 1.55, w: 5.3, h: 4.6, altText: "Chart 2" });
note(s, "1997 to September 2025, 244 countries and territories", 6.3);

s = slide("Setup", "The pipeline runs in Spark on EC2", "Walk left to right. Everything up to scoring is Spark.");
[["Read", "Parquet on S3 through s3a with the instance role"], ["Aggregate", "Monthly counts per region; zero-fill missing months"], ["Window features", "Lags, 3- and 12-month statistics, rest-of-country violence"],
 ["Text", "Tokenize, count words, 20-topic LDA fitted on training-period notes only"], ["Neighbours", "Violence in the 5 nearest regions"], ["Models", "MLlib logistic regression, random forest, boosted trees"],
 ["Split by time", "Train to 2021, validate 2022, test Jan 2023 to Aug 2025"]].forEach(([k, v], i) => {
  const x = 0.6 + (i % 4) * 3.07, y = 1.6 + Math.floor(i / 4) * 2.3;
  s.addShape(pres.ShapeType.roundRect, { x, y, w: 2.87, h: 2.05, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" }, objectName: "step card " + (i + 1) });
  s.addShape(pres.ShapeType.ellipse, { x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "step badge " + (i + 1) });
  txt(s, String(i + 1), { x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", objectName: "step number " + (i + 1) });
  txt(s, k, { x: x + 0.9, y: y + 0.25, w: 1.8, h: 0.5, fontSize: 18, bold: true, valign: "middle", objectName: "step title " + (i + 1) });
  txt(s, v, { x: x + 0.25, y: y + 0.9, w: 2.4, h: 1.0, fontSize: 14, color: C.text2, valign: "top", objectName: "step text " + (i + 1) }); });
txt(s, "Modelling table: 218,478 region-months", { x: 9.8, y: 4.35, w: 2.9, h: 1.0, fontSize: 18, bold: true, color: C.accent1, valign: "middle", objectName: "panel size" });

pres.addSection({ title: "Results" });
s = slide("Results", "Learned models beat both rules and score close together", "Average precision (AP). Random ranking would score about 0.06. Spark's PR-curve interpolation overstates a yes/no baseline (0.270 instead of 0.172), so every score here is average precision.");
const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: H("dk2") }, fontSize: 14, align: t.startsWith("Model") ? "left" : "center" } });
const rows = [["Spike persists", ".172", ".663", ".37", ".37", ".37"], ["Recent/threshold ratio", ".247", ".840", ".26", ".51", ".34"], ["Logistic regression", ".335", ".887", ".28", ".53", ".37"],
  ["Random forest", ".354", ".901", ".31", ".57", ".40"], ["Gradient-boosted trees", ".352", ".902", ".30", ".57", ".39"], ["Logistic regression (tuned)", ".335", ".887", ".28", ".53", ".37"],
  ["Random forest (tuned)", ".353", ".901", ".33", ".51", ".40"], ["Gradient-boosted trees (tuned)", ".356", ".903", ".29", ".66", ".40"]];
s.addTable([["Model (test 2023 to Aug 2025)", "Avg precision", "ROC-AUC", "Precision", "Recall", "F1"].map(hdr),
  ...rows.map((r, i) => r.map((c, j) => ({ text: c, options: { fontSize: 14, align: j ? "center" : "left", bold: i === 7 || (j === 1 && i > 1), fill: { color: i % 2 ? "FFFFFF" : H("lt2") }, color: H("dk1") } })))],
  { x: 0.6, y: 1.6, w: 8.4, colW: [3.4, 1.3, 1.0, 1.0, 0.85, 0.85], rowH: 0.46, border: { type: "none" }, valign: "middle", objectName: "model table" });
card(s, 9.4, 1.6, 3.3, 1.9, "2x", "tuned boosted trees (0.356) vs persistence (0.172)", C.accent1, "gain");
card(s, 9.4, 3.7, 3.3, 1.9, "6x", "better than a random ranking (about 0.06)", C.accent5, "random");
note(s, "Average precision (AP). Tuning: 72 candidates chosen on 2022; test AP moved by less than 0.005, and class weights did not help on validation.", 6.0);

s = slide("Results", "Calm regions are hardest; skill fades with lead time", "Calm means no spike in the past 12 months. The rule cannot raise an alert there. All bars are average precision from results/cluster_run. Each script refits its models, so calm boosted trees read 0.155 here and 0.149 in an earlier fit.");
s.addImage({ path: "c3.png", x: 0.6, y: 1.5, w: 6.1, h: 4.4, altText: "Chart 3" });
s.addImage({ path: "c4.png", x: 6.9, y: 1.5, w: 5.8, h: 4.4, altText: "Chart 4" });
note(s, "Spike rate: 1.4% in calm region-months, 17.7% after a recent spike. Refits differ slightly: calm boosted trees score 0.155 here and 0.149 in an earlier fit.", 6.1);

s = slide("Results", "Violence history carries most of the signal", "The wider process set includes total activity and actor counts, which move with violence. Boosted trees, test average precision.");
s.addImage({ path: "c5.png", x: 0.6, y: 1.5, w: 12.1, h: 4.7, altText: "Chart 5" });

s = slide("Results", "Text did not help, and neighbouring regions made no difference", "Main negative result. Adding text lowers AP overall by about 0.009 (interval -0.015 to -0.002) and by 0.011 after a recent spike. In calm regions the interval includes zero (+0.006, -0.006 to +0.024). Neighbours: all intervals include zero. Text only, with no counts: AP 0.212 against 0.353 for the base model (results/v2/feature_sets.csv).");
const bt = csv("research_v2/results/v2/bootstrap.csv"), X0 = 3.6, X1 = 12.4, D0 = -0.02, D1 = 0.026, px = (v) => X0 + ((v - D0) / (D1 - D0)) * (X1 - X0);
const cmp = [["base+text minus base", "Text"], ["base+neighbours minus base", "Neighbours"], ["base+text+neighbours minus base", "Text + neighbours"]];
const grp = [["all", C.accent5, "All"], ["calm", C.accent2, "Calm"], ["recent spike", C.accent3, "Recent spike"]];
[-0.02, -0.01, 0, 0.01, 0.02].forEach((v) => { s.addShape(pres.ShapeType.line, { x: px(v), y: 1.6, w: 0, h: 3.9, line: { color: v === 0 ? H("dk1") : "E3E8ED", width: v === 0 ? 1.5 : 0.75 }, objectName: "grid " + v });
  txt(s, v.toFixed(2), { x: px(v) - 0.4, y: 5.55, w: 0.8, h: 0.3, fontSize: 12, color: C.accent6, align: "center", objectName: "tick " + v }); });
cmp.forEach(([k, label], i) => { txt(s, label, { x: 0.6, y: 1.6 + i * 1.3, w: 2.8, h: 1.1, fontSize: 16, bold: true, valign: "middle", objectName: "row " + label });
  grp.forEach(([g, col], j) => { const r = bt.find((b) => b.compare === k && b.group === g), y = 1.78 + i * 1.3 + j * 0.34;
    s.addShape(pres.ShapeType.line, { x: px(+r.ci_low), y, w: px(+r.ci_high) - px(+r.ci_low), h: 0, line: { color: col, width: 2.5 }, objectName: `ci ${label} ${g}` });
    s.addShape(pres.ShapeType.ellipse, { x: px(+r.diff) - 0.08, y: y - 0.08, w: 0.16, h: 0.16, fill: { color: col }, line: { type: "none" }, objectName: `point ${label} ${g}` }); }); });
grp.forEach(([g, col, label], j) => { s.addShape(pres.ShapeType.ellipse, { x: 3.6 + j * 2.0, y: 6.05, w: 0.16, h: 0.16, fill: { color: col }, line: { type: "none" }, objectName: "legend dot " + g });
  txt(s, label, { x: 3.85 + j * 2.0, y: 5.98, w: 1.6, h: 0.3, fontSize: 12, color: C.text1, valign: "middle", objectName: "legend " + g }); });
txt(s, "Change in average precision against the base model (95% bootstrap interval over regions)", { x: 3.6, y: 6.4, w: 8.8, h: 0.3, fontSize: 12, color: C.accent6, align: "center", objectName: "axis title" });
txt(s, "Text only, no counts: 0.212 vs 0.353 base", { x: 0.6, y: 5.0, w: 2.8, h: 0.9, fontSize: 14, bold: true, color: C.accent2, valign: "top", objectName: "text only callout" });

s = slide("Results", "The model beat persistence in every year, 2015 to 2025", "Each year is trained through the year two years earlier, with the alert threshold set on the year before the test year. 2025 covers January to August. Average precision.");
const bk = csv("research_v2/results/v2/backtests.csv"), by2 = bk.map((r) => r.test_year);
s.addImage({ path: "c6.png", x: 0.6, y: 1.5, w: 12.1, h: 4.7, altText: "Chart 6" });
note(s, "Each test year is trained on data through two years earlier; 2025 covers January to August.", 6.3);

s = slide("Results", "Three workers ran the pipeline 2.4 times faster than one", "Nov 30 runs on m5.large workers with 2 cores each, one run per cluster size, so treat timings as indicative. Text stage is 78% of the one-worker time. TrainValidationSplit only splits at random, so tuning uses our own time-based loop.");
const sc = [[1, 508, 38, 106, 653], [2, 298, 28, 78, 404], [3, 189, 22, 61, 272]], sp = (r) => 653 / r[4];
s.addTable([["Workers", "Text (s)", "Panel (s)", "Model fit (s)", "Total (s)", "Speed-up", "Efficiency"].map(hdr),
  ...sc.map((r, i) => [...r, sp(r).toFixed(2) + "x", Math.round((sp(r) / r[0]) * 100) + "%"].map((c, j) => ({ text: String(c), options: { fontSize: 16, align: "center", bold: i === 2, fill: { color: i % 2 ? "FFFFFF" : H("lt2") }, color: H("dk1") } })))],
  { x: 0.6, y: 1.6, w: 12.1, colW: [1.5, 1.7, 1.7, 2.0, 1.7, 1.7, 1.8], rowH: 0.55, border: { type: "none" }, valign: "middle", objectName: "scaling table" });
card(s, 0.6, 4.1, 3.9, 1.8, "78%", "of one-worker time is applying the text model to every note", C.accent2, "text share");
card(s, 4.7, 4.1, 3.9, 1.8, "2.40x", "speed-up with 3 workers (80% efficiency)", C.accent1, "speedup");
card(s, 8.8, 4.1, 3.9, 1.8, "1 run", "per cluster size, 2 cores per worker", C.accent5, "runs");
note(s, "Nov 30 runs on m5.large workers. TrainValidationSplit only splits at random, so tuning uses our own time-based loop.", 6.2);

pres.addSection({ title: "Wrap-up" });
s = slide("Wrap-up", "What the model cannot do yet", "Be direct about false alarms. The calm-region figure is recall at the model's overall alert threshold; a threshold chosen for calm regions alone finds more spikes but raises more false alarms.");
card(s, 0.6, 1.6, 3.9, 1.9, "70%", "of alerts are false alarms", C.accent2, "false alarms");
card(s, 4.7, 1.6, 3.9, 1.9, "43%", "of spikes are missed", C.accent2, "missed");
card(s, 8.8, 1.6, 3.9, 1.9, "<1 in 5", "calm-region spikes found, at the overall alert threshold", C.accent2, "calm recall");
s.addText([["Reporting coverage changes over time and differs by country", "The spike definition (1 SD, at least 5 events) is one choice among many", "Topics may partly encode place names; notes are written after the events"].map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1, paraSpaceAfter: 10 } }))][0],
  { x: 0.6, y: 3.95, w: 12.1, h: 2.4, isTextBox: true, fontSize: 18, fontFace: "Calibri", color: C.text1, margin: 0, valign: "top", objectName: "caveats" });

s = slide("Wrap-up", "Future work", "Close on what would change the answer.", "DARK");
["Predict a risk range (more than 5, 20 or 100 events) instead of yes or no", "Compare against regions with similar histories", "Move to district by week for earlier warnings", "Try richer text representations than 20 topics", "Benchmark a language model on the same region-month summaries"].forEach((t, i) => {
  const y = 1.7 + i * 1.0;
  s.addShape(pres.ShapeType.ellipse, { x: 0.6, y, w: 0.6, h: 0.6, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "number badge " + (i + 1) });
  txt(s, String(i + 1), { x: 0.6, y, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle", objectName: "number " + (i + 1) });
  txt(s, t, { x: 1.5, y, w: 11, h: 0.6, fontSize: 20, color: C.background1, valign: "middle", objectName: "future item " + (i + 1) }); });

pres.writeFile({ fileName: "ACLED_slides.pptx" }).then(() => applyTheme("ACLED_slides.pptx", THEME)).then(() => console.log("ok"));
