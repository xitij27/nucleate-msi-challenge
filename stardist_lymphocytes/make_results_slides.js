const pptxgen = require("pptxgenjs");
const path = require("path");
// optional: writes THEME colours into the .pptx theme part (pptx skill helper); without it Office stock theme colours are used
const applyTheme = process.env.SKILL_DIR ? require(path.join(process.env.SKILL_DIR, "scripts/apply_theme.js")).applyTheme : async () => {};

const P = path.resolve(process.env.FEATURES_OUT || "features_out");  // run from participant_starter_kit/
const OUT = process.env.OUT_FILE || `${P}/MSI_interpretable_features.pptx`;

const THEME = {
  name: "HE Stain",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "222222", lt1: "FFFFFF", dk2: "2E1A47", lt2: "F1ECF7",
    accent1: "6A3D9A", accent2: "D9577E", accent3: "0F8B8D", accent4: "C98A00",
    accent5: "8A8A8A", accent6: "3A7D44", hlink: "6A3D9A", folHlink: "8C5BB5",
  },
};
const H = THEME.colors; // hex, for hex-only chart options

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "MSI from routine H&E: interpretable features";
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.7, h: 1.7, fontSize: 40, bold: true,
        color: C.background1, fontFace: THEME.headFontFace, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.15, w: 11.7, h: 1.4, fontSize: 18,
        color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 30, bold: true,
        color: C.text2, fontFace: THEME.headFontFace, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "MSI from routine H&E · patient AUROC with whole hospitals held out", options: {
        x: 0.6, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.25, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});

function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function bullets(s, items, opt) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { isTextBox: true, fontSize: 15, color: C.text1, valign: "top", paraSpaceAfter: 10, margin: 0, ...opt });
}
function image(s, file, x, y, w, h, alt) {
  // LIGHT=1: use JPEG copies (made beforehand in $LIGHT_DIR) so the deck is small enough to upload
  const f = process.env.LIGHT ? path.join(process.env.LIGHT_DIR, path.basename(file).replace(/\.png$/, ".jpg")) : file;
  s.addImage({ path: f, x, y, w, h, altText: alt });
}
const axis = (o) => ({
  catAxisLabelColor: "555555", valAxisLabelColor: "555555", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 12,
  valGridLine: { color: "E6E6E6", size: 0.75 }, catGridLine: { style: "none" }, dataLabelColor: "222222",
  titleFontFace: "+mn-lt", titleColor: "222222", titleFontSize: 13, ...o,
});

// ------------------------------------------------------------------ 1 title
pres.addSection({ title: "Result" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Result" });
s.addText("Lymphocytes reveal MSI on routine H&E slides", { placeholder: "title" });
s.addText("An interpretable, CPU-only pipeline reaches a patient AUROC of 0.74 on hospitals the model never saw (GPU CNN benchmark: 0.69)",
  { placeholder: "body" });
s.addNotes("Main message: counting lymphocytes and measuring tissue on the routine H&E slide predicts MSI better than the GPU deep-learning benchmark, runs on a laptop CPU, and every feature has a pathology meaning.");

// ------------------------------------------------------------------ 2 headline result
s = content("Interpretable features beat the GPU benchmark", "Result");
s.addChart(pres.charts.BAR, [{
  name: "patient AUROC",
  labels: ["ImageNet ResNet-50 embedding", "13 literature-picked features", "All 116 interpretable features", "Lymphocyte features only (31)"],
  values: [0.575, 0.680, 0.738, 0.738],
}], axis({
  x: 0.6, y: 1.45, w: 7.6, h: 5.2, barDir: "bar", chartColors: [H.accent1], barGapWidthPct: 60,
  valAxisMinVal: 0.4, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: false,
  showTitle: true, title: "Patient AUROC, leave-hospital-out CV (5 folds × 10 seeds)",
}));
s.addText("GPU CNN benchmark from the challenge: 0.69 · chance: 0.50", { isTextBox: true, x: 0.6, y: 6.6, w: 7.6, h: 0.3,
  fontSize: 11, italic: true, color: C.accent5, margin: 0 });
const stats = [
  ["0.74", "patient AUROC on held-out hospitals (95% CI 0.66–0.83)"],
  ["6 / 6", "large hospitals where it still works on its own (AUROC 0.75–0.87)"],
  ["21 min", "to detect 2.4 M nuclei on a laptop CPU, no GPU needed"],
];
stats.forEach(([big, small], i) => {
  const y = 1.5 + i * 1.75;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.7, y, w: 4.0, h: 1.5, fill: { color: C.background2 }, line: { type: "none" },
    rectRadius: 0.12, objectName: `stat-card-${i + 1}` });
  s.addText(big, { isTextBox: true, x: 8.95, y: y + 0.12, w: 3.5, h: 0.75, fontSize: 40, bold: true, color: C.accent1,
    fontFace: THEME.headFontFace, margin: 0, objectName: `stat-value-${i + 1}` });
  s.addText(small, { isTextBox: true, x: 8.95, y: y + 0.85, w: 3.55, h: 0.55, fontSize: 13, color: C.text1, margin: 0,
    valign: "top", objectName: `stat-label-${i + 1}` });
});
s.addNotes("Same validation for every bar: hospitals are held out as a whole, 5 folds, 10 repeats. The lymphocyte family alone is as good as all 116 features. Generic ImageNet features barely beat chance under this validation. The 0.69 benchmark comes from the challenge readme, not from our CV.");

// ------------------------------------------------------------------ 3 pipeline
pres.addSection({ title: "Method" });
s = content("From 50 tiles to one patient report card", "Method");
const steps = [
  ["Tissue gate", "drop tiles with < 60 % tissue: 15,318 tiles kept"],
  ["Stain normalisation", "Macenko per patient, reference = median of train patients"],
  ["Find nuclei", "StarDist H&E model, tiles enlarged 3×: 2.36 M nuclei"],
  ["Label & measure", "lymphocyte rule, tumour / stroma / mucin areas, spatial stats"],
  ["Patient report card", "pooled ratios, p75 / p90, shares of tiles, heterogeneity"],
  ["Simple model", "regularised logistic regression on 265 patients"],
];
const bw = 1.85, gap = 0.2;
steps.forEach(([t, d], i) => {
  const x = 0.6 + i * (bw + gap);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: bw, h: 3.4, fill: { color: C.background2 }, line: { type: "none" },
    rectRadius: 0.12, objectName: `step-card-${i + 1}` });
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.8, w: 0.6, h: 0.6, fill: { color: C.accent1 }, line: { type: "none" },
    objectName: `step-badge-${i + 1}` });
  s.addText(String(i + 1), { isTextBox: true, x: x + 0.2, y: 1.8, w: 0.6, h: 0.6, fontSize: 18, bold: true,
    color: C.background1, align: "center", valign: "middle", margin: 0, objectName: `step-num-${i + 1}` });
  s.addText(t, { isTextBox: true, x: x + 0.2, y: 2.6, w: bw - 0.4, h: 0.75, fontSize: 16, bold: true, color: C.text2,
    valign: "top", margin: 0, objectName: `step-title-${i + 1}` });
  s.addText(d, { isTextBox: true, x: x + 0.2, y: 3.4, w: bw - 0.4, h: 1.5, fontSize: 13, color: C.text1, valign: "top",
    margin: 0, objectName: `step-text-${i + 1}` });
});
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.4, w: 12.1, h: 1.2, fill: { color: C.background1 },
  line: { color: C.accent1, width: 1.25 }, rectRadius: 0.12, objectName: "validation-box" });
s.addText([
  { text: "Leakage-free validation: ", options: { bold: true, color: C.accent1 } },
  { text: "StratifiedGroupKFold grouped by hospital site, 5 folds × 10 seeds. Every fitted step (imputer, scaler, PCA, k-means, model) is fitted inside the training folds; hyperparameters were fixed beforehand.", options: { color: C.text1 } },
], { isTextBox: true, x: 0.9, y: 5.5, w: 11.5, h: 1.0, fontSize: 14, valign: "middle", margin: 0 });
s.addNotes("Runtimes on an Apple M5 Pro: StarDist 21 minutes (7 processes), features 40 seconds, training and evaluation about 1 minute.");

// ------------------------------------------------------------------ 4 QC
s = content("Lymphocytes are found reliably at ~1.1 µm/px", "Method");
image(s, `${P}/qc/overlay_AA.png`, 0.6, 1.35, 5.4 * 910 / 924, 5.4,
  "Three tiles from site AA: raw, StarDist nuclei with lymphocytes in cyan, and tissue compartments");
bullets(s, [
  "Tiles are coarser than the readme states: a lymphocyte is only about 6 pixels wide, so StarDist runs on 3× enlarged tiles.",
  "Lymphocyte rule: small (12–45 px²), round, and darker than the patient's own median nucleus, which keeps it stable across stain strengths.",
  "Dense, pale tumour nuclei are often missed, so tumour is measured as an area (green) rather than a cell count.",
  "Overlays were checked for 12 sites, including the pale test sites EI and F4.",
], { x: 6.4, y: 1.5, w: 6.3, h: 5.2 });
s.addText("Left: raw tile · middle: nuclei (cyan = lymphocyte) · right: tumour (green), mucin (blue), lymphoid aggregate (cyan), lumen (yellow)",
  { isTextBox: true, x: 6.4, y: 6.15, w: 6.3, h: 0.6, fontSize: 11, italic: true, color: C.accent5, margin: 0 });
s.addNotes("Quality control: the overlays in features_out/qc show every site. The bottom row shows a lymphocyte-rich area that is clearly picked up.");

// ------------------------------------------------------------------ 5 patient PCA
pres.addSection({ title: "Exploration" });
s = content("Patients form a gradient, not clusters", "Exploration");
image(s, `${P}/plots_explore/01_patient_pca.png`, 0.6, 1.35, 9.0, 9.0 * 1245 / 2079,
  "Patient-level PCA of 116 interpretable features coloured by label, site, split, model probability and two lymphocyte features");
bullets(s, [
  "Hospitals mix: no site forms its own island, unlike the ImageNet embeddings.",
  "PC1 follows the lymphocyte features, and the model's MSI probability rises along it.",
  "MSI is a gradient, not a cluster, as expected for a patient-level label.",
], { x: 9.9, y: 1.5, w: 2.85, h: 5.2, fontSize: 14 });
s.addNotes("One dot is one patient (360 patients including test). Test patients are grey in the label panel because their labels are hidden.");

// ------------------------------------------------------------------ 6 tile UMAP
s = content("MSI tiles sit at the lymphocyte-rich ends", "Exploration");
image(s, `${P}/plots_explore/04_tile_umap.png`, 0.6, 1.35, 9.0, 9.0 * 1304 / 2189,
  "Tile-level UMAP of 19 tile features coloured by label, site, tumour fraction, lymphocyte share, mucin and nucleus elongation");
bullets(s, [
  "15,318 tissue tiles, 19 measured features each.",
  "The structure is tissue makeup: tumour-rich vs stroma-rich, with mucin in its own branch.",
  "Hospitals are spread throughout.",
  "MSI tiles (orange) concentrate where the lymphocyte share is high.",
], { x: 9.9, y: 1.5, w: 2.85, h: 5.2, fontSize: 14 });
s.addNotes("This is why tile-level classification is noisy: most tiles of an MSI patient look like ordinary tissue, and only the lymphocyte-rich ones carry the signal.");

// ------------------------------------------------------------------ 7 clustermap
s = content("Clustering finds an MSI-rich, lymphocyte-high group", "Exploration");
image(s, `${P}/plots_explore/05_clustermap.png`, 0.6, 1.3, 5.6 * 1528 / 1389, 5.6,
  "Heatmap of 265 train patients by the top 25 features with hierarchical clustering and MSI and site colour bars");
bullets(s, [
  "Rows are the 265 training patients and columns are the 25 strongest features, both clustered.",
  "The top patient cluster has high lymphocyte share and density (left columns) and is clearly enriched for MSI (orange bar).",
  "Patients with many large, elongated non-lymphocyte nuclei (right columns) are mostly MSS.",
  "Hospital colours are spread across clusters, so the clusters are not hospital batches.",
], { x: 7.0, y: 1.5, w: 5.7, h: 5.2 });
s.addNotes("Unsupervised view: the clustering never saw labels, yet one cluster is strongly MSI-enriched.");

// ------------------------------------------------------------------ 8 family ablation
pres.addSection({ title: "What drives it" });
s = content("Lymphocyte features alone carry the signal", "What drives it");
const fams = ["Composition & heterogeneity", "Necrosis / debris", "Mucin", "Glands vs solid growth",
  "Nuclear shape (non-lymphocyte)", "Lymphocyte spatial pattern", "Lymphocyte amount (TILs)"];
s.addChart(pres.charts.BAR, [
  { name: "Only this family", labels: fams, values: [0.538, 0.501, 0.475, 0.399, 0.692, 0.715, 0.738] },
  { name: "All features except this family", labels: fams, values: [0.727, 0.737, 0.730, 0.742, 0.730, 0.715, 0.700] },
], axis({
  x: 0.6, y: 1.35, w: 8.4, h: 5.45, barDir: "bar", barGrouping: "clustered", chartColors: [H.accent1, "C9B6E0"],
  barGapWidthPct: 50, valAxisMinVal: 0.3, valAxisMaxVal: 0.8, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10,
  showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: "222222", catAxisLabelFontSize: 11,
}));
const cards = [
  ["0.74", "lymphocyte features alone, the same as all 116 features"],
  ["0.40", "gland features alone: worse than chance on unseen hospitals, so they don't transfer"],
  ["0.74", "all features without the gland family, slightly better than with it"],
];
cards.forEach(([big, small], i) => {
  const y = 1.45 + i * 1.8;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 9.3, y, w: 3.4, h: 1.6, fill: { color: C.background2 }, line: { type: "none" },
    rectRadius: 0.12, objectName: `abl-card-${i + 1}` });
  s.addText(big, { isTextBox: true, x: 9.5, y: y + 0.1, w: 3.0, h: 0.65, fontSize: 32, bold: true,
    color: i === 1 ? C.accent2 : C.accent1, fontFace: THEME.headFontFace, margin: 0, objectName: `abl-value-${i + 1}` });
  s.addText(small, { isTextBox: true, x: 9.5, y: y + 0.75, w: 3.05, h: 0.8, fontSize: 12, color: C.text1, margin: 0,
    valign: "top", objectName: `abl-label-${i + 1}` });
});
s.addNotes("Ablation with the same leave-hospital-out CV. Mucin and necrosis add nothing measurable at this resolution. Gland features flip direction between hospitals, likely because gland detection depends on staining and tissue handling.");

// ------------------------------------------------------------------ 8b tissue examples
s = content("What the lymphocyte features look like in tissue", "What drives it");
image(s, `${P}/plots_explore/10_examples_msi_vs_mss_q75.png`, 0.6, 1.3, 5.5 * 1618 / 1163, 5.5,
  "MSI tile (top) and MSS tile (bottom): raw tile, detected lymphocytes and tumour area, and nearest-neighbour links between lymphocytes");
s.addText([
  { text: "MSI (top): ", options: { bold: true, color: C.accent2 } },
  { text: "42 % of nuclei are lymphocytes, spread evenly through solid tumour sheets (Clark–Evans 1.06).", options: { breakLine: true } },
  { text: "MSS (bottom): ", options: { bold: true, color: C.accent1 } },
  { text: "24 % lymphocytes, sitting in small clumps (Clark–Evans 0.84).", options: { breakLine: true } },
  { text: "Clear examples: ", options: { bold: true } },
  { text: "MSI tile from the upper quarter, MSS tile from the lower quarter. Typical tiles differ much less (33 % vs 30 %); the signal is a shift summed over ~50 tiles per patient.", options: { breakLine: true } },
  { text: "Failure mode: ", options: { bold: true } },
  { text: "dark necrotic debris inside the MSS gland (bottom) is partly counted as lymphocytes." },
], { isTextBox: true, x: 8.6, y: 1.45, w: 4.1, h: 5.3, fontSize: 14, color: C.text1, valign: "top", paraSpaceAfter: 12, margin: 0 });
s.addNotes("Columns: raw tile; detections (cyan = lymphocyte, yellow ring = other nucleus, green = tumour area); each lymphocyte linked to its nearest lymphocyte neighbour. Short, uniform links = even spread; tight knots with long gaps = clumped. Both patients were predicted correctly out-of-fold (MSI 0.82, MSS 0.19). Tiles chosen automatically near the class quartiles, not hand-picked.");

// ------------------------------------------------------------------ 9 top features
s = content("Top features agree across all 6 large hospitals", "What drives it");
image(s, `${P}/plots_explore/06_feature_auroc.png`, 0.6, 1.3, 5.55 * 1284 / 811, 5.55,
  "Top 20 single features: overall and within-hospital AUROC coloured by feature family");
bullets(s, [
  "Above 0.5 means higher in MSI: lymphocyte share among all nuclei, and lymphocytes evenly spread through the tumour (Clark–Evans index).",
  "Below 0.5 means lower in MSI: elongated and large non-lymphocyte nuclei, i.e. less spindle-shaped stroma.",
  "Within-hospital AUROC is about as strong as overall AUROC, so these features reflect biology, not hospital.",
], { x: 9.6, y: 1.5, w: 3.1, h: 5.2, fontSize: 14 });
s.addNotes("Open circle = AUROC over all training patients. Filled dot = AUROC computed inside each of the 6 large hospitals and averaged (pair-weighted). '6/6 sites' = same direction in every large hospital.");

// ------------------------------------------------------------------ 10 within-site
pres.addSection({ title: "Robustness" });
s = content("The model works inside each hospital", "Robustness");
s.addChart(pres.charts.BAR, [{
  name: "within-site AUROC",
  labels: ["AA (61 pts, 15 MSI)", "D5 (25, 5)", "G4 (16, 7)", "AZ (14, 3)", "CK (13, 5)", "AD (11, 5)"],
  values: [0.745, 0.800, 0.794, 0.818, 0.850, 0.867],
}], axis({
  x: 0.6, y: 1.35, w: 8.0, h: 5.45, barDir: "col", chartColors: [H.accent3], barGapWidthPct: 60,
  valAxisMinVal: 0.5, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: false, catAxisLabelFontSize: 11,
  showTitle: true, title: "Out-of-fold AUROC within each large hospital (hospital never seen in training)",
}));
bullets(s, [
  "MSI rates differ a lot between hospitals (0–45 %), so a model could score well just by recognising the hospital.",
  "Inside each hospital, where that shortcut is impossible, the model still separates MSI from MSS (AUROC 0.75–0.87).",
  "Small hospitals mean wide uncertainty: AZ has only 3 MSI patients.",
], { x: 9.0, y: 1.5, w: 3.7, h: 5.2 });
s.addNotes("Predictions are out-of-fold, so each hospital's patients were scored by a model trained without that hospital.");

// ------------------------------------------------------------------ 11 leakage
s = content("Hospital signal is reduced, not removed", "Robustness");
s.addChart(pres.charts.BAR, [{
  name: "site balanced accuracy",
  labels: ["Chance (14 sites)", "13 literature features, Macenko", "13 literature features, raw stain",
    "116 bio features, Macenko", "116 bio features, raw stain", "ResNet-50 embedding", "Colour statistics (RGB / HED)"],
  values: [0.071, 0.225, 0.255, 0.346, 0.359, 0.386, 0.394],
}], axis({
  x: 0.6, y: 1.35, w: 8.0, h: 5.45, barDir: "bar", chartColors: [H.accent2], barGapWidthPct: 50,
  valAxisMinVal: 0, valAxisMaxVal: 0.5, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: false, catAxisLabelFontSize: 11,
  showTitle: true, title: "How well can the features guess the hospital? (balanced accuracy; lower is better)",
}));
bullets(s, [
  "Pure colour statistics identify the hospital best, which is the shortcut a CNN can learn.",
  "Cell and tissue features carry less hospital signal, and Macenko normalisation lowers it a little further.",
  "Still well above chance, so we rely on held-out-hospital validation and within-hospital checks.",
], { x: 9.0, y: 1.5, w: 3.7, h: 5.2 });
s.addNotes("Site prediction uses patient-grouped CV over the 14 sites with enough patients. Honest limitation: normalisation helps only slightly; counting-based features help more than colour correction.");

// ------------------------------------------------------------------ 12 takeaways
pres.addSection({ title: "Wrap-up" });
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Wrap-up" });
s.addText("Takeaways and next steps", { isTextBox: true, x: 0.8, y: 0.6, w: 11.7, h: 0.9, fontSize: 36, bold: true,
  color: C.background1, fontFace: THEME.headFontFace, margin: 0 });
const tk = [
  ["What works", "Counting lymphocytes in the tumour, the pathologist's main MSI sign, gives AUROC 0.74 on unseen hospitals, on a CPU."],
  ["Limitations", "48 MSI patients, so wide CIs (0.66–0.83). Hospital signal is reduced but not gone. Tumour nuclei are hard to resolve at ~1.1 µm/px."],
  ["Next", "Final model on lymphocyte features only. Compare with pathology foundation models (running on the EMBL cluster). Tests-saved vs MSI-missed analysis."],
];
tk.forEach(([h, d], i) => {
  const x = 0.8 + i * 4.0;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.0, w: 3.7, h: 4.3, fill: { color: "FFFFFF", transparency: 90 },
    line: { color: C.background2, width: 1 }, rectRadius: 0.12, objectName: `takeaway-card-${i + 1}` });
  s.addText(h, { isTextBox: true, x: x + 0.3, y: 2.3, w: 3.1, h: 0.6, fontSize: 22, bold: true, color: C.accent2,
    fontFace: THEME.headFontFace, margin: 0, objectName: `takeaway-title-${i + 1}` });
  s.addText(d, { isTextBox: true, x: x + 0.3, y: 3.05, w: 3.1, h: 3.0, fontSize: 16, color: C.background1, valign: "top",
    margin: 0, objectName: `takeaway-text-${i + 1}` });
});
s.addNotes("Close with the clinical angle: a cheap pre-screen on the slide that already exists, sending likely-MSI patients to confirmatory testing.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
