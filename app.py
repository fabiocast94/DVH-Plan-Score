import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
from io import BytesIO
from datetime import date
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, Image as RLImage, KeepTogether
)

# ============================================================
# 1) CRITERI METRICHE
# ============================================================
METRIC_CRITERIA = {
    "HI": "lower", "D95": "higher", "D98": "higher", "D2": "lower",
    "D50": "lower", "Dmax": "lower", "Dmean": "lower",
    "V95": "higher", "V90": "higher", "V107": "lower",
    "V20": "lower", "V5": "lower", "V10": "lower",
    "CI": "higher", "PI95": "higher", "CI95": "higher",
    "Mean": "lower", "Max": "lower", "Min": "lower",
    "MU": "lower"
}

EQUIV_THRESHOLD = 0.01


def better_value(old, new, metric):
    """Restituisce quale piano è migliore per una data metrica."""
    if pd.isna(old) or pd.isna(new):
        return "N/A"
    crit = METRIC_CRITERIA.get(metric, "lower")
    rel_diff = abs(new - old) / abs(old) if old != 0 else 0
    if rel_diff < EQUIV_THRESHOLD:
        return "Equivalente"
    if crit == "lower":
        return "Nuovo" if new < old else "Vecchio"
    else:
        return "Nuovo" if new > old else "Vecchio"


def classify_plan(x):
    """Classifica un nome piano come Vecchio / Nuovo / Unknown."""
    name = str(x).lower()
    if "vnc" in name or "new" in name:
        return "Nuovo"
    elif "ct" in name or "old" in name:
        return "Vecchio"
    return "Unknown"


def load_any_file(file):
    """Carica Excel o CSV con rilevamento automatico del separatore."""
    name = file.name.lower()
    if name.endswith(".csv"):
        try:
            sample = file.read(2048).decode("utf-8", errors="ignore")
            file.seek(0)
            sep = "\t" if "\t" in sample else ("," if sample.count(",") >= sample.count(";") else ";")
            for enc in ("utf-8", "ISO-8859-1"):
                try:
                    file.seek(0)
                    return pd.read_csv(file, sep=sep, encoding=enc)
                except UnicodeDecodeError:
                    continue
        except Exception as e:
            st.error(f"Errore CSV: {e}")
            return None
    try:
        return pd.read_excel(file)
    except Exception as e:
        st.error(f"Errore Excel: {e}")
        return None


def to_numeric_series(s):
    """Converte una serie in numerica gestendo la virgola decimale."""
    if s.dtype == object:
        s = s.astype(str).str.replace(",", ".", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


# ============================================================
# PDF GENERATOR
# ============================================================
TEAL       = colors.HexColor("#1a7a7a")
TEAL_LIGHT = colors.HexColor("#e8f5f5")
ORANGE     = colors.HexColor("#e07b39")
GRAY_DARK  = colors.HexColor("#2d2d2d")
GRAY_MID   = colors.HexColor("#888888")
GRAY_LIGHT = colors.HexColor("#f5f5f5")
RED_SOFT   = colors.HexColor("#c0392b")
GREEN_SOFT = colors.HexColor("#27ae60")


def _pdf_styles():
    s = getSampleStyleSheet()
    base = dict(fontName="Helvetica", textColor=GRAY_DARK)
    return {
        "title":    ParagraphStyle("T",  fontSize=20, textColor=TEAL,    alignment=TA_CENTER, spaceAfter=4,  leading=24, **{k:v for k,v in base.items() if k!='textColor'}),
        "subtitle": ParagraphStyle("ST", fontSize=10, textColor=GRAY_MID, alignment=TA_CENTER, spaceAfter=2, leading=13, **{k:v for k,v in base.items() if k!='textColor'}),
        "h1":       ParagraphStyle("H1", fontSize=13, textColor=TEAL,    spaceBefore=14, spaceAfter=5, leading=16, fontName="Helvetica-Bold"),
        "h2":       ParagraphStyle("H2", fontSize=10, textColor=ORANGE,  spaceBefore=8,  spaceAfter=3, leading=13, fontName="Helvetica-Bold"),
        "body":     ParagraphStyle("B",  fontSize=9,  textColor=GRAY_DARK, leading=13, alignment=TA_JUSTIFY, spaceAfter=3),
        "cell":     ParagraphStyle("C",  fontSize=8,  textColor=GRAY_DARK, leading=10),
        "cell_hdr": ParagraphStyle("CH", fontSize=8,  textColor=colors.white, leading=10, fontName="Helvetica-Bold"),
        "note":     ParagraphStyle("N",  fontSize=8,  textColor=GRAY_MID,  leading=11, leftIndent=10),
        "verdict_good": ParagraphStyle("VG", fontSize=13, textColor=GREEN_SOFT, alignment=TA_CENTER, fontName="Helvetica-Bold", leading=18),
        "verdict_bad":  ParagraphStyle("VB", fontSize=13, textColor=RED_SOFT,   alignment=TA_CENTER, fontName="Helvetica-Bold", leading=18),
    }


def _make_table(rows, col_widths, st_styles):
    """Crea una Table ReportLab con stile zebra."""
    base_style = [
        ("BACKGROUND",    (0,0), (-1,0),  TEAL),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [GRAY_LIGHT, colors.white]),
        ("GRID",          (0,0), (-1,-1), 0.3, colors.HexColor("#cccccc")),
        ("LEFTPADDING",   (0,0), (-1,-1), 5),
        ("RIGHTPADDING",  (0,0), (-1,-1), 5),
        ("TOPPADDING",    (0,0), (-1,-1), 3),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
    ] + st_styles
    return Table(rows, colWidths=col_widths, style=TableStyle(base_style), repeatRows=1)


def generate_pdf_report(results_df, ptv_stats, oar_stats, wilcox_df,
                        summary, has_MU, mu_stats, heatmap_figs):
    """Genera il PDF e lo restituisce come BytesIO."""
    buf = BytesIO()
    pdf_styles = _pdf_styles()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=2.2*cm, rightMargin=2.2*cm,
        topMargin=2.2*cm, bottomMargin=2.2*cm
    )

    W = A4[0] - 4.4*cm  # larghezza utile
    story = []

    # ── Intestazione ──────────────────────────────────────────
    story.append(Paragraph("Report Confronto Piani di Radioterapia", pdf_styles["title"]))
    story.append(Paragraph(f"Generato il {date.today().strftime('%d/%m/%Y')} · Analisi multi-struttura e multi-metrica", pdf_styles["subtitle"]))
    story.append(HRFlowable(width="100%", thickness=1, color=TEAL, spaceAfter=10))
    story.append(Spacer(1, 0.2*cm))

    # ── 1. Sommario esecutivo ─────────────────────────────────
    story.append(Paragraph("1. Sommario Esecutivo", pdf_styles["h1"]))

    n_paz   = results_df["ID"].nunique()
    n_struct= results_df["Struttura"].nunique()
    n_met   = results_df["Metrica"].nunique()

    c_nuovo  = summary.get("Nuovo", 0)
    c_vecchio= summary.get("Vecchio", 0)
    c_equiv  = summary.get("Equivalente", 0)
    c_tot    = c_nuovo + c_vecchio + c_equiv

    pct_n = c_nuovo  / c_tot * 100 if c_tot else 0
    pct_v = c_vecchio/ c_tot * 100 if c_tot else 0
    pct_e = c_equiv  / c_tot * 100 if c_tot else 0

    story.append(Paragraph(
        f"L'analisi ha coinvolto <b>{n_paz} pazienti</b>, "
        f"<b>{n_struct} strutture</b> e <b>{n_met} metriche</b>, "
        f"per un totale di <b>{c_tot} confronti</b>.",
        pdf_styles["body"]
    ))
    story.append(Spacer(1, 0.2*cm))

    # Tabella conteggi
    cnt_data = [
        [Paragraph(h, pdf_styles["cell_hdr"]) for h in ["Piano", "Confronti vinti", "% sul totale"]],
        [Paragraph("Nuovo",      pdf_styles["cell"]), Paragraph(str(c_nuovo),  pdf_styles["cell"]), Paragraph(f"{pct_n:.1f}%", pdf_styles["cell"])],
        [Paragraph("Vecchio",    pdf_styles["cell"]), Paragraph(str(c_vecchio),pdf_styles["cell"]), Paragraph(f"{pct_v:.1f}%", pdf_styles["cell"])],
        [Paragraph("Equivalente",pdf_styles["cell"]), Paragraph(str(c_equiv),  pdf_styles["cell"]), Paragraph(f"{pct_e:.1f}%", pdf_styles["cell"])],
    ]
    story.append(_make_table(cnt_data, [W*0.4, W*0.3, W*0.3], []))
    story.append(Spacer(1, 0.3*cm))

    # Verdetto
    if c_nuovo > c_vecchio:
        verdict_txt = "VERDETTO: Il piano NUOVO è complessivamente superiore"
        story.append(Paragraph(verdict_txt, pdf_styles["verdict_good"]))
    elif c_vecchio > c_nuovo:
        verdict_txt = "VERDETTO: Il piano VECCHIO risulta complessivamente migliore"
        story.append(Paragraph(verdict_txt, pdf_styles["verdict_bad"]))
    else:
        story.append(Paragraph("VERDETTO: I due piani risultano equivalenti", pdf_styles["h2"]))

    story.append(Spacer(1, 0.4*cm))

    # ── 2. Statistiche PTV ───────────────────────────────────
    story.append(Paragraph("2. Copertura del Bersaglio (PTV)", pdf_styles["h1"]))
    story.append(Paragraph(
        "La tabella seguente riassume media ± DS delle principali metriche dosimetriche "
        "sul volume bersaglio (PTV) per i due piani.",
        pdf_styles["body"]
    ))
    story.append(Spacer(1, 0.15*cm))

    if not ptv_stats.empty:
        hdr = [Paragraph(h, pdf_styles["cell_hdr"]) for h in
               ["Struttura", "Metrica", "Vecchio (media±DS)", "Nuovo (media±DS)"]]
        ptv_rows = [hdr]
        for _, r in ptv_stats.iterrows():
            old_s = f"{r['Media_Vecchio']:.2f} ± {r['DevStd_Vecchio']:.2f}" if not pd.isna(r['Media_Vecchio']) and not pd.isna(r['DevStd_Vecchio']) else (f"{r['Media_Vecchio']:.2f}" if not pd.isna(r['Media_Vecchio']) else "N/A")
            new_s = f"{r['Media_Nuovo']:.2f} ± {r['DevStd_Nuovo']:.2f}"   if not pd.isna(r['Media_Nuovo']) and not pd.isna(r['DevStd_Nuovo']) else (f"{r['Media_Nuovo']:.2f}" if not pd.isna(r['Media_Nuovo']) else "N/A")
            ptv_rows.append([
                Paragraph(str(r["Struttura"]), pdf_styles["cell"]),
                Paragraph(str(r["Metrica"]),   pdf_styles["cell"]),
                Paragraph(old_s, pdf_styles["cell"]),
                Paragraph(new_s, pdf_styles["cell"]),
            ])
        story.append(_make_table(ptv_rows, [W*0.25, W*0.15, W*0.3, W*0.3], []))
    else:
        story.append(Paragraph("Nessun dato PTV disponibile.", pdf_styles["note"]))

    story.append(Spacer(1, 0.4*cm))

    # ── 3. Statistiche OAR ───────────────────────────────────
    story.append(Paragraph("3. Organi a Rischio (OAR)", pdf_styles["h1"]))
    story.append(Paragraph(
        "Valori medi delle dosi agli organi a rischio. Un valore inferiore indica "
        "generalmente una migliore protezione dell'organo (per le metriche di tipo Dmean, Dmax, Vxx).",
        pdf_styles["body"]
    ))
    story.append(Spacer(1, 0.15*cm))

    if not oar_stats.empty:
        hdr = [Paragraph(h, pdf_styles["cell_hdr"]) for h in
               ["Struttura", "Metrica", "Vecchio (media±DS)", "Nuovo (media±DS)"]]
        oar_rows = [hdr]
        for _, r in oar_stats.iterrows():
            old_s = f"{r['Media_Vecchio']:.2f} ± {r['DevStd_Vecchio']:.2f}" if not pd.isna(r['Media_Vecchio']) and not pd.isna(r['DevStd_Vecchio']) else (f"{r['Media_Vecchio']:.2f}" if not pd.isna(r['Media_Vecchio']) else "N/A")
            new_s = f"{r['Media_Nuovo']:.2f} ± {r['DevStd_Nuovo']:.2f}"    if not pd.isna(r['Media_Nuovo']) and not pd.isna(r['DevStd_Nuovo']) else (f"{r['Media_Nuovo']:.2f}" if not pd.isna(r['Media_Nuovo']) else "N/A")
            oar_rows.append([
                Paragraph(str(r["Struttura"]), pdf_styles["cell"]),
                Paragraph(str(r["Metrica"]),   pdf_styles["cell"]),
                Paragraph(old_s, pdf_styles["cell"]),
                Paragraph(new_s, pdf_styles["cell"]),
            ])
        story.append(_make_table(oar_rows, [W*0.25, W*0.15, W*0.3, W*0.3], []))
    else:
        story.append(Paragraph("Nessun dato OAR disponibile.", pdf_styles["note"]))

    story.append(Spacer(1, 0.4*cm))

    # ── 4. Analisi Wilcoxon ──────────────────────────────────
    story.append(Paragraph("4. Significatività Statistica (Test di Wilcoxon)", pdf_styles["h1"]))
    story.append(Paragraph(
        "Il test di Wilcoxon paired signed-rank verifica se le differenze tra i piani "
        "sono statisticamente significative (soglia p&lt;0.05). Sono riportati solo i "
        "confronti con almeno 2 osservazioni valide.",
        pdf_styles["body"]
    ))
    story.append(Spacer(1, 0.15*cm))

    sig_df = wilcox_df.dropna(subset=["p-value"])
    if not sig_df.empty:
        hdr = [Paragraph(h, pdf_styles["cell_hdr"]) for h in
               ["Struttura", "Metrica", "p-value", "Significativo"]]
        w_rows = [hdr]
        extra_style = []
        for i, (_, r) in enumerate(sig_df.iterrows(), start=1):
            sig_txt = "SI  (p<0.05)" if r["Significativo"] else "no"
            sig_col = GREEN_SOFT if r["Significativo"] else GRAY_MID
            w_rows.append([
                Paragraph(str(r["Struttura"]), pdf_styles["cell"]),
                Paragraph(str(r["Metrica"]),   pdf_styles["cell"]),
                Paragraph(f"{r['p-value']:.4f}", pdf_styles["cell"]),
                Paragraph(sig_txt, ParagraphStyle("sc", fontSize=8, textColor=sig_col, leading=10, fontName="Helvetica-Bold")),
            ])
        story.append(_make_table(w_rows, [W*0.3, W*0.2, W*0.2, W*0.3], extra_style))
    else:
        story.append(Paragraph("Nessun risultato Wilcoxon disponibile.", pdf_styles["note"]))

    story.append(Spacer(1, 0.4*cm))

    # ── 5. Monitor Units ─────────────────────────────────────
    if has_MU and mu_stats is not None:
        story.append(Paragraph("5. Monitor Units (MU)", pdf_styles["h1"]))
        story.append(Paragraph(
            "Le Monitor Units rappresentano il carico tecnico della macchina. "
            "Un valore inferiore è generalmente preferibile in termini di efficienza del trattamento.",
            pdf_styles["body"]
        ))
        story.append(Spacer(1, 0.15*cm))
        hdr = [Paragraph(h, pdf_styles["cell_hdr"]) for h in
               ["Piano", "Media MU", "Dev. Std.", "Min", "Max"]]
        mu_rows = [hdr]
        for _, r in mu_stats.iterrows():
            std_s = f"{r['std']:.1f}" if not pd.isna(r["std"]) else "N/A"
            mu_rows.append([Paragraph(str(v), pdf_styles["cell"]) for v in [
                r["TipoPiano"],
                f"{r['mean']:.1f}",
                std_s,
                f"{r['min']:.1f}",
                f"{r['max']:.1f}",
            ]])
        story.append(_make_table(mu_rows, [W*0.2, W*0.2, W*0.2, W*0.2, W*0.2], []))
        story.append(Spacer(1, 0.4*cm))

    # ── 6. Heatmap ───────────────────────────────────────────
    if heatmap_figs:
        story.append(PageBreak())
        story.append(Paragraph("6. Heatmap delle Variazioni (Delta %)", pdf_styles["h1"]))
        story.append(Paragraph(
            "Le heatmap mostrano la variazione percentuale (Nuovo vs Vecchio) per ogni "
            "paziente e metrica. Colori caldi (rosso) indicano aumento, freddi (blu) riduzione.",
            pdf_styles["body"]
        ))
        story.append(Spacer(1, 0.2*cm))
        for struct_name, fig_buf in heatmap_figs:
            story.append(Paragraph(struct_name, pdf_styles["h2"]))
            # Proporzioni reali dell'immagine per evitare schiacciamento
            from PIL import Image as PILImage
            fig_buf.seek(0)
            with PILImage.open(fig_buf) as pil_img:
                img_w_px, img_h_px = pil_img.size
            fig_buf.seek(0)
            aspect = img_h_px / img_w_px
            img_w  = min(W, 16*cm)
            img_h  = img_w * aspect
            max_h  = 18*cm
            if img_h > max_h:
                img_h = max_h
                img_w = img_h / aspect
            img = RLImage(fig_buf, width=img_w, height=img_h)
            story.append(img)
            story.append(Spacer(1, 0.4*cm))

    # ── Note finali ───────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=TEAL_LIGHT, spaceBefore=10, spaceAfter=6))
    story.append(Paragraph(
        "Report generato automaticamente dall'applicazione di analisi piani RT. "
        "I risultati devono essere interpretati dal clinico in contesto con i vincoli "
        "dosimetrici del protocollo specifico.",
        pdf_styles["note"]
    ))

    doc.build(story)
    buf.seek(0)
    return buf


# ============================================================
# STREAMLIT APP
# ============================================================
st.set_page_config(page_title="Analisi Piani RT", page_icon="🔬", layout="wide")
st.title("🔬 Analisi Multi-Struttura, Multi-Metrica e Monitor Units (MU)")

# ── Istruzioni ────────────────────────────────────────────────────────────────
with st.expander("📋 Come preparare il file Excel / CSV — leggi prima di caricare", expanded=False):
    st.markdown("""
### Formato richiesto del file

Il file può essere `.xlsx` (Excel) oppure `.csv` (con separatore `,`, `;` o `tab`).

#### ✅ Colonne obbligatorie

| Nome colonna | Descrizione | Esempio |
|---|---|---|
| `patientID` (o qualsiasi colonna con **"id"** nel nome) | Identificativo paziente | `PAZ001` |
| `planID` (o qualsiasi colonna con **"plan"** nel nome) | Nome del piano | vedi sotto |

#### 🏷️ Valori della colonna Piano

| Tipo piano | Parole chiave nel nome |
|---|---|
| **Vecchio** | `ct`, `old` |
| **Nuovo** | `vnc`, `new` |

#### 📐 Colonne metriche: formato `NomeStruttura(Metrica)`

Esempi: `PTV(D95)`, `Brainstem(Dmean)`, `Lung_R(V20)`

#### 🗂️ Struttura righe: due righe per paziente (vecchio + nuovo)

| patientID | planID | PTV(D95) | Brainstem(Dmean) | MU |
|---|---|---|---|---|
| PAZ001 | CT_plan | 58.2 | 18.4 | 520 |
| PAZ001 | VNC_plan | 57.9 | 17.9 | 510 |
    """)

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("Carica file Excel o CSV", type=["xlsx", "csv"])

if not uploaded_file:
    st.info("⬆️ Carica un file per iniziare l'analisi.")
    st.stop()

# ── Caricamento dati ──────────────────────────────────────────────────────────
df = load_any_file(uploaded_file)
if df is None:
    st.stop()

df.columns = df.columns.astype(str).str.strip()

# ── Colonne ID e Piano ────────────────────────────────────────────────────────
col_plan = next((c for c in df.columns if "plan" in c.lower()), "planID")
# FIX: escludiamo la colonna del piano (es. "planID" contiene "id")
col_id = next(
    (c for c in df.columns if "id" in c.lower() and c != col_plan),
    "patientID"
)

if col_plan not in df.columns or col_id not in df.columns:
    st.error(
        f"Colonne non trovate. Servono una colonna piano (es. 'planID') e una colonna "
        f"paziente (es. 'patientID'). Colonne presenti: {list(df.columns)}"
    )
    st.stop()

# ── Classificazione piani ─────────────────────────────────────────────────────
df["TipoPiano"] = df[col_plan].apply(classify_plan)

unknown_plans = df[df["TipoPiano"] == "Unknown"][col_plan].unique()
if len(unknown_plans):
    st.warning(
        f"⚠️ Piani non riconosciuti (esclusi): **{', '.join(map(str, unknown_plans))}**. "
        "Il nome deve contenere `ct`/`old` (vecchio) o `vnc`/`new` (nuovo)."
    )

# ── Strutture e metriche ──────────────────────────────────────────────────────
structures = {}
for col in df.columns:
    if "(" in col and ")" in col:
        struct = col.split("(")[0].strip()
        metric = col.split("(")[1].split(")")[0].strip()
        structures.setdefault(struct, {})[metric] = col

has_MU = "MU" in df.columns
if not has_MU:
    st.warning("⚠️ Nessuna colonna 'MU' trovata. L'analisi MU sarà esclusa.")

# FIX: conversione numerica di tutte le metriche e di MU (gestisce testo e virgola decimale)
for _metrics in structures.values():
    for _col in _metrics.values():
        df[_col] = to_numeric_series(df[_col])
if has_MU:
    df["MU"] = to_numeric_series(df["MU"])

with st.expander("Strutture rilevate nel file"):
    st.write(list(structures.keys()))

# ── Calcolo risultati ─────────────────────────────────────────────────────────
@st.cache_data
def compute_results(df_hash, structures, col_id):
    """Calcola tutti i risultati (cachato per evitare ricalcoli a ogni interazione)."""
    rows = []
    for id_val in df_hash[col_id].unique():
        temp = df_hash[df_hash[col_id] == id_val]
        for struct, metrics in structures.items():
            for met, col in metrics.items():
                rows_old = temp[temp["TipoPiano"] == "Vecchio"]
                rows_new = temp[temp["TipoPiano"] == "Nuovo"]
                v_old = rows_old[col].iloc[0] if not rows_old.empty else np.nan
                v_new = rows_new[col].iloc[0] if not rows_new.empty else np.nan
                diff_pct = ((v_new - v_old) / abs(v_old) * 100) if (not pd.isna(v_old) and not pd.isna(v_new) and v_old != 0) else np.nan
                rows.append({
                    "ID": id_val, "Struttura": struct, "Metrica": met,
                    "Valore Vecchio": v_old, "Valore Nuovo": v_new,
                    "Δ %": diff_pct, "Migliore": better_value(v_old, v_new, met)
                })
    res = pd.DataFrame(rows)
    if res.empty:
        res = pd.DataFrame(columns=["ID", "Struttura", "Metrica", "Valore Vecchio",
                                    "Valore Nuovo", "Δ %", "Migliore"])
    res["Struttura_upper"] = res["Struttura"].astype(str).str.upper()
    return res

df_filtered = df[df["TipoPiano"] != "Unknown"].copy()
results_df = compute_results(df_filtered, structures, col_id)

if results_df.empty:
    st.error("Nessun dato da analizzare: controlla i nomi delle colonne e dei piani.")
    st.stop()

# ── Sidebar filtri ────────────────────────────────────────────────────────────
st.sidebar.header("🔍 Filtri")
structs_sel = st.sidebar.multiselect("Strutture", sorted(results_df["Struttura"].unique()))
metrics_sel = st.sidebar.multiselect("Metriche",  sorted(results_df["Metrica"].unique()))

rf = results_df.copy()
if structs_sel:
    rf = rf[rf["Struttura"].isin(structs_sel)]
if metrics_sel:
    rf = rf[rf["Metrica"].isin(metrics_sel)]

# ── Split PTV / OAR ───────────────────────────────────────────────────────────
PTV_df = rf[rf["Struttura_upper"].str.contains("PTV")]
OAR_df = rf[~rf["Struttura_upper"].str.contains("PTV")]

# ── Tabelle risultati ─────────────────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    st.subheader("📊 Risultati PTV")
    st.dataframe(PTV_df, use_container_width=True)
with col2:
    st.subheader("🫁 Risultati OAR")
    st.dataframe(OAR_df, use_container_width=True)

# ── Statistiche ───────────────────────────────────────────────────────────────
def summary_values(df_group):
    return df_group.groupby(["Struttura", "Metrica"]).agg(
        Media_Vecchio=("Valore Vecchio", "mean"),
        DevStd_Vecchio=("Valore Vecchio", "std"),
        Media_Nuovo=("Valore Nuovo", "mean"),
        DevStd_Nuovo=("Valore Nuovo", "std"),
    ).reset_index()

PTV_stats = summary_values(PTV_df)
OAR_stats = summary_values(OAR_df)

col3, col4 = st.columns(2)
with col3:
    st.subheader("📈 Statistiche PTV")
    st.dataframe(PTV_stats, use_container_width=True)
with col4:
    st.subheader("📈 Statistiche OAR")
    st.dataframe(OAR_stats, use_container_width=True)

# ── Wilcoxon ─────────────────────────────────────────────────────────────────
wilcox_rows = []
for struct in rf["Struttura"].unique():
    for met in rf["Metrica"].unique():
        vals = rf[(rf["Struttura"] == struct) & (rf["Metrica"] == met)]
        # FIX: escludiamo i NaN prima del test
        vals = vals.dropna(subset=["Valore Vecchio", "Valore Nuovo"])
        if len(vals) < 2:
            continue
        try:
            stat, p = wilcoxon(vals["Valore Vecchio"], vals["Valore Nuovo"])
        except Exception:
            stat, p = np.nan, np.nan
        wilcox_rows.append([struct, met, stat, p])

wilcox_df = pd.DataFrame(wilcox_rows, columns=["Struttura", "Metrica", "Statistic", "p-value"])
wilcox_df["p-value"] = pd.to_numeric(wilcox_df["p-value"], errors="coerce")
wilcox_df["Significativo"] = wilcox_df["p-value"] < 0.05

st.subheader("📊 Test di Wilcoxon")
st.dataframe(wilcox_df, use_container_width=True)

# ── MU ────────────────────────────────────────────────────────────────────────
mu_stats = None
if has_MU:
    st.subheader("⚡ Analisi Monitor Units (MU)")
    mu_stats = (
        df_filtered.groupby("TipoPiano")["MU"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    st.dataframe(mu_stats, use_container_width=True)

    mu_data = {
        t: pd.to_numeric(
            df_filtered[df_filtered["TipoPiano"] == t]["MU"], errors="coerce"
        ).dropna().values
        for t in ["Vecchio", "Nuovo"]
    }

    # FIX: niente più `labels=` (rimosso nelle nuove versioni di Matplotlib)
    if len(mu_data["Vecchio"]) > 0 and len(mu_data["Nuovo"]) > 0:
        fig_mu, ax_mu = plt.subplots(figsize=(5, 3))
        ax_mu.boxplot(
            [mu_data["Vecchio"], mu_data["Nuovo"]],
            patch_artist=True,
            boxprops=dict(facecolor="#e8f5f5"),
            medianprops=dict(color="#1a7a7a", linewidth=2),
        )
        ax_mu.set_xticks([1, 2])
        ax_mu.set_xticklabels(["Vecchio", "Nuovo"])
        ax_mu.set_ylabel("MU")
        ax_mu.set_title("Distribuzione Monitor Units")
        st.pyplot(fig_mu)
        plt.close(fig_mu)
    else:
        st.info("Dati MU insufficienti per il boxplot.")

# ── Heatmap ───────────────────────────────────────────────────────────────────
st.subheader("🔥 Heatmap per struttura")

heatmap_figs = []  # (nome_struttura, BytesIO)

for struct in rf["Struttura"].unique():
    df_s = rf[rf["Struttura"] == struct]
    hmap = df_s.pivot_table(index="ID", columns="Metrica", values="Δ %")
    if hmap.empty or hmap.isna().all().all():
        st.info(f"Nessun dato per {struct}")
        continue

    fig, ax = plt.subplots(
        figsize=(max(6, len(hmap.columns) * 1.5), max(3, len(hmap.index) * 1.2))
    )
    sns.heatmap(hmap, cmap="coolwarm", center=0, annot=True, fmt=".1f",
                linewidths=0.5, cbar_kws={"label": "Δ% (Nuovo vs Vecchio)"}, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_title(f"Heatmap Δ% – {struct}")
    st.pyplot(fig)
    plt.close(fig)

    # Versione anonimizzata per il PDF: sostituiamo gli ID con "Paz. 1", "Paz. 2", ...
    hmap_anon = hmap.copy()
    hmap_anon.index = [f"Paz. {i+1}" for i in range(len(hmap_anon))]

    n_cols_h = len(hmap_anon.columns)
    n_rows_h = len(hmap_anon.index)
    fig_w_h  = max(8, n_cols_h * 1.1)
    fig_h_h  = max(4, n_rows_h * 0.6) + 2
    annot_fs = max(9, min(13, int(200 / (n_cols_h * n_rows_h + 1))))

    fig_pdf, ax_pdf = plt.subplots(figsize=(fig_w_h, fig_h_h))
    fig_pdf.patch.set_facecolor("white")

    sns.heatmap(
        hmap_anon, cmap="coolwarm", center=0, annot=True, fmt=".1f",
        annot_kws={"size": annot_fs, "weight": "bold"},
        linewidths=1, linecolor="#dddddd",
        cbar_kws={"label": "Δ% (Nuovo vs Vecchio)", "shrink": 0.8},
        ax=ax_pdf
    )
    ax_pdf.set_title(f"Heatmap Δ% – {struct}", fontsize=14, fontweight="bold", pad=14)
    ax_pdf.set_xlabel("Metrica", fontsize=11, labelpad=8)
    ax_pdf.set_ylabel("Paziente", fontsize=11, labelpad=8)
    ax_pdf.set_xticklabels(ax_pdf.get_xticklabels(), rotation=40, ha="right", fontsize=10)
    ax_pdf.set_yticklabels(ax_pdf.get_yticklabels(), rotation=0, fontsize=10)
    ax_pdf.tick_params(axis="both", which="both", length=0)
    fig_pdf.tight_layout(pad=1.5)

    img_buf = BytesIO()
    fig_pdf.savefig(img_buf, format="png", bbox_inches="tight", dpi=200)
    img_buf.seek(0)
    heatmap_figs.append((struct, img_buf))
    plt.close(fig_pdf)

# ── Risultato finale ──────────────────────────────────────────────────────────
st.subheader("🏁 Risultato Finale")

summary = rf["Migliore"].value_counts()
st.write(summary)

c_nuovo   = summary.get("Nuovo", 0)
c_vecchio = summary.get("Vecchio", 0)

if c_nuovo > c_vecchio:
    st.success("🎉 Il piano NUOVO è complessivamente migliore!")
elif c_vecchio > c_nuovo:
    st.error("⚠️ Il piano VECCHIO risulta migliore su queste metriche.")
else:
    st.info("I due piani sono equivalenti.")

# ── Download Excel ────────────────────────────────────────────────────────────
st.subheader("⬇️ Download risultati")

xlsx_buf = BytesIO()
with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
    PTV_df.to_excel(writer, sheet_name="PTV",        index=False)
    OAR_df.to_excel(writer, sheet_name="OAR",        index=False)
    wilcox_df.to_excel(writer, sheet_name="Wilcoxon",index=False)
    PTV_stats.to_excel(writer, sheet_name="PTV_stats",index=False)
    OAR_stats.to_excel(writer, sheet_name="OAR_stats",index=False)
    if has_MU and mu_stats is not None:
        mu_stats.to_excel(writer, sheet_name="MU", index=False)
xlsx_buf.seek(0)

st.download_button(
    "📥 Scarica Excel completo",
    xlsx_buf,
    file_name="risultati_analisi_RT.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

# ── Download PDF ───────────────────────────────────────────────────────────────
with st.spinner("Generazione PDF in corso..."):
    pdf_buf = generate_pdf_report(
        results_df=rf,
        ptv_stats=PTV_stats,
        oar_stats=OAR_stats,
        wilcox_df=wilcox_df,
        summary=summary,
        has_MU=has_MU,
        mu_stats=mu_stats,
        heatmap_figs=heatmap_figs,
    )

st.download_button(
    "📄 Scarica Report PDF",
    pdf_buf,
    file_name="report_confronto_piani_RT.pdf",
    mime="application/pdf"
)
