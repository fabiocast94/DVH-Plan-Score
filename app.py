import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
from io import BytesIO
import base64
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt

# ============================================================
# 1) CRITERI METRICHE
# ============================================================
METRIC_CRITERIA = {
    "HI": "lower", "D95": "higher", "D98": "higher", "D2": "lower",
    "D50": "lower", "Dmax": "lower", "Dmean": "lower",
    "V95": "higher","V90": "higher","V107": "lower",
    "V20": "lower","V5": "lower","V10": "lower",
    "CI": "higher","PI95":"higher","CI95":"higher",
    "Mean":"lower","Max":"lower","Min":"lower",
    "MU":"lower"
}

EQUIV_THRESHOLD = 0.01

def better_value(old, new, metric):
    if pd.isna(old) or pd.isna(new):
        return "N/A"
    crit = METRIC_CRITERIA.get(metric, "lower")
    rel_diff = abs(new - old) / old if old != 0 else 0
    if rel_diff < EQUIV_THRESHOLD:
        return "Equivalente"
    if crit == "lower":
        return "Nuovo" if new < old else "Vecchio"
    else:
        return "Nuovo" if new > old else "Vecchio"

# ============================================================
# TITOLO
# ============================================================
st.title("🔬 Analisi Multi-Struttura, Multi-Metrica e Monitor Units (MU)")

# ============================================================
# SEZIONE ISTRUZIONI FORMATO FILE
# ============================================================
with st.expander("📋 Come preparare il file Excel / CSV — leggi prima di caricare", expanded=False):

    st.markdown("""
    ### Formato richiesto del file

    Il file può essere in formato **`.xlsx`** (Excel) oppure **`.csv`** (con separatore `,`, `;` o `tab`).

    ---

    #### ✅ Colonne obbligatorie

    | Nome colonna | Descrizione | Esempio |
    |---|---|---|
    | `patientID` (o qualsiasi colonna con **"id"** nel nome) | Identificativo univoco del paziente | `PAZ001`, `P01` |
    | `planID` (o qualsiasi colonna con **"plan"** nel nome) | Nome del piano di trattamento | vedi sotto |

    > 💡 I nomi delle colonne non devono essere esatti: basta che contengano `id` o `plan` (case-insensitive).  
    > Esempio: `Patient_ID`, `PlanName`, `PLAN_ID` vanno tutti bene.

    ---

    #### 🏷️ Valori della colonna Piano (`planID`)

    La colonna del piano deve permettere di distinguere tra **piano vecchio** e **piano nuovo**:

    | Tipo piano | Parole chiave riconosciute nel nome |
    |---|---|
    | **Vecchio** (riferimento) | `ct`, `old` |
    | **Nuovo** (da confrontare) | `vnc`, `new` |

    Esempi validi: `CT_plan`, `old_VMAT`, `VNC_plan`, `new_IMPT`

    > ⚠️ Se il nome del piano non contiene nessuna di queste parole chiave, viene classificato come **"Unknown"** e **non verrà analizzato**.

    ---

    #### 📐 Colonne delle metriche dosimetriche

    Le colonne delle strutture e metriche devono seguire **esattamente** questo formato:

    ```
    NomeStruttura(Metrica)
    ```

    **Esempi:**

    | Colonna | Struttura | Metrica |
    |---|---|---|
    | `PTV(D95)` | PTV | D95 |
    | `PTV(D2)` | PTV | D2 |
    | `PTV(HI)` | PTV | HI |
    | `Brainstem(Dmean)` | Brainstem | Dmean |
    | `Parotid_L(Dmean)` | Parotid_L | Dmean |
    | `SpinalCord(Dmax)` | SpinalCord | Dmax |
    | `Lung_R(V20)` | Lung_R | V20 |

    > ⚠️ Le parentesi `(` e `)` sono **obbligatorie**. Senza di esse la colonna viene ignorata.

    ---

    #### 📊 Metriche riconosciute e criterio di ottimizzazione

    | Metrica | Criterio | Metrica | Criterio |
    |---|---|---|---|
    | `D95`, `D98` | ↑ più alto = meglio | `D2`, `D50`, `Dmax`, `Dmean` | ↓ più basso = meglio |
    | `V95`, `V90` | ↑ più alto = meglio | `V107`, `V20`, `V10`, `V5` | ↓ più basso = meglio |
    | `CI`, `CI95`, `PI95` | ↑ più alto = meglio | `HI` | ↓ più basso = meglio |
    | `Mean`, `Max`, `Min` | ↓ più basso = meglio | `MU` | ↓ più basso = meglio |

    > Le metriche non presenti in questa lista vengono comunque mostrate, ma il confronto Migliore/Peggiore usa il criterio **"lower"** di default.

    ---

    #### ➕ Colonna MU (opzionale)

    Puoi aggiungere una colonna chiamata esattamente **`MU`** per includere l'analisi delle Monitor Units.  
    Se assente, l'analisi MU viene semplicemente saltata senza errori.

    ---

    #### 🗂️ Struttura righe

    Ogni paziente deve avere **due righe**: una per il piano vecchio e una per il piano nuovo.

    | patientID | planID | PTV(D95) | PTV(D2) | Brainstem(Dmean) | MU |
    |---|---|---|---|---|---|
    | PAZ001 | CT_plan | 58.2 | 62.1 | 18.4 | 520 |
    | PAZ001 | VNC_plan | 57.9 | 61.8 | 17.9 | 510 |
    | PAZ002 | CT_plan | 59.1 | 63.0 | 20.1 | 545 |
    | PAZ002 | VNC_plan | 58.8 | 62.5 | 19.5 | 530 |

    ---

    #### ❌ Errori comuni da evitare

    - **Spazi extra** nei nomi delle colonne (es. `PTV( D95)` invece di `PTV(D95)`)
    - **Piano classificato come "Unknown"** per un nome che non contiene `ct`, `old`, `vnc` o `new`
    - **Una sola riga per paziente** invece di due (vecchio + nuovo)
    - **Valori non numerici** nelle colonne metriche (es. testo, spazi, `N/A` come stringa)
    """)

# ============================================================
# UPLOAD FILE
# ============================================================
uploaded_file = st.file_uploader("Carica file Excel o CSV", type=["xlsx", "csv"])

def load_any_file(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        try:
            sample = file.read(2048).decode("utf-8", errors="ignore")
            file.seek(0)
            sep = "," if sample.count(",") >= sample.count(";") else ";"
            if "\t" in sample: sep = "\t"
            try:
                return pd.read_csv(file, sep=sep, encoding="utf-8")
            except:
                file.seek(0)
                return pd.read_csv(file, sep=sep, encoding="ISO-8859-1")
        except Exception as e:
            st.error(f"Errore CSV: {e}")
            return None
    return pd.read_excel(file)

# ======== LETTURA ============
if uploaded_file:

    df = load_any_file(uploaded_file)
    if df is None:
        st.stop()

    df.columns = df.columns.str.strip()

    # ============================================================
    # CHECK MU
    # ============================================================
    has_MU = "MU" in df.columns
    if not has_MU:
        st.warning("⚠️ Nessuna colonna 'MU' trovata. L'analisi MU sarà esclusa.")

    # ============================================================
    # IDENTIFICAZIONE STRUTTURE
    # ============================================================
    structures = {}
    for col in df.columns:
        if "(" in col and ")" in col:
            struct = col.split("(")[0].strip()
            metric = col.split("(")[1].split(")")[0].strip()
            structures.setdefault(struct, {})[metric] = col

    st.write("Strutture trovate:", list(structures.keys()))

    # ============================================================
    # COLONNE ID E PLAN
    # ============================================================
    plan_cols = [c for c in df.columns if "plan" in c.lower()]
    col_plan = plan_cols[0] if plan_cols else "planID"

    id_cols = [c for c in df.columns if "id" in c.lower()]
    col_id = id_cols[0] if id_cols else "patientID"

    # ============================================================
    # CLASSIFICAZIONE PIANI (CT / VNC / OLD / NEW)
    # ============================================================
    def classify_plan(x):
        name = str(x).lower()
        if "vnc" in name or "new" in name:
            return "Nuovo"
        elif "ct" in name or "old" in name:
            return "Vecchio"
        else:
            return "Unknown"

    df["TipoPiano"] = df[col_plan].apply(classify_plan)

    # Avviso se ci sono piani Unknown
    unknown_plans = df[df["TipoPiano"] == "Unknown"][col_plan].unique()
    if len(unknown_plans) > 0:
        st.warning(
            f"⚠️ I seguenti piani non sono stati riconosciuti come 'Vecchio' o 'Nuovo' "
            f"e saranno esclusi dall'analisi: **{', '.join(map(str, unknown_plans))}**\n\n"
            f"Il nome del piano deve contenere `ct` o `old` (vecchio) oppure `vnc` o `new` (nuovo)."
        )

    # ============================================================
    # RISULTATI METRICHE STRUTTURE
    # ============================================================
    results = []

    for id_val in df[col_id].unique():

        temp = df[df[col_id] == id_val]

        for struct, metrics in structures.items():

            for met, col in metrics.items():

                rows_old = temp[temp["TipoPiano"] == "Vecchio"]
                rows_new = temp[temp["TipoPiano"] == "Nuovo"]

                v_old = rows_old[col].iloc[0] if not rows_old.empty else np.nan
                v_new = rows_new[col].iloc[0] if not rows_new.empty else np.nan

                diff_pct = ((v_new - v_old) / v_old * 100) if (not pd.isna(v_old) and v_old != 0) else np.nan
                winner = better_value(v_old, v_new, met)

                results.append({
                    "ID": id_val,
                    "Struttura": struct,
                    "Metrica": met,
                    "Valore Vecchio": v_old,
                    "Valore Nuovo": v_new,
                    "Δ %": diff_pct,
                    "Migliore": winner
                })

    results_df = pd.DataFrame(results)
    results_df["Struttura_upper"] = results_df["Struttura"].str.upper()

    # ============================================================
    # SIDEBAR FILTRI
    # ============================================================
    st.sidebar.header("🔍 Filtri")

    structs_sel_upper = [s.upper() for s in st.sidebar.multiselect(
        "Seleziona strutture",
        results_df["Struttura"].unique()
    )]

    metrics_sel = st.sidebar.multiselect(
        "Seleziona metriche",
        results_df["Metrica"].unique()
    )

    results_filtered = results_df.copy()

    if structs_sel_upper:
        results_filtered = results_filtered[results_filtered["Struttura_upper"].isin(structs_sel_upper)]

    if metrics_sel:
        results_filtered = results_filtered[results_filtered["Metrica"].isin(metrics_sel)]

    # ============================================================
    # PTV / OAR
    # ============================================================
    PTV_df = results_filtered[results_filtered["Struttura_upper"].str.contains("PTV")]
    OAR_df = results_filtered[~results_filtered["Struttura_upper"].str.contains("PTV")]

    st.subheader("📊 Risultati PTV")
    st.dataframe(PTV_df)

    st.subheader("🫁 Risultati OAR")
    st.dataframe(OAR_df)

    # ============================================================
    # STATISTICHE VALORI
    # ============================================================
    def summary_values(df_group):
        return df_group.groupby(["Struttura", "Metrica"]).agg(
            Media_Vecchio=('Valore Vecchio', 'mean'),
            DevStd_Vecchio=('Valore Vecchio', 'std'),
            Media_Nuovo=('Valore Nuovo', 'mean'),
            DevStd_Nuovo=('Valore Nuovo', 'std')
        ).reset_index()

    PTV_stats = summary_values(PTV_df)
    OAR_stats = summary_values(OAR_df)

    st.subheader("📈 Statistiche VALORI PTV")
    st.dataframe(PTV_stats)

    st.subheader("📈 Statistiche VALORI OAR")
    st.dataframe(OAR_stats)

    # ============================================================
    # WILCOXON
    # ============================================================
    wilcox = []

    for struct in results_filtered["Struttura"].unique():
        for met in results_filtered["Metrica"].unique():

            vals = results_filtered[
                (results_filtered["Struttura"]==struct) &
                (results_filtered["Metrica"]==met)
            ]

            if len(vals)<2:
                continue

            try:
                stat,p = wilcoxon(vals["Valore Vecchio"], vals["Valore Nuovo"])
            except:
                stat,p = None,None

            wilcox.append([struct, met, stat, p])

    wilcox_df = pd.DataFrame(
        wilcox,
        columns=["Struttura","Metrica","Statistic","p-value"]
    )

    wilcox_df["Significativo"] = wilcox_df["p-value"] < 0.05

    st.subheader("📊 Risultati Wilcoxon")
    st.dataframe(wilcox_df)

    # ============================================================
    # HEATMAP
    # ============================================================
    st.subheader("🔥 Heatmap per ogni struttura")

    for struct in results_filtered["Struttura"].unique():

        df_struct = results_filtered[
            results_filtered["Struttura"]==struct
        ]

        heatmap_data = df_struct.pivot_table(
            index="ID",
            columns="Metrica",
            values="Δ %"
        )

        if heatmap_data.empty or heatmap_data.isna().all().all():
            st.info(f"Nessun dato per la struttura {struct}")
            continue

        fig,ax = plt.subplots(
            figsize=(max(6,len(heatmap_data.columns)*1.5),
                     max(3,len(heatmap_data.index)*1.2))
        )

        sns.heatmap(
            heatmap_data,
            cmap="coolwarm",
            center=0,
            annot=True,
            fmt=".1f",
            linewidths=0.5,
            cbar_kws={"label":"Δ % (Nuovo vs Vecchio)"}
        )

        plt.xticks(rotation=45, ha='right')
        plt.title(f"Heatmap Δ% – {struct}")

        st.pyplot(fig)

    # ============================================================
    # DOWNLOAD EXCEL
    # ============================================================
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:

        PTV_df.to_excel(writer, "PTV", index=False)
        OAR_df.to_excel(writer, "OAR", index=False)
        wilcox_df.to_excel(writer, "Wilcoxon", index=False)

        PTV_stats.to_excel(writer, "PTV_stats", index=False)
        OAR_stats.to_excel(writer, "OAR_stats", index=False)

        for ws in writer.book.worksheets:
            ws.sheet_state = "visible"

    output.seek(0)

    st.download_button(
        "⬇️ Scarica Excel completo",
        output,
        file_name="risultati_analisi.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    # ============================================================
    # RISULTATO FINALE
    # ============================================================
    st.subheader("🏁 RISULTATO FINALE")

    summary = results_filtered["Migliore"].value_counts()
    st.write(summary)

    if summary.get("Nuovo",0) > summary.get("Vecchio",0):
        st.success("🎉 Il modello RapidPlan NUOVO è complessivamente migliore!")
    else:
        st.error("⚠️ Il modello RapidPlan VECCHIO sembra migliore su queste metriche.")
