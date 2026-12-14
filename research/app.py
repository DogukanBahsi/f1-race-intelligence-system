"""
PIT WALL // RESEARCH — TÜBİTAK 2209-A araştırma panosu (İP5).
    streamlit run research/app.py
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parent / "output"
RED, RED2, RED3, INK, MUTED, LINE = "#FF1E1E", "#FF5A5A", "#8B0000", "#F4F4F6", "#8A8A96", "#24242C"
SEQ = [RED, "#F4F4F6", "#FF8A8A", "#6B6B76", RED3, "#C9C9D1"]
FEAT = {"F1": "Start farkı", "F2": "Sıralama temposu", "F3": "Sağlam tutarlılık", "F4": "Sektör tutarlılığı",
        "F5": "Degradasyon hızı", "F6": "Pit kaybı", "F6_missing": "Pit kaybı eksik", "F7": "Pit sayısı",
        "F8": "Start performansı", "F9": "Trafik oranı", "F10": "Sert lastik oranı", "F11": "Temiz tempo"}
CLF = {"lr": "Lojistik regresyon", "dt": "Karar ağacı", "knn": "k-en yakın komşu", "rf": "Random Forest"}
SET_ORDER = ["B0", "B1", "M1", "M2-", "M2", "M3"]

st.set_page_config(page_title="Pit Wall · Research", page_icon="🏁", layout="wide",
                   initial_sidebar_state="expanded")

# ───────────────────────────── stil ─────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
.stApp {{
  background:
    radial-gradient(1200px 600px at 85% -10%, rgba(255,30,30,.16), transparent 60%),
    radial-gradient(900px 500px at -10% 110%, rgba(255,30,30,.08), transparent 60%),
    #07070A;
  color: {INK};
}}
#MainMenu, footer, header [data-testid="stToolbar"] {{ visibility: hidden; }}
[data-testid="stHeader"] {{ background: transparent; }}
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #0C0C11 0%, #09090C 100%);
  border-right: 1px solid {LINE};
}}
section[data-testid="stSidebar"] * {{ color: {INK}; }}
.block-container {{ padding-top: 1.6rem; max-width: 1480px; }}
h1, h2, h3, h4 {{ letter-spacing: -.02em; color: {INK}; }}
.mono {{ font-family: 'JetBrains Mono', monospace; }}
.brand {{ font-family: 'JetBrains Mono', monospace; font-weight: 600; font-size: .95rem; letter-spacing: .12em; }}
.brand b {{ color: {RED}; }}
.hero {{
  border: 1px solid {LINE}; border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
  background: linear-gradient(135deg, rgba(255,30,30,.10), rgba(255,255,255,.02) 45%, rgba(0,0,0,0));
  position: relative; overflow: hidden;
}}
.hero:after {{ content: ""; position: absolute; right: -40px; top: -40px; width: 220px; height: 220px;
  background: repeating-linear-gradient(45deg, rgba(255,255,255,.05) 0 10px, transparent 10px 20px);
  border-radius: 50%; }}
.eyebrow {{ font-family: 'JetBrains Mono', monospace; color: {RED}; font-size: .78rem; letter-spacing: .18em; }}
.hero h1 {{ font-size: 2.1rem; margin: .25rem 0 .35rem; font-weight: 800; }}
.hero p {{ color: {MUTED}; margin: 0; max-width: 860px; }}
.kpi {{ border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px; height: 100%;
  background: rgba(255,255,255,.025); backdrop-filter: blur(6px); transition: border-color .2s; }}
.kpi:hover {{ border-color: rgba(255,30,30,.55); box-shadow: 0 0 0 1px rgba(255,30,30,.15), 0 10px 30px rgba(255,30,30,.08); }}
.kpi .l {{ color: {MUTED}; font-size: .74rem; text-transform: uppercase; letter-spacing: .12em; }}
.kpi .v {{ font-family: 'JetBrains Mono', monospace; font-size: 1.75rem; font-weight: 600; margin-top: 6px; }}
.kpi .s {{ color: {MUTED}; font-size: .8rem; margin-top: 4px; }}
.kpi.hot .v {{ color: {RED}; text-shadow: 0 0 18px rgba(255,30,30,.35); }}
.card {{ border: 1px solid {LINE}; border-radius: 16px; padding: 18px 20px; background: rgba(255,255,255,.02); margin-bottom: 14px; }}
.card h4 {{ margin: 0 0 6px; }}
.tag {{ display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: .72rem; padding: 3px 9px;
  border-radius: 999px; border: 1px solid {LINE}; color: {MUTED}; margin-right: 6px; }}
.tag.red {{ color: #fff; background: {RED}; border-color: {RED}; }}
.tag.ok {{ color: #0B0B0F; background: {INK}; border-color: {INK}; }}
.warn {{ border: 1px solid rgba(255,30,30,.5); background: rgba(255,30,30,.08); border-radius: 12px; padding: 12px 16px; margin-bottom: 16px; }}
.sec {{ font-family: 'JetBrains Mono', monospace; font-size: .78rem; letter-spacing: .16em; color: {MUTED};
  border-bottom: 1px solid {LINE}; padding-bottom: 6px; margin: 22px 0 12px; }}
.sec b {{ color: {RED}; }}
div[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 12px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ background: rgba(255,255,255,.03); border: 1px solid {LINE}; border-radius: 10px; padding: 6px 14px; }}
.stTabs [aria-selected="true"] {{ border-color: {RED}; color: {RED}; }}
div[role="radiogroup"] label {{ padding: 6px 8px; border-radius: 8px; }}
div[role="radiogroup"] label:hover {{ background: rgba(255,30,30,.08); }}
.stSelectbox [data-baseweb="select"] > div {{ background: #111117; border-color: {LINE}; }}
.gtab {{ width: 100%; border-collapse: collapse; border: 1px solid {LINE}; border-radius: 12px; overflow: hidden; font-size: .88rem; }}
.gtab th {{ font-family: 'JetBrains Mono', monospace; font-size: .72rem; letter-spacing: .12em; color: {RED}; text-align: left;
  padding: 10px 14px; background: rgba(255,30,30,.06); border-bottom: 1px solid {LINE}; }}
.gtab td {{ padding: 10px 14px; border-bottom: 1px solid {LINE}; vertical-align: top; color: {INK}; line-height: 1.45; }}
.gtab td:first-child {{ font-weight: 600; white-space: nowrap; }}
.gtab td:nth-child(2) {{ color: #C9C9D1; }}
.gtab tr:last-child td {{ border-bottom: none; }}
</style>
""", unsafe_allow_html=True)


def layout(fig, h=360, legend=True):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", color=INK, size=12),
                      margin=dict(l=10, r=10, t=36, b=10), colorway=SEQ, showlegend=legend,
                      legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=INK)),
                      title_font=dict(color=INK, size=13),
                      hoverlabel=dict(bgcolor="#111117", bordercolor=RED, font_family="JetBrains Mono"))
    fig.update_xaxes(gridcolor="#1A1A21", zerolinecolor="#2A2A33")
    fig.update_yaxes(gridcolor="#1A1A21", zerolinecolor="#2A2A33")
    return fig


def kpi(label, value, sub="", hot=False):
    return f'<div class="kpi {"hot" if hot else ""}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def sec(t, n=""):
    st.markdown(f'<div class="sec"><b>{n}</b> {t}</div>', unsafe_allow_html=True)


def fmtp(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    return "< 0,001" if p < 0.001 else "= " + f"{p:.3f}".replace(".", ",")


def num(x, d=3, sign=False):
    if x is None:
        return "—"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",")


# ───────────────────────────── veri ─────────────────────────────
@st.cache_data(show_spinner=False)
def load():
    r = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(OUT / "predictions.csv")
    pairs = pd.read_csv(OUT / "pairs.csv")
    drivers = pd.read_csv(OUT / "drivers.csv")
    shp = pd.read_csv(OUT / "shap.csv") if (OUT / "shap.csv").exists() else pd.DataFrame()
    ex = json.loads((OUT / "extra.json").read_text(encoding="utf-8")) if (OUT / "extra.json").exists() else {}
    return r, pred, pairs, drivers, shp, ex


if not (OUT / "results.json").exists():
    st.markdown('<div class="hero"><div class="eyebrow">PIT WALL // RESEARCH</div><h1>Henüz sonuç yok</h1>'
                '<p>Önce veriyi indir ve analizi çalıştır:</p></div>', unsafe_allow_html=True)
    st.code("python -m research.fetch\npython -m research.run", language="bash")
    st.stop()

R, PRED, PAIRS, DRV, SHP, EXTRA = load()
META = R["meta"]
NAMES = META.get("race_names", {})
rn = lambda rid: NAMES.get(rid, rid)  # noqa: E731

# ───────────────────────────── kenar çubuğu ─────────────────────────────
with st.sidebar:
    st.markdown('<div class="brand">PIT<b>/</b>WALL <span style="color:#8A8A96">// RESEARCH</span></div>', unsafe_allow_html=True)
    st.caption("TÜBİTAK 2209-A · Takım arkadaşı karşılaştırması")
    mode = META["mode"]
    st.markdown(f'<span class="tag {"red" if mode == "legacy" else "ok"}">{"DEV · PROXY" if mode == "legacy" else "FASTF1 · " + str(META["season"])}</span>'
                f'<span class="tag">{META["n_races"]} yarış</span>', unsafe_allow_html=True)
    st.write("")
    page = st.radio("Bölüm", ["Genel Bakış", "Hipotezler", "Modeller", "Degradasyon & Matematik",
                              "Açıklanabilirlik", "Çift Gezgini", "Veri", "Ek Analizler"], label_visibility="collapsed")
    st.write("")
    clf = st.selectbox("Sınıflandırıcı", list(CLF), format_func=CLF.get, index=0)
    st.caption(f"Çalıştırma: {META['created']} · {META['runtime_s']} sn")

if META["mode"] == "legacy":
    st.markdown('<div class="warn"><b style="color:#FF1E1E">GELİŞTİRME MODU.</b> Bu sonuçlar ön çalışmanın 6 yarışından '
                'üretildi; resmî sonuç, grid ve sıralama turu verisi yok (yaklaşık değerler). F1/F2/F8 güvenilir değildir; '
                'bulgu olarak yorumlanmamalıdır. Gerçek analiz: <span class="mono">python -m research.fetch</span> → '
                '<span class="mono">python -m research.run</span></div>', unsafe_allow_html=True)

MT = pd.DataFrame(R["metrics"])
CMP = pd.DataFrame(R["comparisons"])
RB = pd.DataFrame(R["race_brier"])


def mrow(s, c):
    d = MT[(MT["set"] == s) & ((MT["clf"] == c) | (s == "B0"))]
    return d.iloc[0] if len(d) else None


def crow(a, b, c):
    d = CMP[(CMP["a"] == a) & (CMP["b"] == b) & (CMP["clf"] == c)]
    return d.iloc[0] if len(d) else None


# ───────────────────────────── sayfalar ─────────────────────────────
def page_overview():
    st.markdown('<div class="hero"><div class="eyebrow">F1 2025 · TEAMMATE HEAD-TO-HEAD</div>'
                '<h1>Yarış içi performans, yarış öncesi bilginin ötesinde ne anlatıyor?</h1>'
                '<p>Aynı aracı kullanan iki takım arkadaşından hangisinin önde bitireceği; yalnızca start ve sıralama '
                'bilgisiyle (M1) mi, yoksa yarış içi bileşenlerle (M2) mi daha iyi açıklanıyor?</p></div>', unsafe_allow_html=True)
    h1 = crow("M2", "M1", clf)
    cb = pd.DataFrame(R["class_balance"])
    deg = R["degradation"]
    cols = st.columns(6)
    vals = [
        kpi("Yarış", META["n_races"], "2025 sezonu"),
        kpi("Çift", META["n_valid"], f"{META['n_pairs'] - META['n_valid']} dışlandı"),
        kpi("Sınıf oranı", f"%{cb['share_y1'].mul(cb['n_pairs']).sum() / cb['n_pairs'].sum() * 100:.0f}".replace(".", ","), "y = 1 payı"),
        kpi("φ (s/tur)", num(deg["phi"]["phi"], 4), f"GA [{num(deg['phi_ci'][0], 3)}; {num(deg['phi_ci'][1], 3)}]"),
        kpi("H1 · ΔBrier", num(h1["mean_diff"], 4, True) if h1 is not None else "—",
            f"Wilcoxon p {fmtp(h1['wilcoxon_p']) if h1 is not None else '—'}", hot=True),
        kpi("H2 · Wald p", fmtp(deg["h2"]["wald_p"]).lstrip("= "), f"{deg['h2']['n_clusters']} küme"),
    ]
    for c, v in zip(cols, vals):
        c.markdown(v, unsafe_allow_html=True)

    sec("MODEL HİYERARŞİSİ — BRIER (düşük daha iyi)", "01")
    a, b = st.columns([1.15, 1])
    d = MT[(MT["clf"] == clf) | (MT["set"] == "B0")].copy()
    d["order"] = d["set"].map({s: i for i, s in enumerate(SET_ORDER)})
    d = d.sort_values("order")
    fig = go.Figure(go.Bar(x=d["set"], y=d["brier"], marker_color=[RED if s == "M2" else ("#3A3A44" if s == "B0" else "#C9C9D1") for s in d["set"]],
                           text=[num(v, 3) for v in d["brier"]], textposition="outside"))
    fig.add_hline(y=0.25, line_dash="dot", line_color=MUTED, annotation_text="şans (0,25)", annotation_font_color=MUTED)
    pr = RB[(RB["clf"] == clf) & (RB["set"].isin(["M1", "M2"]))].pivot(index="race", columns="set", values="brier").dropna()
    a.plotly_chart(layout(fig, max(380, 24 * len(pr) + 80), False), use_container_width=True, theme=None)
    if not pr.empty:
        pr["diff"] = pr["M2"] - pr["M1"]
        pr = pr.sort_values("diff")
        fig = go.Figure(go.Bar(y=[rn(i) for i in pr.index], x=pr["diff"], orientation="h",
                               marker_color=[RED if v < 0 else "#55555F" for v in pr["diff"]]))
        fig.update_layout(title=dict(text="Yarış bazında Brier(M2) − Brier(M1)  ·  kırmızı: M2 daha iyi", font=dict(size=13)))
        layout(fig, max(380, 24 * len(pr) + 80), False)
        fig.update_yaxes(dtick=1, tickfont=dict(size=11))
        b.plotly_chart(fig, use_container_width=True, theme=None)

    sec("ÖZET", "02")
    m1, m2, m3 = mrow("M1", clf), mrow("M2", clf), mrow("M3", clf)
    c1, c2, c3 = st.columns(3)
    for col, name, r, note in ((c1, "M1 · yarış öncesi", m1, "F1–F2"), (c2, "M2 · ana model", m2, "M1 + F3–F10"),
                               (c3, "M3 · üst referans", m3, "M2 + tempo (bulgu değil)")):
        if r is None:
            continue
        col.markdown(f'<div class="card"><h4>{name}</h4><span class="tag">{note}</span><br><br>'
                     f'<span class="mono">Brier {num(r.brier)} · AUC {num(r.auc)} · Dengeli doğ. {num(r.bal_acc)} · Makro F1 {num(r.macro_f1)}</span></div>',
                     unsafe_allow_html=True)


def page_hypotheses():
    st.markdown('<div class="hero"><div class="eyebrow">HYPOTHESES</div><h1>H1 · H2 · H3</h1>'
                '<p>Tüm testlerde α = 0,05. H1 ana karşılaştırması M2–M1; M2–B1 ek analiz. H3 keşifseldir.</p></div>', unsafe_allow_html=True)
    h1 = crow("M2", "M1", clf)
    if h1 is not None:
        sig = h1["wilcoxon_p"] < 0.05 and h1["mean_diff"] < 0
        st.markdown(f'<div class="card"><h4>H1 — Yarış içi bileşenler M1\'in ötesinde açıklayıcı mı? '
                    f'<span class="tag {"red" if sig else ""}">{"DESTEKLENDİ" if sig else "DESTEKLENMEDİ"}</span></h4>'
                    f'<span class="mono">Δ Brier (M2 − M1) = {num(h1.mean_diff, 4, True)} · yarış medyanı {num(h1.median_race_diff, 4, True)}<br>'
                    f'Wilcoxon p {fmtp(h1.wilcoxon_p)} (Holm {fmtp(h1.wilcoxon_p_holm)}) · rank-biserial r = {num(h1.rank_biserial, 2, True)}<br>'
                    f'%95 GA yarış kümeli [{num(h1.ci_race[0], 4, True)}; {num(h1.ci_race[1], 4, True)}] · '
                    f'pilot çifti kümeli [{num(h1.ci_pair[0], 4, True)}; {num(h1.ci_pair[1], 4, True)}]<br>'
                    f'McNemar (ikincil, kesin): b = {h1.mcnemar_b}, c = {h1.mcnemar_c}, p {fmtp(h1.mcnemar_p)}</span></div>',
                    unsafe_allow_html=True)
    sec(f"KARŞILAŞTIRMALAR · {CLF[clf]}", "01")
    t = CMP[CMP["clf"] == clf][["a", "b", "mean_diff", "median_race_diff", "wilcoxon_p", "wilcoxon_p_holm", "rank_biserial", "ci_race", "ci_pair", "mcnemar_p"]].copy()
    t["ci_race"] = t["ci_race"].apply(lambda v: f"[{v[0]:+.4f}, {v[1]:+.4f}]")
    t["ci_pair"] = t["ci_pair"].apply(lambda v: f"[{v[0]:+.4f}, {v[1]:+.4f}]")
    t.insert(0, "karşılaştırma", t["a"] + " vs " + t["b"])
    st.dataframe(t.drop(columns=["a", "b"]).round(4), use_container_width=True, hide_index=True)

    h2 = R["degradation"]["h2"]
    sig2 = (h2["wald_p"] or 1) < 0.05
    a, b = st.columns([1, 1.1])
    a.markdown(f'<div class="card"><h4>H2 — Degradasyon hızı bileşene göre farklılaşıyor mu? '
               f'<span class="tag {"red" if sig2 else ""}">{"DESTEKLENDİ" if sig2 else "DESTEKLENMEDİ"}</span></h4>'
               f'<span class="mono">Wald χ² = {num(h2["wald_stat"], 2)} · p {fmtp(h2["wald_p"])}<br>'
               f'{h2["n_laps"]} tur · {h2["n_clusters"]} pilot-yarış kümesi · pist sıcaklığı: {"var" if h2["used_track_temp"] else "yok"}<br>'
               f'φ = {num(R["degradation"]["phi"]["phi"], 4)} s/tur ile düzeltilmiş</span></div>', unsafe_allow_html=True)
    sl = pd.Series(h2["slopes"]).reindex(["SOFT", "MEDIUM", "HARD"]).dropna()
    fig = go.Figure(go.Bar(x=sl.index, y=sl.values, marker_color=[RED, "#C9C9D1", "#55555F"][:len(sl)],
                           text=[num(v, 4) for v in sl.values], textposition="outside"))
    fig.update_layout(title=dict(text="Bileşene göre degradasyon eğimi (s/tur)", font=dict(size=13)))
    b.plotly_chart(layout(fig, 300, False), use_container_width=True, theme=None)

    sh = R.get("shap", {})
    if sh:
        cols = st.columns(len(sh))
        for c, (k, v) in zip(cols, sh.items()):
            c.markdown(f'<div class="card"><h4>H3 — SHAP sıralama tutarlılığı · {CLF.get(k, k)}</h4>'
                       f'<span class="tag">keşifsel</span><br><br><span class="mono">Kendall W = {num(v["kendall_w"], 3)} · '
                       f'permütasyon p {fmtp(v["perm_p"])}</span></div>', unsafe_allow_html=True)


def page_models():
    st.markdown('<div class="hero"><div class="eyebrow">MODELS · NESTED RACE CV</div><h1>Modeller ve doğrulama</h1>'
                '<p>Dış döngü: her katta bir yarış test. İç döngü: eğitim yarışları içinde yarış bazlı ızgara araması (Brier). '
                'Eğitimde çiftler iki yönüyle; testte simetrikleştirilmiş olasılık.</p></div>', unsafe_allow_html=True)
    t = MT.copy()
    t["model"] = t["set"] + " · " + t["clf"].map(lambda c: CLF.get(c, "sabit 0,5"))
    show = t[["model", "brier", "logloss", "auc", "bal_acc", "macro_f1", "recall_0", "recall_1", "mean_asym"]].round(4)
    st.dataframe(show.sort_values("brier"), use_container_width=True, hide_index=True,
                 column_config={"mean_asym": st.column_config.NumberColumn("ort. simetri hatası", format="%.4f")})
    sec("BRIER ISI HARİTASI", "01")
    hm = MT[MT["set"] != "B0"].pivot(index="clf", columns="set", values="brier").reindex(columns=[s for s in SET_ORDER if s != "B0"])
    fig = px.imshow(hm.rename(index=CLF), text_auto=".3f", color_continuous_scale=[[0, RED], [0.5, "#3A0A0A"], [1, "#111117"]], aspect="auto")
    st.plotly_chart(layout(fig, 280, False), use_container_width=True, theme=None)
    a, b = st.columns(2)
    with a:
        sec("KARMAŞIKLIK MATRİSİ", "02")
        s = st.selectbox("Girdi kümesi", [x for x in SET_ORDER if x != "B0"], index=3)
        cm = R["confusion"].get(f"{s}|{clf}")
        if cm:
            fig = px.imshow(np.array(cm), x=["tahmin 0", "tahmin 1"], y=["gerçek 0", "gerçek 1"], text_auto=True,
                            color_continuous_scale=[[0, "#111117"], [1, RED]])
            st.plotly_chart(layout(fig, 300, False), use_container_width=True, theme=None)
    with b:
        sec("PCA / LDA EK DENEYİ (M2, LR)", "03")
        pl = R.get("pca_lda", {})
        fig = go.Figure(go.Bar(x=["Tam M2", "PCA (3)", "LDA (1)"], y=[pl.get("full"), pl.get("pca3"), pl.get("lda1")],
                               marker_color=[RED, "#C9C9D1", "#55555F"]))
        fig.update_layout(title=dict(text="Brier · ana karşılaştırmaya girmez", font=dict(size=13)))
        st.plotly_chart(layout(fig, 300, False), use_container_width=True, theme=None)
    if R.get("pilot_cv"):
        sec("PİLOT BAZLI EK DOĞRULAMA (görülmemiş pilotlara genelleme)", "04")
        st.dataframe(pd.DataFrame(R["pilot_cv"])[["set", "clf", "brier", "auc", "bal_acc", "macro_f1"]].round(4),
                     use_container_width=True, hide_index=True)
    sec("SEÇİLEN HİPERPARAMETRELER (dış katlar)", "05")
    bp = pd.DataFrame(R["best_params"])
    st.dataframe(bp[bp["clf"] == clf].drop(columns="clf").fillna("—"), use_container_width=True, hide_index=True, height=240)


def page_math():
    deg, m = R["degradation"], R["math"]
    st.markdown('<div class="hero"><div class="eyebrow">DEGRADATION · LINEAR ALGEBRA</div><h1>Degradasyon ve matematiksel yöntemler</h1>'
                '<p>φ: tur numarasına bağlı toplam hızlanma (yakıt + pist gelişimi). Cholesky ve QR, κ(XᵀX) = κ(X)², '
                'Ridge-SVD, sıfırdan gradyan inişi, PCA ve LDA.</p></div>', unsafe_allow_html=True)
    c = st.columns(4)
    c[0].markdown(kpi("φ (s/tur)", num(deg["phi"]["phi"], 4), f"yöntem: {deg['phi']['method']} · κ {num(deg['phi']['kappa'], 1)}", True), unsafe_allow_html=True)
    c[1].markdown(kpi("φ %95 GA", f"{num(deg['phi_ci'][0], 3)}–{num(deg['phi_ci'][1], 3)}", "yarış kümeli bootstrap"), unsafe_allow_html=True)
    c[2].markdown(kpi("GD − sklearn", f"{m['gd']['max_abs_diff']:.1e}", f"{m['gd']['iterations']} iterasyon"), unsafe_allow_html=True)
    c[3].markdown(kpi("Ridge-SVD − sklearn", f"{m['ridge']['max_diff_vs_sklearn']:.1e}", "λ = 10"), unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        sec("φ BOOTSTRAP DAĞILIMI", "01")
        fig = go.Figure(go.Histogram(x=deg["phi_boot"], marker_color=RED, opacity=.85, nbinsx=40))
        fig.add_vline(x=deg["phi"]["phi"], line_color=INK, line_dash="dash")
        st.plotly_chart(layout(fig, 300, False), use_container_width=True, theme=None)
    with b:
        sec("DÜZELTMESİZ EĞİMLER (ön bulgu)", "02")
        ns = pd.DataFrame(deg["naive_slopes"])
        if not ns.empty:
            ns["yarış"] = ns["race"].map(rn)
            fig = px.scatter(ns, x="yarış", y="slope", color="compound", size="n",
                             color_discrete_map={"SOFT": RED, "MEDIUM": "#C9C9D1", "HARD": "#6B6B76"})
            fig.add_hline(y=0, line_color=MUTED, line_dash="dot")
            st.plotly_chart(layout(fig, 300), use_container_width=True, theme=None)
    sec("KOŞUL SAYISI · CHOLESKY vs QR (tasarım [1, TyreLife, LapNumber])", "03")
    dg = pd.DataFrame(deg["diagnostics"])
    dg["yarış"] = dg["race"].map(rn)
    a, b = st.columns([1.2, 1])
    fig = go.Figure()
    fig.add_bar(x=dg["yarış"], y=dg["kappa_XtX"], name="κ(XᵀX)", marker_color=RED)
    fig.add_scatter(x=dg["yarış"], y=dg["kappa_X_sq"], name="κ(X)²", mode="markers", marker=dict(color=INK, size=11, symbol="diamond"))
    fig.update_yaxes(type="log")
    a.plotly_chart(layout(fig, 320), use_container_width=True, theme=None)
    b.dataframe(dg[["yarış", "corr_within_min", "corr_pooled", "vif", "kappa_X", "kappa_XtX", "coef_diff", "kappa_X_scaled"]].round(4),
                use_container_width=True, hide_index=True, height=320)
    a, b = st.columns(2)
    with a:
        sec("β̂₁ DUYARLILIĞI (φ güven aralığı boyunca)", "04")
        bs = pd.DataFrame(deg["beta_sensitivity"])
        fig = go.Figure()
        for c_, col in (("SOFT", RED), ("MEDIUM", "#C9C9D1"), ("HARD", "#6B6B76")):
            if f"slope_{c_}" in bs:
                fig.add_scatter(x=bs["phi"], y=bs[f"slope_{c_}"], name=c_, mode="lines+markers", line=dict(color=col))
        st.plotly_chart(layout(fig, 300), use_container_width=True, theme=None)
    with b:
        sec("RIDGE BÜZÜLMESİ  s²/(s²+λ)", "05")
        fig = go.Figure(go.Bar(x=[f"s{i + 1}" for i in range(len(m["ridge"]["shrink"]))], y=m["ridge"]["shrink"], marker_color=RED))
        st.plotly_chart(layout(fig, 300, False), use_container_width=True, theme=None)
    a, b = st.columns(2)
    with a:
        sec("GRADYAN İNİŞİ · KAYIP", "06")
        fig = go.Figure(go.Scatter(y=m["gd"]["loss_history"], mode="lines", line=dict(color=RED, width=2)))
        fig.update_xaxes(title="iterasyon / 50")
        st.plotly_chart(layout(fig, 280, False), use_container_width=True, theme=None)
    with b:
        sec("KATSAYILAR · GD vs SCIKIT-LEARN", "07")
        f = m.get("features_used", [])
        fig = go.Figure()
        fig.add_bar(x=[FEAT.get(x, x) for x in f], y=m["gd"]["w_gd"][:len(f)] if len(m["gd"]["w_gd"]) == len(f) else m["gd"]["w_gd"], name="GD", marker_color=RED)
        fig.add_scatter(x=[FEAT.get(x, x) for x in f], y=m["gd"]["w_sklearn"][:len(f)] if len(m["gd"]["w_sklearn"]) == len(f) else m["gd"]["w_sklearn"], name="sklearn", mode="markers", marker=dict(color=INK, size=10))
        st.plotly_chart(layout(fig, 280), use_container_width=True, theme=None)
    sec("PCA · ÖZDEĞER AYRIŞIMI vs SVD  (λᵢ = sᵢ²/(n−1))", "08")
    p = m["pca"]
    fig = go.Figure()
    fig.add_bar(x=[f"PC{i + 1}" for i in range(len(p["eig"]))], y=p["eig"], name="özdeğer", marker_color=RED)
    fig.add_scatter(x=[f"PC{i + 1}" for i in range(len(p["svd"]))], y=p["svd"], name="s²/(n−1)", mode="markers", marker=dict(color=INK, size=10))
    st.plotly_chart(layout(fig, 280), use_container_width=True, theme=None)
    st.caption(f"Maks. fark {p['max_eig_diff']:.1e} · LDA ekseni ile scikit-learn arasındaki |cos| = {m['lda']['cos_with_sklearn']:.6f}")


def page_explain():
    st.markdown('<div class="hero"><div class="eyebrow">EXPLAINABILITY · EXPLORATORY</div><h1>Açıklanabilirlik</h1>'
                '<p>SHAP değerleri her dış katta eğitim verisiyle kurulan M2 modeli üzerinden test yarışı için hesaplanır. '
                'Ana sıralama tüm test gözlemleri birleştirilerek elde edilir; yarışlar arası uyum Kendall W ile ölçülür.</p></div>', unsafe_allow_html=True)
    sh = R.get("shap", {})
    if clf not in sh:
        st.info("SHAP yalnızca lojistik regresyon ve Random Forest için hesaplanır. Kenar çubuğundan birini seç.")
    else:
        v = sh[clf]
        s = pd.Series(v["pooled"]).sort_values()
        a, b = st.columns([1, 1.2])
        fig = go.Figure(go.Bar(y=[FEAT.get(i, i) for i in s.index], x=s.values, orientation="h",
                               marker=dict(color=s.values, colorscale=[[0, "#3A0A0A"], [1, RED]])))
        fig.update_layout(title=dict(text=f"ortalama |SHAP| · Kendall W = {num(v['kendall_w'])} · p {fmtp(v['perm_p'])}", font=dict(size=13)))
        a.plotly_chart(layout(fig, 420, False), use_container_width=True, theme=None)
        rk = pd.DataFrame(v["per_race_rank"]).T
        if not rk.empty:
            rk.index = [rn(i) for i in rk.index]
            fig = px.imshow(rk.rename(columns=FEAT), text_auto=True, color_continuous_scale=[[0, RED], [1, "#111117"]], aspect="auto")
            fig.update_layout(title=dict(text="Yarış bazında önem sırası (1 = en önemli)", font=dict(size=13)))
            b.plotly_chart(layout(fig, 420, False), use_container_width=True, theme=None)
    km = R.get("kmeans", {})
    if km:
        sec(f"K-MEANS PROFİLLERİ · k = {km['best_k']} (silhouette)", "02")
        a, b = st.columns([1, 1.4])
        sil = pd.Series(km["silhouette"])
        fig = go.Figure(go.Scatter(x=sil.index.astype(int), y=sil.values, mode="lines+markers", line=dict(color=RED)))
        a.plotly_chart(layout(fig, 300, False), use_container_width=True, theme=None)
        cen = pd.DataFrame(km["centers"]).T
        cen.index = [f"küme {i}" for i in cen.index]
        fig = px.imshow(cen.rename(columns=FEAT), text_auto=".2f", color_continuous_scale=[[0, "#111117"], [0.5, "#3A3A44"], [1, RED]], aspect="auto")
        b.plotly_chart(layout(fig, 300, False), use_container_width=True, theme=None)


def page_pairs():
    st.markdown('<div class="hero"><div class="eyebrow">PAIR EXPLORER</div><h1>Çift gezgini</h1>'
                '<p>Her yarışta takım arkadaşı çiftleri, gerçek sonuç ve modellerin simetrik olasılıkları. '
                'Kırmızı satırlar M2\'nin yanlış sınıflandırdığı çiftlerdir.</p></div>', unsafe_allow_html=True)
    races = sorted(PRED["race"].unique())
    race = st.selectbox("Yarış", races, format_func=rn)
    p = PRED[(PRED["race"] == race) & ((PRED["clf"] == clf) | (PRED["set"] == "B0"))]
    w = p.pivot_table(index=["team", "A", "B", "y"], columns="set", values="p_sym").reset_index()
    w["önde bitiren"] = np.where(w["y"] == 1, w["A"], w["B"])
    w["M2 doğru"] = (w.get("M2", 0.5) >= 0.5).astype(int) == w["y"]
    showc = ["team", "A", "B", "önde bitiren"] + [s for s in SET_ORDER if s in w and s != "B0"] + ["M2 doğru"]

    def hl(r):
        return ["background-color: rgba(255,30,30,.18)" if not r["M2 doğru"] else "" for _ in r]
    st.dataframe(w[showc].style.apply(hl, axis=1).format({s: "{:.2f}" for s in SET_ORDER if s in w}),
                 use_container_width=True, hide_index=True)
    sec("ÇİFTİN ÖZELLİK FARKLARI (A − B)", "01")
    pp = PAIRS[(PAIRS["race"] == race) & (~PAIRS["excluded"].astype(bool))]
    nx = int(PAIRS[(PAIRS["race"] == race)]["excluded"].astype(bool).sum())
    if nx:
        st.caption(f"Bu yarışta {nx} çift, pilotlardan biri klasmana girmediği için analiz dışında.")
    team = st.selectbox("Takım", pp["team"].tolist())
    r = pp[pp["team"] == team].iloc[0]
    fs = [f for f in FEAT if f in r.index and f != "F6_missing"]
    vals = [float(r[f]) if pd.notna(r[f]) else 0.0 for f in fs]
    fig = go.Figure(go.Bar(x=[FEAT[f] for f in fs], y=vals, marker_color=[RED if v > 0 else "#55555F" for v in vals]))
    fig.update_layout(title=dict(text=f"A = {r['A']}  ·  B = {r['B']}  ·  önde bitiren: {r['A'] if r['y'] == 1 else r['B']}", font=dict(size=13)))
    st.plotly_chart(layout(fig, 340, False), use_container_width=True, theme=None)
    if not SHP.empty:
        sec("BU ÇİFTİN TAHMİNİNİ NE BELİRLEDİ? · SHAP (M2)", "02")
        c2 = clf if clf in ("lr", "rf") else "rf"
        sr = SHP[(SHP["race"] == race) & (SHP["pair"] == r["pair"]) & (SHP["clf"] == c2)]
        if sr.empty:
            st.info("Bu çift için SHAP değeri yok.")
        else:
            v = sr.iloc[0][[f for f in FEAT if f in sr.columns]].astype(float).sort_values(key=np.abs)
            fig = go.Figure(go.Bar(y=[FEAT.get(i, i) for i in v.index], x=v.values, orientation="h",
                                   marker_color=[RED if x > 0 else "#8A8A96" for x in v.values]))
            fig.update_layout(title=dict(text=f"{CLF[c2]} · kırmızı: A'nın önde bitirmesi yönünde, gri: B yönünde", font=dict(size=13)))
            st.plotly_chart(layout(fig, 380, False), use_container_width=True, theme=None)
            if clf not in ("lr", "rf"):
                st.caption("SHAP yalnızca lojistik regresyon ve Random Forest için hesaplandı; Random Forest gösteriliyor.")


def page_extra():
    st.markdown('<div class="hero"><div class="eyebrow">EXTENDED ANALYSES</div><h1>Ek analizler</h1>'
                '<p>Önerideki ek maddeler: tüm metrikler için yarış kümeli güven aralıkları, kat bazında karmaşıklık matrisleri, '
                'bileşen ablasyonu, güç analizi ve dışlanan çiftlerin gerekçeleri.</p></div>', unsafe_allow_html=True)
    if not EXTRA:
        st.info("Bu sayfa için önce şu komutu çalıştır:")
        st.code("python -m research.extra", language="bash")
        return
    sec(f"METRİKLER VE %95 GÜVEN ARALIKLARI · {CLF[clf]} (yarış kümeli bootstrap, {EXTRA['n_boot']} tekrar)", "01")
    ci = pd.DataFrame(EXTRA["metric_ci"])
    ci = ci[(ci["clf"] == clf) | (ci["set"] == "B0")].copy()
    ci["order"] = ci["set"].map({s_: i for i, s_ in enumerate(SET_ORDER)})
    ci = ci.sort_values("order")
    fmt = lambda v, c: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f} [{c[0]:.3f}; {c[1]:.3f}]"  # noqa: E731
    tab = pd.DataFrame({"model": ci["set"], **{lab: [fmt(v, c) for v, c in zip(ci[m], ci[m + "_ci"])]
                        for m, lab in (("brier", "Brier"), ("auc", "AUC"), ("bal_acc", "Dengeli doğ."),
                                       ("macro_f1", "Makro F1"), ("logloss", "Log-kayıp"))}})
    st.dataframe(tab, use_container_width=True, hide_index=True)
    st.caption("Önerideki hedef (İP3): M2 için makro F1 ≥ 0,75 ve ROC AUC ≥ 0,80.")
    a, b = st.columns(2)
    with a:
        sec("BİLEŞEN ABLASYONU · M2'den çıkarınca Brier değişimi", "02")
        ab = pd.DataFrame(EXTRA.get("ablation", []))
        if ab.empty:
            st.info("Ablasyon çalıştırılmadı.")
        else:
            c2 = clf if clf in ab["clf"].unique() else ab["clf"].iloc[0]
            d = ab[(ab["clf"] == c2) & (ab["variant"] != "M2")].copy()
            d["f"] = d["variant"].str.split(" − ").str[1]
            d = d.sort_values("diff_vs_m2")
            hp = d["wilcoxon_p_holm"] if "wilcoxon_p_holm" in d else d["wilcoxon_p"]
            labels = [FEAT.get(x, x) + (f"  ·  Holm p {h:.3f}".replace(".", ",") if h < 0.2 else "")
                      for x, h in zip(d["f"], hp)]
            fig = go.Figure(go.Bar(y=labels, x=d["diff_vs_m2"], orientation="h",
                                   marker_color=[RED if v > 0 else "#55555F" for v in d["diff_vs_m2"]],
                                   customdata=np.stack([d["wilcoxon_p"], hp], axis=1),
                                   hovertemplate="%{y}: %{x:+.4f} · Wilcoxon p = %{customdata[0]:.3f} · Holm = %{customdata[1]:.3f}<extra></extra>"))
            fig.add_vline(x=0, line_color=MUTED)
            lo, hi = float(min(0, d["diff_vs_m2"].min())), float(max(0, d["diff_vs_m2"].max()))
            fig.update_xaxes(range=[lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)])
            fig.update_layout(title=dict(text=f"{CLF.get(c2, c2)} · kırmızı: çıkarınca model kötüleşiyor (bileşen katkılı)", font=dict(size=13)))
            st.plotly_chart(layout(fig, 400, False), use_container_width=True, theme=None)
    with b:
        sec("GÜÇ ANALİZİ · H1 için gereken yarış sayısı", "03")
        pw = EXTRA.get("power", {})
        fig = go.Figure()
        for c2, col in (("lr", "#C9C9D1"), ("rf", RED)):
            if c2 in pw:
                cv = pd.DataFrame(pw[c2]["curve"])
                fig.add_scatter(x=cv["n_races"], y=cv["power"], mode="lines+markers", name=CLF[c2], line=dict(color=col))
        fig.add_hline(y=0.8, line_dash="dot", line_color=MUTED, annotation_text="%80 güç", annotation_font_color=MUTED)
        fig.add_vline(x=24, line_dash="dot", line_color=MUTED, annotation_text="1 sezon", annotation_font_color=MUTED)
        fig.update_xaxes(title="yarış sayısı"); fig.update_yaxes(title="güç", range=[0, 1])
        st.plotly_chart(layout(fig, 400), use_container_width=True, theme=None)
        for c2 in ("lr", "rf"):
            if c2 in pw:
                n80 = pw[c2]["races_for_80"]
                st.caption(f"{CLF[c2]}: gözlenen yarış medyanı {pw[c2]['observed_median']:+.4f} · "
                           + (f"%80 güç için ≈ {n80} yarış (≈ {pw[c2]['seasons_for_80']} sezon)".replace(".", ",") if n80 else "denenen aralıkta (240 yarışa kadar) %80 güce ulaşılamıyor"))
    sec("KAT BAZINDA KARMAŞIKLIK MATRİSİ", "04")
    fc = pd.DataFrame(EXTRA["fold_confusion"])
    a, b = st.columns([1, 2])
    race = a.selectbox("Test yarışı", sorted(fc["race"].unique()), format_func=rn)
    s_ = a.selectbox("Model kümesi", [x for x in SET_ORDER if x != "B0"], index=3, key="fc_set")
    row = fc[(fc["race"] == race) & (fc["set"] == s_) & (fc["clf"] == clf)]
    if len(row):
        r_ = row.iloc[0]
        fig = px.imshow(np.array([[r_.tn, r_.fp], [r_.fn, r_.tp]]), x=["tahmin 0", "tahmin 1"], y=["gerçek 0", "gerçek 1"],
                        text_auto=True, color_continuous_scale=[[0, "#111117"], [1, RED]])
        b.plotly_chart(layout(fig, 300, False), use_container_width=True, theme=None)
    ex = EXTRA.get("exclusion_reasons", {})
    sec(f"DIŞLANAN ÇİFTLER · {ex.get('n_excluded', 0)} çift", "05")
    if ex.get("available"):
        a, b = st.columns([1, 2])
        a.dataframe(pd.Series(ex["by_reason"], name="pilot").rename_axis("gerekçe"), use_container_width=True)
        rows = pd.DataFrame(ex["rows"])
        if not rows.empty:
            rows["yarış"] = rows["race"].map(rn)
            b.dataframe(rows[["yarış", "team", "driver", "status", "gerekce"]], use_container_width=True, hide_index=True, height=300)
    else:
        st.caption("Gerekçeler için ham sonuç dosyaları gerekir: bilgisayarında `python -m research.extra` çalıştır.")
    hc = EXTRA.get("high_correlation", [])
    if hc:
        st.caption("Yüksek korelasyonlu özellik çiftleri (|ρ| > 0,8): " + ", ".join(
            f"{FEAT.get(h['a'], h['a'])} – {FEAT.get(h['b'], h['b'])} (ρ = {h['rho']:.2f})" for h in hc)
            + ". Ablasyonda biri çıkarıldığında modelin değişimi yukarıda.")


def page_data():
    st.markdown('<div class="hero"><div class="eyebrow">DATA · PREPROCESSING</div><h1>Veri ve ön işleme</h1>'
                '<p>Kategorik dışlamalar, MAD tabanlı aykırı tur tespiti (eşik 3,5; duyarlılık 2,5 / 3,0 / 3,5), '
                'sınıf dağılımı ve özellik korelasyonları.</p></div>', unsafe_allow_html=True)
    ex = pd.DataFrame(R["exclusions"])
    ex["yarış"] = ex["race"].map(rn)
    rules = ["ilk_tur", "pit_giris_cikis", "sc_vsc_kirmizi", "silinen", "dogruluk", "sure_yok", "mad_aykiri"]
    a, b = st.columns([1.3, 1])
    fig = go.Figure()
    pal = [RED, "#FF8A8A", "#C9C9D1", "#8A8A96", "#55555F", "#3A3A44", RED3]
    for rl, col in zip(rules, pal):
        if rl in ex:
            fig.add_bar(x=ex["yarış"], y=ex[rl], name=rl.replace("_", " "), marker_color=col)
    fig.update_layout(barmode="stack", title=dict(text="Kurala göre dışlanan tur sayısı", font=dict(size=13), y=0.98))
    layout(fig, 400)
    fig.update_layout(margin=dict(t=110), legend=dict(y=1.02, yanchor="bottom"))
    a.plotly_chart(fig, use_container_width=True, theme=None)
    cb = pd.DataFrame(R["class_balance"])
    cb["yarış"] = cb["race"].map(rn)
    fig = go.Figure(go.Bar(x=cb["yarış"], y=cb["share_y1"], marker_color=RED, text=cb["n_pairs"], textposition="outside"))
    fig.add_hline(y=0.5, line_dash="dot", line_color=MUTED)
    fig.update_layout(title=dict(text="Sınıf oranı (y = 1) · etiket: çift sayısı", font=dict(size=13)))
    b.plotly_chart(layout(fig, 360, False), use_container_width=True, theme=None)
    sec("MAD EŞİK DUYARLILIĞI", "01")
    ms = pd.DataFrame(R["mad_sensitivity"])
    ms["yarış"] = ms["race"].map(rn)
    st.dataframe(ms.pivot(index="yarış", columns="threshold", values="mad_excluded"), use_container_width=True)
    mm = pd.DataFrame(R.get("mad_models", []))
    if not mm.empty:
        sec("H1'İN MAD EŞİĞİNE DUYARLILIĞI (M2 − M1)", "02")
        mm["sınıflandırıcı"] = mm["clf"].map(CLF)
        mm["%95 GA"] = mm["ci_race"].apply(lambda v: f"[{v[0]:+.4f}; {v[1]:+.4f}]")
        mm["eşik"] = mm["threshold"].map(lambda t: f"{t}" + (" (ana)" if t == 3.5 else ""))
        st.dataframe(mm[["eşik", "sınıflandırıcı", "brier_M1", "brier_M2", "mean_diff", "wilcoxon_p", "%95 GA", "mcnemar_p"]].round(4),
                     use_container_width=True, hide_index=True)
        st.caption("Ana eşik 3,5'in sonuçları ana çalıştırmadan; 2,5 ve 3,0 için M1 ve M2 yeniden eğitildi.")
    sec("SPEARMAN KORELASYONU (çift farkları) · VIF", "03")
    rho = pd.DataFrame(R["correlations"]["rho"])
    a, b = st.columns([1.5, 1])
    fig = px.imshow(rho.rename(index=FEAT, columns=FEAT), text_auto=".2f", zmin=-1, zmax=1,
                    color_continuous_scale=[[0, "#C9C9D1"], [0.5, "#111117"], [1, RED]], aspect="auto")
    a.plotly_chart(layout(fig, 460, False), use_container_width=True, theme=None)
    vif = pd.Series(R["correlations"]["vif"]).rename(index=FEAT).rename("VIF").round(2)
    b.dataframe(vif, use_container_width=True, height=460)


# ─────────────────── sayfa sonu açıklama tabloları ───────────────────
# (bölüm, ne gösteriyor, nasıl okunur)
GUIDE = {
    "Genel Bakış": [
        ("Üst kartlar", "Yarış ve çift sayısı, sınıf oranı, φ, H1 ve H2'nin ana sonucu",
         "H1 kartında negatif ΔBrier M2 lehinedir. p < 0,05 ise sonuç istatistiksel olarak anlamlıdır."),
        ("01 · Model hiyerarşisi (sol grafik)", "Seçili sınıflandırıcı için her model kümesinin Brier skoru",
         "Düşük daha iyi. Noktalı çizgi şans düzeyi (0,25); kırmızı çubuk ana model M2."),
        ("01 · Yarış bazında fark (sağ grafik)", "Her yarışta Brier(M2) − Brier(M1)",
         "Kırmızı (negatif) çubuk: o yarışta M2 daha iyi tahmin etti. Gri: M1 daha iyiydi."),
        ("02 · Özet kartları", "M1, M2 ve M3'ün dört başarı ölçütü",
         "Brier düşük, AUC, dengeli doğruluk ve makro F1 yüksek olduğunda daha iyi."),
    ],
    "Hipotezler": [
        ("H1 kartı", "Ana testin sonucu: ΔBrier, Wilcoxon p, Holm, etki büyüklüğü, güven aralıkları, McNemar",
         "Negatif Δ M2 lehinedir. Güven aralığı sıfırı içeriyorsa fark kesin değildir. McNemar b: M2'nin doğru M1'in yanlış bildiği çiftler, c: tersi."),
        ("01 · Karşılaştırmalar tablosu", "Tüm model karşılaştırmaları (M2–M1, M2–B1, M1–B1, M2⁻–M1, M3–M2)",
         "mean_diff ortalama fark, median_race_diff yarış medyanı, wilcoxon_p_holm çoklu test düzeltmeli p, "
         "rank_biserial etki büyüklüğü (−1 ile 1 arası), ci_race / ci_pair güven aralığı, mcnemar_p ikincil test."),
        ("H2 kartı ve grafik", "Lastik türlerinin φ ile düzeltilmiş aşınma hızı ve Wald testi",
         "Çubuk, lastik yaşının her turu için kaybedilen saniye. p < 0,05 ise lastik türleri farklı hızda aşınıyor."),
        ("H3 kartları", "SHAP önem sıralamalarının yarışlar arasındaki uyumu (Kendall W)",
         "W 0 ile 1 arasındadır. 1'e yakınsa model her yarışta aynı özelliklere bakıyor."),
    ],
    "Modeller": [
        ("Üst tablo", "Tüm model kümesi × sınıflandırıcı sonuçları, Brier'e göre sıralı",
         "brier ve logloss düşük; auc, bal_acc (dengeli doğruluk) ve macro_f1 yüksek iyi. recall_0 / recall_1: B'nin ve A'nın "
         "önde bitirdiği çiftleri doğru bulma oranı. Ort. simetri hatası: A ile B yer değiştirince tahminin düzeltme öncesi tutarsızlığı."),
        ("01 · Brier ısı haritası", "Aynı Brier değerleri; satır sınıflandırıcı, sütun model kümesi",
         "Daha kırmızı hücre daha düşük, yani daha iyi Brier."),
        ("02 · Karmaşıklık matrisi", "Seçilen kümenin tüm test çiftlerindeki doğru ve yanlış tahmin sayıları",
         "Sol üst ve sağ alt hücreler doğru tahminler; diğer iki hücre hatalar."),
        ("03 · PCA / LDA ek deneyi", "M2'yi 3 PCA bileşenine ya da 1 LDA eksenine indirince Brier",
         "Tam M2'ye yakınsa indirgenmiş boyut bilginin çoğunu taşıyor. Ana karşılaştırmaya girmez."),
        ("04 · Pilot bazlı doğrulama", "Model hiç görmediği pilotlarda test edildiğinde sonuçlar",
         "M2'nin M1'den iyi olması, sonuçların belirli pilotları ezberlemekten gelmediğini gösterir."),
        ("05 · Seçilen hiperparametreler", "Her dış katta (test yarışında) iç döngünün seçtiği ayarlar",
         "C: lojistik regresyonun ceza katsayısının tersi (büyük C = zayıf ceza). max_depth: ağaç derinliği. "
         "min_samples_leaf: yapraktaki en az örnek. n_neighbors: komşu sayısı k. weights: komşuların ağırlıklandırması."),
    ],
    "Degradasyon & Matematik": [
        ("Üst kartlar", "φ değeri ve yöntemi, güven aralığı, kendi kodumuzun kütüphaneyle farkı",
         "Fark değerleri 10⁻⁹ gibi çok küçükse kendi yazdığımız kod doğru çalışıyor."),
        ("01 · φ bootstrap dağılımı", "Yarışlar yeniden örneklenerek 500 kez hesaplanan φ değerleri",
         "Dağılım darsa φ tahmini kararlı. Kesikli çizgi ana tahmin."),
        ("02 · Düzeltmesiz eğimler", "φ düzeltmesi yapılmadan her yarış ve lastik türü için aşınma eğimi",
         "Sıfırın altındaki noktalar “lastik eskidikçe hızlanıyor” gibi yanıltıcı sonuçlar; düzeltmenin neden gerektiğini gösterir."),
        ("03 · Koşul sayısı (grafik ve tablo)", "Her yarışta κ(XᵀX) ile κ(X)² ve Cholesky–QR karşılaştırması",
         "Kırmızı çubuk ile beyaz elmas çakışıyorsa κ(XᵀX) = κ(X)² sağlanıyor. Tabloda: corr_within_min stint içi korelasyon, "
         "corr_pooled havuzlanmış korelasyon, vif çoklu doğrusallık, coef_diff iki çözüm arasındaki fark, kappa_X_scaled ölçeklenmiş koşul sayısı."),
        ("04 · β̂₁ duyarlılığı", "φ güven aralığı boyunca değiştirildiğinde lastik türlerinin aşınma eğimleri",
         "Çizgiler birbirini kesmiyorsa lastik sıralaması φ'nin kesin değerine bağlı değil."),
        ("05 · Ridge büzülmesi", "Her tekil değer yönünün Ridge'de ne kadar korunduğu: s²/(s²+λ)",
         "1'e yakın: yön korunuyor. 0'a yakın: o yön bastırılıyor."),
        ("06 · Gradyan inişi · kayıp", "Sıfırdan yazılan gradyan inişinde kaybın adım adım azalması",
         "Eğri düzleşiyorsa algoritma en düşük noktaya ulaşmış."),
        ("07 · Katsayılar · GD vs scikit-learn", "Kendi kodumuzun ve kütüphanenin bulduğu katsayılar",
         "Kırmızı çubuk ile beyaz nokta çakışıyorsa iki çözüm aynı."),
        ("08 · PCA · özdeğer vs SVD", "İki farklı yoldan hesaplanan bileşen varyansları",
         "İki yol çakışıyorsa PCA doğru hesaplanmış. İlk bileşenler verinin en çok değişen yönleri."),
    ],
    "Açıklanabilirlik": [
        ("Ortalama |SHAP| (sol grafik)", "Her özelliğin M2 tahminlerine ortalama katkısı",
         "Uzun çubuk daha etkili özellik. Başlıktaki Kendall W, sıralamanın yarışlar arası tutarlılığı."),
        ("Yarış bazında önem sırası (sağ ısı haritası)", "Her yarışta özelliklerin önem sırası",
         "1 en önemli. Bir sütun her satırda benzer renkteyse o özellik her yarışta benzer sırada."),
        ("02 · K-Means silhouette (sol)", "Farklı küme sayılarında pilot profillerinin ne kadar iyi ayrıldığı",
         "En yüksek nokta seçilen küme sayısı."),
        ("02 · Küme merkezleri (sağ)", "Her kümenin ortalama (ölçeklenmiş) özellik değerleri",
         "Kırmızı hücreler o kümede yüksek değerler. Keşifseldir, modele girmez."),
    ],
    "Çift Gezgini": [
        ("Üst tablo", "Seçilen yarıştaki çiftler ve her modelin “A önde biter” olasılığı",
         "0,5'ten büyükse model A'yı önde tahmin ediyor. Kırmızı satır, M2'nin yanıldığı çift."),
        ("01 · Özellik farkları", "Seçilen çiftin özelliklerdeki A − B farkı",
         "Kırmızı: A'nın değeri daha yüksek; gri: B'nin. Yüksek her zaman iyi değildir (örneğin pit kaybında düşük iyidir)."),
        ("02 · SHAP", "Bu çiftin tahmininde her özelliğin payı",
         "Kırmızı çubuk tahmini A'nın önde bitirmesi yönüne, gri B yönüne itiyor. Uzunluk etkinin büyüklüğü."),
    ],
    "Veri": [
        ("Dışlanan turlar (sol grafik)", "Her yarışta hangi kural yüzünden kaç tur çıkarıldığı",
         "İlk tur, pit giriş-çıkış, güvenlik aracı/kırmızı bayrak, silinen tur, güvenilmez zamanlama, süresi olmayan tur, MAD aykırı."),
        ("Sınıf oranı (sağ grafik)", "Her yarışta A'nın önde bitirdiği çiftlerin oranı; etiket çift sayısı",
         "A ve B rastgele atandığı için oran 0,5 civarında olmalı; noktalı çizgi 0,5."),
        ("01 · MAD eşik duyarlılığı", "2,5 / 3,0 / 3,5 eşiklerinde her yarışta aykırı sayılan tur sayısı",
         "Eşik düştükçe daha çok tur aykırı sayılır."),
        ("02 · H1'in MAD eşiğine duyarlılığı", "Her eşikte M1 ve M2 baştan eğitildiğinde H1 sonucu",
         "Sonuç eşikler arasında aynıysa bulgu eşik seçimine bağlı değil."),
        ("03 · Spearman korelasyonu", "Özellik farkları arasındaki sıra korelasyonu",
         "+1 ya da −1'e yakın iki özellik aynı bilgiyi taşıyor (örneğin start farkı ile sıralama temposu)."),
        ("03 · VIF", "Her özelliğin diğerleriyle çoklu doğrusallığı",
         "10'un altı sorun yok."),
    ],
    "Ek Analizler": [
        ("01 · Metrikler ve güven aralıkları", "Her model kümesinin metrikleri ve yarış kümeli %95 güven aralığı",
         "Köşeli parantez, gerçek değerin %95 olasılıkla bulunduğu aralık; dar aralık daha kesin. Hedef: M2 için makro F1 ≥ 0,75, AUC ≥ 0,80."),
        ("02 · Bileşen ablasyonu", "M2'den her özellik tek tek çıkarılınca Brier'in değişimi",
         "Kırmızı (pozitif): çıkarınca model kötüleşiyor, yani özellik işe yarıyor. Gri: değişmiyor ya da iyileşiyor. Holm p < 0,05 anlamlı."),
        ("03 · Güç analizi", "Yarış sayısına göre H1 testinin etkiyi yakalama olasılığı",
         "Yatay noktalı çizgi %80 hedef, dikey çizgi bir sezon (24 yarış)."),
        ("04 · Kat bazında karmaşıklık matrisi", "Seçilen tek bir test yarışındaki doğru ve yanlış tahminler",
         "Sol üst ve sağ alt doğru tahminler. Modeller sayfasındaki matrisin yarış yarış hali."),
        ("05 · Dışlanan çiftler", "Analiz dışı bırakılan çiftler ve gerekçeleri",
         "Pilotlardan biri yarışı tamamlamadı, diskalifiye oldu ya da start almadı."),
    ],
}


def page_guide(rows):
    sec("BU SAYFADAKİ TABLO VE GRAFİKLER NE ANLATIYOR?", "?")
    body = "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td><td>{html.escape(c)}</td></tr>" for a, b, c in rows)
    st.markdown(f'<table class="gtab"><thead><tr><th>BÖLÜM</th><th>NE GÖSTERİYOR</th><th>NASIL OKUNUR</th></tr></thead>'
                f"<tbody>{body}</tbody></table>", unsafe_allow_html=True)


PAGES = {"Genel Bakış": page_overview, "Hipotezler": page_hypotheses, "Modeller": page_models,
         "Degradasyon & Matematik": page_math, "Açıklanabilirlik": page_explain,
         "Çift Gezgini": page_pairs, "Veri": page_data, "Ek Analizler": page_extra}
PAGES[page]()
page_guide(GUIDE[page])
