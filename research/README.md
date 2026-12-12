# research/ — TÜBİTAK 2209-A araştırma hattı + Pit Wall panosu

Önerideki yöntemin (takım arkadaşı çiftleri, F1–F11, B0/B1/M1/M2/M2⁻/M3, iç içe yarış CV, H1/H2/H3, φ, Cholesky/QR, Ridge-SVD, GD, PCA/LDA, SHAP, K-Means) uçtan uca kodu.

## Kurulum (proje kökünde, venv açıkken)
```
pip install -r requirements.txt
```

## Çalıştırma
```
python -m research.fetch          # 2025 sezonu: tur, sonuç, sıralama turu (FastF1, ilk sefer uzun sürer)
python -m research.run            # tam analiz (≈ 30–60 dk)  |  --fast hızlı deneme
python -m streamlit run research/app.py   # Pit Wall panosu
python -m pytest research/tests           # birim testleri
```
Geliştirme için mevcut 6 yarışlık `data/raw` ile: `python -m research.run --legacy --fast` (yaklaşık değerler; bulgu değildir).

## Dosyalar
| Dosya | İş |
|---|---|
| `config.py` | Tüm sabitler (eşikler, özellik kümeleri, ızgaralar, seed 42) |
| `fetch.py` | FastF1 indirme → `data/research/raw` |
| `data.py` | Tur temizleme (kategorik + MAD), F1–F11, çift oluşturma |
| `degradation.py` | φ tahmini, κ tanılamaları, H2 modeli (kümelenmiş SE + Wald), duyarlılık |
| `linalg.py` | Cholesky/QR, Ridge-SVD, sıfırdan GD, PCA iki yol, LDA |
| `models.py` | İç içe yarış bazlı CV, simetrik veri artırma, pilot bazlı CV |
| `stats.py` | Brier/log-loss/AUC…, Wilcoxon + Holm, küme bootstrap, McNemar, VIF |
| `explain.py` | SHAP, Kendall W, PCA/LDA deneyi, K-Means |
| `run.py` | Hepsini çalıştırır → `research/output/` (`--fetch` ile indirme dahil) |
| `extra.py` | Ek analizler → `extra.json` |
| `VERI_SOZLUGU.md` | Veri sözlüğü |
| `ONERI_UYUMU.md` | Araştırma önerisinin her maddesinin kodda karşılığı |
| `app.py` | Siyah-kırmızı Streamlit panosu |
| `tests/` | 22 birim testi (sentetik veriyle, ağ gerektirmez) |
