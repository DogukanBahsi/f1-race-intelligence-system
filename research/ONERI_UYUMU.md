# Araştırma önerisine uygunluk

TÜBİTAK 2209-A önerisinin (Revizyon 1) her yöntem maddesinin kodda nerede karşılandığı ve 2025 sezonu tam çalıştırmasında (12 Aralık 2026) ne çıktığı.
**Durum:** ✓ önerideki gibi · ≈ uygulandı, küçük farkla (açıklamada) · ✗ yapılmadı.

## Veri ve tasarım (Bölüm 2.1–2.3)

| Öneri maddesi | Durum | Nerede | Not |
|---|---|---|---|
| 24 yarış, FastF1; tur, sektör, lastik, pit, pist durumu, sonuç, grid, sıralama turu | ✓ | `fetch.py` | Ekim 2026'dan beri F1 TV Access aboneliği gerekiyor; öneride "kamuya açık" deniyordu |
| Gözlem birimi takım arkadaşı çifti; y resmî sonuçtan; A/B sabit tohumla | ✓ | `data.build_pairs` | 221 çift, 190'ı analizde (öneride ≈ 210 bekleniyordu) |
| Sınıflandırılmayan pilotun çifti dışlanır, sayı ve gerekçe raporlanır | ✓ | `data.build_pairs`, `extra.exclusion_reasons` | 31 çift; gerekçe dağılımı `extra.json` |
| Sınıf dağılımı yarış bazında ve toplamda | ✓ | `stats.class_balance` | Toplam %50,5 |
| Δx = x_A − x_B; F2, F11 göreli fark | ✓ | `data.build_pairs`, `data.add_f11` | |
| Yön simetrisi: (−Δx, 1 − y) artırma, p̃ simetrik tahmin, ortalama simetri hatası | ✓ | `models.augment`, `models.predict_sym` | Testi: `tests/test_models_stats.py` |
| Kategorik dışlamalar + pilot-stint MAD (3,5; duyarlılık 2,5 / 3,0) | ✓ | `data.clean_laps` | Duyarlılıkta modeller de yeniden eğitildi |
| F1–F11 tanımları (Tablo 1) | ✓ | `data.driver_table` | Veri sözlüğü: `VERI_SOZLUGU.md` |
| Pit yolu startında alınan pozisyon | ✓ | `data.driver_table` | 2025'te grid'i 0 olan pilot yok |
| F6: yeşil bayrak pitleri; SC/VSC pit sayısı ayrıca; eksikse medyan + gösterge | ✓ | `data.driver_table` | `drivers.csv` → `n_pit_sc` |
| Spearman korelasyonu ve VIF; \|ρ\| > 0,8 için ablasyon | ✓ | `stats.correlations`, `extra.ablation` | F1–F2 ρ = 0,91; F2 çıkarılınca model değişmiyor |
| Model hiyerarşisi B0, B1, M1, M2, M2⁻, M3 | ✓ | `config.MODEL_SETS` | |

## Degradasyon ve matematik (Bölüm 2.4–2.5)

| Öneri maddesi | Durum | Nerede | Sonuç |
|---|---|---|---|
| TyreLife–LapNumber korelasyonu, VIF, κ(X) tanı tablosu | ✓ | `degradation.diagnostics` | κ(X) 75–134 |
| φ veriden, stint sabit etkisiz modelde; κ > 10³ ise Ridge | ✓ | `degradation.estimate_phi` | φ = 0,0493 s/tur |
| φ için yarış kümeli bootstrap GA ve β̂₁ duyarlılığı | ✓ | `degradation.phi_bootstrap`, `beta_sensitivity` | GA 0,044–0,056 |
| φ her dış katta yalnız eğitim yarışlarından | ✓ | `models.race_cv` | Katlar arasında 0,048–0,051 |
| H2: Denklem 5, pilot-yarış kümeli SE, pist sıcaklığı, Wald | ✓ | `degradation.h2_model` | χ²(2) = 44,48, p = 2,2·10⁻¹⁰ |
| Cholesky ve QR; katsayı farkı ve artık normu | ✓ | `linalg.compare_solvers` | |
| κ(XᵀX) = κ(X)² ve ölçeklemenin etkisi | ✓ | `degradation.diagnostics` | Tüm yarışlarda sağlandı |
| Ridge'in SVD ile yorumu | ✓ | `linalg.ridge_svd` | sklearn farkı 3·10⁻¹⁶ |
| Lojistik kayıp, gradyan, NumPy gradyan inişi vs scikit-learn | ✓ | `linalg.logistic_gd` | fark 7·10⁻⁹; gradyan sayısal türevle test edildi |
| PCA iki yol (özdeğer, SVD), bileşenlerin işaret dışında örtüşmesi | ✓ | `linalg.pca_two_ways` | fark 3·10⁻¹⁵ |
| LDA S_W w = μ₁ − μ₀, tersi almadan | ✓ | `linalg.lda_axis` | \|cos\| = 1,000 |
| PCA/LDA ek deneyi (M2, LR) | ✓ | `explain.pca_lda_experiment` | Tam 0,175 · LDA 0,178 · PCA 0,187 |

## Modeller, doğrulama, istatistik (Bölüm 2.6–2.7)

| Öneri maddesi | Durum | Nerede | Sonuç |
|---|---|---|---|
| LR (sabit terimsiz), DT, kNN, RF (500 ağaç); önerideki ızgaralar | ✓ | `config`, `models._grid` | |
| Dış döngü yarış bazlı (24 kat), iç döngü yarış gruplu 5 kat, Brier ile seçim | ✓ | `models.race_cv`, `models.fit_tuned` | |
| Tüm dönüşümler pipeline içinde, yalnız eğitim katlarında | ✓ | `models._pipe` | |
| Pilot bazlı ek doğrulama | ✓ | `models.pilot_cv` | M2 LR Brier 0,166 vs M1 0,170 |
| K-Means, silhouette ile k | ✓ | `explain.kmeans_profiles` | k = 2 |
| Brier, log-kayıp, AUC, dengeli doğruluk, makro F1, sınıf bazlı duyarlılık | ✓ | `stats.metrics` | |
| Her kat için ve toplanmış karmaşıklık matrisleri | ✓ | `stats.confusion`, `extra.fold_confusion` | Pano → Ek Analizler |
| Wilcoxon (yarış bazlı) + Holm; etki büyüklüğü | ✓ | `stats.compare`, `stats.holm` | H1 LR p = 0,643 |
| Yarış kümeli bootstrap (2.000, yüzdelik) ve pilot çifti kümeli bootstrap | ✓ | `stats._cluster_boot` | |
| Tüm metrikler için güven aralıkları (İP4 b) | ✓ | `extra.metric_ci` | M2 RF AUC 0,831 [0,758; 0,893] |
| McNemar, kesin binom | ✓ | `stats.compare` | RF p = 0,008 |
| SHAP (LR, RF) her dış katta; birleştirilmiş sıralama; Kendall W + permütasyon | ✓ | `explain` | W = 0,64 / 0,92, p = 0,001 |
| M2⁻ duyarlılığı | ✓ | `config.MODEL_SETS` | |

## İş paketleri, riskler, çıktılar (Bölüm 3–4)

| Öneri maddesi | Durum | Not |
|---|---|---|
| İP1 (d) özellik hesaplarının birim testleri | ✓ | 27 test, `python -m pytest research/tests` |
| İP1 (e) mevcut yarışlarla ön deney | ✓ | `python -m research.run --legacy` (6 yarış) |
| İP3 performans hedefi: M2 makro F1 ≥ 0,75, AUC ≥ 0,80 | ≈ | Dört sınıflandırıcıda nokta tahminleri sağlıyor; GA alt sınırları hedefin altında |
| İP3 hedefi: M2'nin M1'e göre Brier iyileşmesi | ≈ | RF, kNN, DT'de yön M2 lehine, LR'de değil; hiçbiri anlamlı değil (H1 desteklenmedi) |
| İP5 tek komutla ham veriden sonuca, sabit tohum | ✓ | `python -m research.run --fetch` |
| İP5 Streamlit panosu, yarış ve çift bazında, SHAP ve yanlış sınıflandırmalar | ✓ | `app.py` (8 sayfa) |
| İP5 kod, veri sözlüğü, türetilmiş çıktılar açık; ham veri paylaşılmaz | ✓ | GitHub; `data/research/` .gitignore'da |
| Risk 3: katkısız bileşenler SHAP ve ablasyonla | ✓ | `extra.ablation`: trafik oranı en çok katkı veren yarış içi bileşen |
| Risk 4: gerekli yarış sayısı için güç analizi | ✓ | `extra.power_curve`: RF etkisi için %80 güç ≈ 135 yarış (5–6 sezon) |
| Risk 4: gerekirse 2024 sezonunun eklenmesi | ✗ | Güç analizi tek ek sezonun yetmeyeceğini gösteriyor (48 yarışta güç %40); çok sezonlu genişletme sonraki çalışma |
| En az bir ulusal kongre bildirisi | ✗ | Makale taslağı hazır; gönderim proje takvimine bağlı |
| Taşınabilir SSD'de sürümlü arşiv (bütçe) | — | Donanım kalemi; kodla ilgisi yok |

## Öneriden ayrılan noktalar

- **Veri erişimi:** Öneri FastF1 verisini açık erişimli varsayıyordu; Ekim 2026'dan beri F1 TV Access aboneliği (aylık €3,49) gerekiyor. Ham veri yine paylaşılmıyor.
- **Çift sayısı:** Öneride ≈ 210 bekleniyordu, 190 çıktı (klasmana girmeyen pilot oranı ön çalışmadan yüksek).
- **Yarış başına çift:** Öneride 8–10 yazıyordu; dışlamalardan sonra 4–10.
- **Ablasyonda RF:** Hesap süresi nedeniyle 100 ağaçla yapıldı (ana modeller 500 ağaç).
