# Veri sözlüğü

Araştırma önerisi İP1 (b): her özelliğin formülü, birimi ve ham veri kaynağı; ardından hattın ürettiği her dosyanın sütunları.
Kod karşılıkları `research/data.py` (özellikler), `research/degradation.py` (φ, H2) ve `research/models.py` (modeller) içindedir.

## 1. Gözlem birimi ve hedef

| Alan | Tanım |
|---|---|
| Gözlem | Bir yarışta aynı takımdaki iki pilot (A, B). A/B yönü sabit tohumla (42) rastgele atanır. |
| `y` | 1[pos_A < pos_B]; resmî yarış sonucundan (`Position`). Model girdilerinden hesaplanmaz. |
| Dışlama | Pilotlardan en az biri resmî olarak sınıflandırılmadıysa (`ClassifiedPosition` sayı değilse: R, D, W, N…) çift `excluded = True` olur ve modele girmez. |
| Fark | Her özellik Δx = x_A − x_B. F2 ve F11 göreli farktır: (a − b) / ((a + b) / 2). |

## 2. Özellikler

| Kod | Ad | Pilot düzeyinde tanım | Birim | Ham veri | Model kümesi |
|---|---|---|---|---|---|
| F1 | Start sırası farkı | Resmî grid; pit yolu (0) → grid'den başlayan son pilotun bir arkası | sıra | `GridPosition` | B1, M1, M2, M2⁻, M3 |
| F2 | Sıralama temposu | Sıralama seansındaki en iyi geçerli tur (silinen turlar hariç); göreli fark | oran | sıralama turları `LapTime` | M1, M2, M2⁻, M3 |
| F3 | Sağlam tutarlılık | 1,4826 · MAD(e); e = stint içi, ortalamadan arındırılmış EKK artıkları (Denklem 4) | s | temiz turlar | M2, M2⁻, M3 |
| F4 | Sektör tutarlılığı | Üç sektörün 1,4826 · MAD değerlerinin ortalaması | s | `Sector1–3Time` | M2, M2⁻, M3 |
| F5 | Degradasyon hızı | Stint sabit etkili EKK eğimi β̂₁ (tur süresi ~ TyreLife); takım arkadaşı farkında φ sadeleşir | s/tur | `LapTime`, `TyreLife`, `Stint` | M2, M2⁻, M3 |
| F6 | Pit kaybı | Yeşil bayrak altındaki pitlerde t_giriş + t_çıkış − 2·medyan tempo; ortalama | s | `PitInTime`, `PitOutTime`, `TrackStatus` | M2, M2⁻, M3 |
| F6_missing | Pit kaybı eksik | 1 = yeşil bayrak altında pit yok (F6 medyanla doldurulur); farkı −1/0/+1 | — | — | M2, M2⁻, M3 |
| F7 | Pit sayısı | max(Stint) − 1 | adet | `Stint` | M2, M2⁻, M3 |
| F8 | Start performansı | grid − 1. tur sonundaki sıra | sıra | `GridPosition`, `Position` (tur 1) | M2, M3 |
| F9 | Trafik oranı | Temiz turlarda tur sonunda öndeki araca < 1,0 s olunan turların payı; lider turları "trafik yok" | oran | `Time`, `Position` | M2, M2⁻, M3 |
| F10 | Sert lastik oranı | HARD bileşenle atılan turların tüm turlara oranı | oran | `Compound` | M2, M2⁻, M3 |
| F11 | Temiz tempo | medyan(t + φ·(ℓ − 1)), φ her dış katta yalnız eğitim yarışlarından; göreli fark | oran | temiz turlar | M3 |

Tur temizleme sırası: ilk tur → pit giriş/çıkış → güvenlik aracı / VSC / kırmızı bayrak (`TrackStatus` 4–7) → silinen (`Deleted`) → zamanlaması hatalı (`IsAccurate = False`) → süresi yok → pilot-stint içinde değiştirilmiş z-skoru > 3,5 (MAD).

## 3. Ham dosyalar (`data/research/raw/`, depoda paylaşılmaz)

| Dosya | Sütunlar |
|---|---|
| `RR_<yarış>_laps.csv` | Driver, Team, LapNumber, LapTime, Sector1–3Time, Stint, Compound, TyreLife, PitInTime, PitOutTime, LapStartTime, TrackStatus, Deleted, IsAccurate, Position, Time, TrackTemp, AirTemp (süreler saniye) |
| `RR_<yarış>_results.csv` | Driver, Team, Position, ClassifiedPosition, GridPosition, Status |
| `RR_<yarış>_quali.csv` | Driver, QualiBest (s) |
| `schedule.csv` | RoundNumber, EventName, … (FastF1 takvimi) |

## 4. Çıktılar (`research/output/`)

| Dosya | İçerik |
|---|---|
| `pairs.csv` | Çift başına bir satır: race, team, A, B, pair, excluded, y, F1–F11, F6_missing (F11 tüm veriden φ ile; modelde her katta yeniden hesaplanır) |
| `drivers.csv` | Pilot-yarış başına bir satır: Driver, Team, grid, quali, F3–F10 (pilot değerleri), n_pit_sc (SC/VSC altındaki pit sayısı), n_clean, Position, classified, race |
| `predictions.csv` | Dış katlardaki her test çifti × model kümesi × sınıflandırıcı: p (ham), p_sym (simetrik), asym (simetri hatası) |
| `shap.csv` | M2 için test gözlemi başına SHAP değerleri (LR ve RF) |
| `results.json` | meta, dışlamalar, MAD duyarlılığı, sınıf dengesi, degradasyon (φ, GA, H2, tanılamalar), matematik kontrolleri, metrikler, yarış bazlı Brier, karşılaştırmalar, karmaşıklık matrisleri, hiperparametreler, korelasyon/VIF, SHAP özeti, PCA/LDA, K-Means, pilot bazlı CV, MAD model duyarlılığı |
| `extra.json` | Metrik güven aralıkları, kat bazında karmaşıklık matrisleri, güç analizi, ablasyon, dışlama gerekçeleri, yüksek korelasyonlu özellik çiftleri (`python -m research.extra`) |
