"""Araştırma hattının merkezi ayarları (öneri metnindeki değerlerle aynı)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEASON = 2025

DATA_DIR = ROOT / "data" / "research"
RAW_DIR = DATA_DIR / "raw"            # FastF1'den çekilen ham veri
CACHE_DIR = DATA_DIR / "fastf1_cache"  # FastF1 oturum önbelleği
OUT_DIR = ROOT / "research" / "output"  # analiz çıktıları (panonun okuduğu yer)
LEGACY_RAW_DIR = ROOT / "data" / "raw"  # ön çalışmanın ham tur dosyaları

RANDOM_STATE = 42

# 2.2 Ön işleme
MAD_THRESHOLD = 3.5
MAD_SENSITIVITY = (2.5, 3.0, 3.5)
NON_GREEN_CODES = set("4567")  # SC, kırmızı bayrak, VSC, VSC bitişi

# F9 trafik eşiği (s)
TRAFFIC_GAP_S = 1.0

# Model hiyerarşisi (Bölüm 2.3)
GROUP_A = ["F1", "F2"]
GROUP_B = ["F3", "F4", "F5", "F6", "F6_missing", "F7", "F8", "F9", "F10"]
MODEL_SETS = {
    "B1": ["F1"],
    "M1": GROUP_A,
    "M2": GROUP_A + GROUP_B,
    "M2-": GROUP_A + [f for f in GROUP_B if f != "F8"],
    "M3": GROUP_A + GROUP_B + ["F11"],
}

FEATURE_LABELS = {
    "F1": "Start sırası farkı",
    "F2": "Sıralama temposu farkı (%)",
    "F3": "Sağlam tutarlılık (s)",
    "F4": "Sektör tutarlılığı (s)",
    "F5": "Lastik degradasyon hızı (s/tur)",
    "F6": "Pit kaybı (s)",
    "F6_missing": "Pit kaybı eksik (gösterge)",
    "F7": "Pit sayısı",
    "F8": "Start performansı (sıra)",
    "F9": "Trafik oranı",
    "F10": "Sert lastik oranı",
    "F11": "Temiz tempo farkı (%)",
}

# 2.6 Hiperparametre ızgaraları
LR_LAMBDAS = [0.001, 0.01, 0.1, 1, 10]
DT_GRID = {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [5, 10, 20]}
KNN_GRID = {"n_neighbors": [5, 9, 15, 21], "weights": ["uniform", "distance"]}
RF_GRID = {"max_depth": [3, 5, None], "min_samples_leaf": [5, 10]}
RF_TREES = 500
INNER_FOLDS = 5

# 2.7 İstatistik
ALPHA = 0.05
N_BOOT = 2000
N_PERM = 1000
