"""
ADVANCED DATASET BALANCING DENGAN VISUALISASI LENGKAP
"""

import pandas as pd  # Library untuk manipulasi data tabular (CSV)
import os  # Library untuk operasi sistem file (cek file, buat folder)
import sys  # Library untuk sistem operasi (exit, arguments)
import numpy as np  # Library untuk operasi numerik dan array
import matplotlib.pyplot as plt  # Library untuk membuat plot/grafik
import seaborn as sns  # Library untuk visualisasi statistik yang lebih cantik
from collections import Counter  # Library untuk menghitung frekuensi data
import warnings  # Library untuk mengatur peringatan

# Atur style seaborn untuk visualisasi yang lebih menarik
sns.set_style("whitegrid")
warnings.filterwarnings('ignore')  # Abaikan warning yang tidak penting

# Import konfigurasi dari config_optimized.py
try:
    import config as config
    USE_CONFIG = True
except ImportError:
    # Jika config tidak ada, gunakan hardcoded paths
    USE_CONFIG = False
    BASE_DIR = r"C:\Users\iqbal\FairFace\Dataset"

# =============================================================================
# KONFIGURASI - Pengaturan Path dan Parameter
# =============================================================================
if USE_CONFIG:
    CSV_PATH = config.TRAIN_LABELS_CSV
    OUTPUT_CSV = config.BALANCED_CSV
    BASE_DIR = config.BASE_DIR
    if hasattr(config, 'OUTPUTS_DIR'):
        VIZ_DIR = os.path.join(config.OUTPUTS_DIR, 'preprocessing')
    else:
        VIZ_DIR = os.path.join(BASE_DIR, 'outputs', 'preprocessing')
else:
    CSV_PATH = r"C:\Users\iqbal\FairFace\Dataset\train_labels.csv"
    OUTPUT_CSV = r"C:\Users\iqbal\FairFace\Dataset\balancing.csv"
    BASE_DIR = r"C:\Users\iqbal\FairFace\Dataset"
    VIZ_DIR = os.path.join(BASE_DIR, 'outputs', 'preprocessing')

# Buat folder visualisasi jika belum ada
os.makedirs(VIZ_DIR, exist_ok=True)

# Daftar kategori
RACES = [
    "White", "Black", "East Asian",
    "Southeast Asian", "Indian",
    "Middle Eastern", "Latino_Hispanic"
]

GENDERS = ["Male", "Female"]

AGE_GROUPS = [
    "0-2", "3-9", "10-19", "20-29",
    "30-39", "40-49", "50-59",
    "60-69", "more than 70"
]

# Mapping label (Integer ke String)
RACE_MAP = {
    0: "White", 1: "Black", 2: "Latino_Hispanic", 3: "East Asian",
    4: "Southeast Asian", 5: "Indian", 6: "Middle Eastern"
}
GENDER_MAP = {0: "Male", 1: "Female"}
AGE_MAP = {
    0: "0-2", 1: "3-9", 2: "10-19", 3: "20-29",
    4: "30-39", 5: "40-49", 6: "50-59", 7: "60-69", 8: "more than 70"
}

# =============================================================================
# BALANCING STRATEGIES - Strategi Balancing
# =============================================================================
# 4 strategi berbeda untuk balancing dataset
BALANCING_STRATEGIES = {
    'strict': {
        'description': 'Perfect balance - dataset terkecil, bias paling rendah',
        'method': 'min_count',
        'use_all_available': False
    },
    'moderate': {
        'description': 'Moderate balance - dataset sedang, bias moderat',
        'method': 'percentile_50',
        'use_all_available': True
    },
    'aggressive': {
        'description': 'Maximum data - dataset terbesar, bias lebih tinggi',
        'method': 'percentile_75',
        'use_all_available': True
    },
    'smart': {
        'description': 'Smart balance - tradeoff optimal antara ukuran dan balance',
        'method': 'adaptive',
        'use_all_available': True
    }
}

# Pilih strategi di sini (bisa diubah sesuai kebutuhan)
STRATEGY = 'smart'

# =============================================================================
# FUNGSI: Calculate Target Samples
# =============================================================================
def calculate_target_samples(counts_df, strategy='smart'):
    """
    Menghitung jumlah target sampel per kategori berdasarkan strategi
    
    Args:
        counts_df: DataFrame berisi jumlah sampel per kategori
        strategy: Strategi balancing ('strict', 'moderate', 'aggressive', 'smart')
        
    Returns:
        int: Jumlah target sampel per kategori
        
    Penjelasan Strategi:
    - strict: Gunakan jumlah minimum (perfect balance, dataset kecil)
    - moderate: Gunakan median (50th percentile)
    - aggressive: Gunakan 75th percentile (lebih banyak data)
    - smart: Adaptive - median jika cukup besar, jika tidak gunakan 75th percentile
    """
    # Ambil semua nilai count ke dalam array numpy
    all_counts = counts_df['count'].values
    
    if strategy == 'strict':
        # Ambil nilai minimum - semua kategori akan punya jumlah sampel sama
        target = all_counts.min()
        
    elif strategy == 'moderate':
        # Ambil nilai median (nilai tengah)
        target = int(np.percentile(all_counts, 50))
        
    elif strategy == 'aggressive':
        # Ambil 75th percentile - lebih banyak data
        target = int(np.percentile(all_counts, 75))
        
    elif strategy == 'smart':
        # Strategi adaptif
        median_count = int(np.median(all_counts))
        min_count = all_counts.min()
        
        # Jika median terlalu kecil (<50), gunakan 75th percentile
        if median_count < 50:
            target = int(np.percentile(all_counts, 75))
        else:
            target = median_count
        
        # Pastikan tidak di bawah minimum yang reasonable
        target = max(target, 30)
    else:
        # Default: gunakan minimum
        target = all_counts.min()
    
    return target


# =============================================================================
# FUNGSI: Analyze Distribution
# =============================================================================
def analyze_category_distribution(df):
    """
    Menganalisis distribusi data secara detail
    
    Args:
        df: DataFrame berisi data dengan kolom 'race', 'gender', 'age'
        
    Returns:
        tuple: (counts_df, stats_dict)
            - counts_df: DataFrame jumlah sampel per kategori
            - stats_dict: Dictionary berisi statistik keseluruhan
    """
    print("\n📊 ANALISIS DISTRIBUSI DATA DETAIL")
    print("=" * 70)
    
    # Hitung jumlah sampel untuk setiap kombinasi race-gender-age
    counts = df.groupby(["race", "gender", "age"]).size().reset_index(name="count")
    
    # Hitung statistik keseluruhan
    stats = {
        'total_samples': len(df),
        'total_categories': len(counts),
        'min_count': counts['count'].min(),
        'max_count': counts['count'].max(),
        'median_count': int(counts['count'].median()),
        'mean_count': counts['count'].mean(),
        'std_count': counts['count'].std()
    }
    
    # Tampilkan statistik
    print(f"\n📈 Statistik Keseluruhan:")
    print(f"   Total sampel: {stats['total_samples']:,}")
    print(f"   Total kategori unik: {stats['total_categories']}")
    print(f"   Minimum per kategori: {stats['min_count']}")
    print(f"   Maximum per kategori: {stats['max_count']}")
    print(f"   Median per kategori: {stats['median_count']}")
    print(f"   Mean per kategori: {stats['mean_count']:.1f}")
    print(f"   Standar deviasi: {stats['std_count']:.1f}")
    
    # Hitung imbalance ratio (max/min)
    imbalance_ratio = stats['max_count'] / stats['min_count']
    print(f"\n⚖️  Imbalance Ratio: {imbalance_ratio:.2f}:1")
    
    # Interpretasi imbalance
    if imbalance_ratio < 2:
        print("   ✅ Well balanced (sangat seimbang)")
    elif imbalance_ratio < 5:
        print("   ⚠️  Moderate imbalance (ketidakseimbangan sedang)")
    else:
        print("   ❌ Severe imbalance (sangat tidak seimbang)")
    
    # Tampilkan distribusi persentil
    print(f"\n📊 Distribusi Persentil:")
    for p in [25, 50, 75, 90]:
        val = int(np.percentile(counts['count'], p))
        print(f"   {p}th percentile: {val} sampel")
    
    # Hitung kategori berdasarkan threshold
    print(f"\n📉 Kategori Berdasarkan Jumlah Sampel:")
    thresholds = [10, 30, 50, 100]
    for threshold in thresholds:
        below = len(counts[counts['count'] < threshold])
        pct = (below / len(counts)) * 100
        print(f"   < {threshold:3d} sampel: {below:3d} kategori ({pct:5.1f}%)")
    
    # Tampilkan 10 kategori dengan sampel paling sedikit
    print(f"\n❌ Bottom 10 Kategori (Paling Sedikit Sampel):")
    worst = counts.nsmallest(10, 'count')
    for idx, row in worst.iterrows():
        print(f"   {row['race']:<20} {row['gender']:<10} {row['age']:<15}: {row['count']:3d}")
    
    # Tampilkan 10 kategori dengan sampel paling banyak
    print(f"\n✅ Top 10 Kategori (Paling Banyak Sampel):")
    best = counts.nlargest(10, 'count')
    for idx, row in best.iterrows():
        print(f"   {row['race']:<20} {row['gender']:<10} {row['age']:<15}: {row['count']:3d}")
    
    return counts, stats


# =============================================================================
# FUNGSI: Visualize Distribution
# =============================================================================
def visualize_distribution(df, title="Dataset Distribution", save_path=None):
    """
    Membuat visualisasi distribusi dataset
    
    Args:
        df: DataFrame dengan kolom 'race', 'gender', 'age'
        title: Judul untuk plot
        save_path: Path untuk menyimpan gambar (optional)
    """
    # Buat figure dengan 3 subplot (race, gender, age)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # 1. Distribusi Race
    race_counts = df['race'].value_counts()
    axes[0, 0].bar(range(len(race_counts)), race_counts.values, 
                   color=sns.color_palette("Set2", len(race_counts)))
    axes[0, 0].set_xticks(range(len(race_counts)))
    axes[0, 0].set_xticklabels(race_counts.index, rotation=45, ha='right')
    axes[0, 0].set_title('Distribusi Race (Ras)', fontweight='bold')
    axes[0, 0].set_ylabel('Jumlah Sampel')
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Tambahkan label nilai di atas bar
    for i, v in enumerate(race_counts.values):
        axes[0, 0].text(i, v + 50, str(v), ha='center', va='bottom')
    
    # 2. Distribusi Gender
    gender_counts = df['gender'].value_counts()
    axes[0, 1].bar(range(len(gender_counts)), gender_counts.values,
                   color=['#3498db', '#e74c3c'])
    axes[0, 1].set_xticks(range(len(gender_counts)))
    axes[0, 1].set_xticklabels(gender_counts.index)
    axes[0, 1].set_title('Distribusi Gender (Jenis Kelamin)', fontweight='bold')
    axes[0, 1].set_ylabel('Jumlah Sampel')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(gender_counts.values):
        axes[0, 1].text(i, v + 50, str(v), ha='center', va='bottom')
    
    # 3. Distribusi Age
    age_counts = df['age'].value_counts().reindex(AGE_GROUPS, fill_value=0)
    axes[1, 0].bar(range(len(age_counts)), age_counts.values,
                   color=sns.color_palette("viridis", len(age_counts)))
    axes[1, 0].set_xticks(range(len(age_counts)))
    axes[1, 0].set_xticklabels(age_counts.index, rotation=45, ha='right')
    axes[1, 0].set_title('Distribusi Age (Kelompok Umur)', fontweight='bold')
    axes[1, 0].set_ylabel('Jumlah Sampel')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(age_counts.values):
        if v > 0:
            axes[1, 0].text(i, v + 20, str(v), ha='center', va='bottom', fontsize=9)
    
    # 4. Heatmap: Race vs Age
    pivot_table = df.groupby(['race', 'age']).size().unstack(fill_value=0)
    sns.heatmap(pivot_table, annot=True, fmt='d', cmap='YlOrRd', 
                ax=axes[1, 1], cbar_kws={'label': 'Jumlah Sampel'})
    axes[1, 1].set_title('Heatmap: Race vs Age', fontweight='bold')
    axes[1, 1].set_xlabel('Age Group')
    axes[1, 1].set_ylabel('Race')
    
    plt.tight_layout()
    
    # Simpan gambar jika path diberikan
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✅ Visualisasi disimpan: {save_path}")
    
    plt.show()
    plt.close()


# =============================================================================
# FUNGSI: Predict Final Size
# =============================================================================
def predict_final_size(counts, target, strategy_config):
    """
    Memprediksi ukuran final dataset setelah balancing
    
    Args:
        counts: DataFrame jumlah sampel per kategori
        target: Target sampel per kategori
        strategy_config: Konfigurasi strategi balancing
        
    Returns:
        int: Prediksi jumlah total sampel setelah balancing
    """
    if strategy_config['use_all_available']:
        # Untuk kategori di bawah target, gunakan semua yang tersedia
        # Untuk kategori di atas target, ambil sejumlah target
        final_samples = sum([
            min(count, target) if count >= target else count 
            for count in counts['count']
        ])
    else:
        # Hanya gunakan kategori yang memiliki >= target sampel
        valid_categories = len(counts[counts['count'] >= target])
        final_samples = valid_categories * target
    
    return final_samples


# =============================================================================
# FUNGSI: Balance Dataset
# =============================================================================
def balance_dataset_smart(df, counts, target, strategy_config):
    """
    Melakukan balancing dataset berdasarkan strategi yang dipilih
    
    Args:
        df: DataFrame original
        counts: DataFrame jumlah sampel per kategori
        target: Target sampel per kategori
        strategy_config: Konfigurasi strategi
        
    Returns:
        tuple: (balanced_df, stats_dict)
    """
    print("\n⚖️  MELAKUKAN BALANCING DATASET")
    print("=" * 70)
    print(f"Strategi: {STRATEGY.upper()}")
    print(f"Deskripsi: {strategy_config['description']}")
    print(f"Target sampel per kategori: {target}")
    print(f"Gunakan semua yang tersedia: {strategy_config['use_all_available']}")
    
    # List untuk menampung data balanced
    balanced = []
    
    # Statistik balancing
    stats = {
        'categories_processed': 0,
        'categories_full': 0,      # Kategori dengan sampel >= target
        'categories_partial': 0,    # Kategori dengan sampel < target
        'categories_skipped': 0,    # Kategori yang di-skip
        'samples_used': 0
    }
    
    # Loop untuk setiap kombinasi race-gender-age
    for race in RACES:
        for gender in GENDERS:
            for age in AGE_GROUPS:
                # Filter data untuk kombinasi ini
                subset = df[
                    (df["race"] == race) &
                    (df["gender"] == gender) &
                    (df["age"] == age)
                ]
                
                stats['categories_processed'] += 1
                
                if len(subset) >= target:
                    # Kategori punya cukup sampel - ambil sejumlah target secara random
                    balanced.append(subset.sample(target, random_state=42))
                    stats['categories_full'] += 1
                    stats['samples_used'] += target
                    
                elif len(subset) > 0:
                    # Kategori punya sampel tapi kurang dari target
                    if strategy_config['use_all_available']:
                        # Gunakan semua sampel yang tersedia
                        balanced.append(subset)
                        stats['categories_partial'] += 1
                        stats['samples_used'] += len(subset)
                    else:
                        # Skip kategori ini
                        stats['categories_skipped'] += 1
                else:
                    # Tidak ada sampel untuk kategori ini
                    stats['categories_skipped'] += 1
    
    # Tampilkan statistik balancing
    print(f"\n📊 Statistik Balancing:")
    print(f"   Kategori diproses: {stats['categories_processed']}")
    print(f"   Kategori dengan sampel penuh: {stats['categories_full']}")
    print(f"   Kategori dengan sampel parsial: {stats['categories_partial']}")
    print(f"   Kategori di-skip: {stats['categories_skipped']}")
    print(f"   Total sampel digunakan: {stats['samples_used']:,}")
    
    # Gabungkan semua data balanced
    balanced_df = pd.concat(balanced).drop_duplicates(subset="file").reset_index(drop=True)
    
    return balanced_df, stats


# =============================================================================
# FUNGSI: Show Strategy Comparison
# =============================================================================
def show_strategy_comparison(counts, original_size):
    """
    Menampilkan perbandingan hasil dari semua strategi balancing
    
    Args:
        counts: DataFrame jumlah sampel per kategori
        original_size: Ukuran dataset original
    """
    print("\n" + "=" * 70)
    print("📊 PERBANDINGAN STRATEGI BALANCING")
    print("=" * 70)
    
    print(f"\nDataset Original: {original_size:,} sampel\n")
    print(f"{'Strategi':<12} {'Target':<8} {'Final Size':<12} {'Reduction':<12} {'Balance Quality'}")
    print("-" * 70)
    
    # Loop untuk setiap strategi
    for strategy_name, config in BALANCING_STRATEGIES.items():
        # Hitung target untuk strategi ini
        target = calculate_target_samples(counts, strategy_name)
        
        # Prediksi ukuran final
        final_size = predict_final_size(counts, target, config)
        
        # Hitung persentase pengurangan
        reduction_pct = ((original_size - final_size) / original_size) * 100
        
        # Estimasi kualitas balance
        if strategy_name == 'strict':
            quality = "Perfect"
        elif strategy_name == 'smart':
            quality = "Good"
        elif strategy_name == 'moderate':
            quality = "Fair"
        else:
            quality = "Variable"
        
        # Tampilkan hasil
        print(f"{strategy_name:<12} {target:<8} {final_size:<12,} {reduction_pct:>6.1f}%      {quality}")
    
    # Rekomendasi
    print("\n💡 Rekomendasi:")
    print("   • Untuk AKURASI MAKSIMAL: Gunakan 'smart' atau 'aggressive'")
    print("   • Untuk BIAS MINIMAL: Gunakan 'strict'")
    print("   • Untuk BALANCE: Gunakan 'moderate'")
    print("\n   ⚠️  Dengan dataset kecil (~2700 sampel), gunakan data augmentation!")
    print("   🚀 SOLUSI: Augmentasi agresif + Transfer Learning")


# =============================================================================
# FUNGSI: Visualize Comparison
# =============================================================================
def visualize_comparison(df_before, df_after, save_path=None):
    """
    Membuat visualisasi perbandingan sebelum dan sesudah balancing
    
    Args:
        df_before: DataFrame sebelum balancing
        df_after: DataFrame sesudah balancing
        save_path: Path untuk menyimpan gambar
    """
    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle('Perbandingan: Sebelum vs Sesudah Balancing', 
                 fontsize=16, fontweight='bold')
    
    # 1. Race - Before vs After
    race_before = df_before['race'].value_counts()
    race_after = df_after['race'].value_counts()
    
    x = np.arange(len(RACES))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, [race_before.get(r, 0) for r in RACES], 
                   width, label='Before', alpha=0.8, color='#e74c3c')
    axes[0, 0].bar(x + width/2, [race_after.get(r, 0) for r in RACES], 
                   width, label='After', alpha=0.8, color='#27ae60')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(RACES, rotation=45, ha='right')
    axes[0, 0].set_title('Race Distribution', fontweight='bold')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # 2. Race - Pie Chart After
    axes[0, 1].pie([race_after.get(r, 0) for r in RACES], 
                   labels=RACES, autopct='%1.1f%%',
                   colors=sns.color_palette("Set2", len(RACES)))
    axes[0, 1].set_title('Race Distribution After Balancing', fontweight='bold')
    
    # 3. Gender - Before vs After
    gender_before = df_before['gender'].value_counts()
    gender_after = df_after['gender'].value_counts()
    
    x = np.arange(len(GENDERS))
    axes[1, 0].bar(x - width/2, [gender_before.get(g, 0) for g in GENDERS], 
                   width, label='Before', alpha=0.8, color='#e74c3c')
    axes[1, 0].bar(x + width/2, [gender_after.get(g, 0) for g in GENDERS], 
                   width, label='After', alpha=0.8, color='#27ae60')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(GENDERS)
    axes[1, 0].set_title('Gender Distribution', fontweight='bold')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].legend()
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # 4. Gender - Pie Chart After
    axes[1, 1].pie([gender_after.get(g, 0) for g in GENDERS], 
                   labels=GENDERS, autopct='%1.1f%%',
                   colors=['#3498db', '#e74c3c'])
    axes[1, 1].set_title('Gender Distribution After Balancing', fontweight='bold')
    
    # 5. Age - Before vs After
    age_before = df_before['age'].value_counts().reindex(AGE_GROUPS, fill_value=0)
    age_after = df_after['age'].value_counts().reindex(AGE_GROUPS, fill_value=0)
    
    x = np.arange(len(AGE_GROUPS))
    axes[2, 0].bar(x - width/2, age_before.values, 
                   width, label='Before', alpha=0.8, color='#e74c3c')
    axes[2, 0].bar(x + width/2, age_after.values, 
                   width, label='After', alpha=0.8, color='#27ae60')
    axes[2, 0].set_xticks(x)
    axes[2, 0].set_xticklabels(AGE_GROUPS, rotation=45, ha='right')
    axes[2, 0].set_title('Age Distribution', fontweight='bold')
    axes[2, 0].set_ylabel('Count')
    axes[2, 0].legend()
    axes[2, 0].grid(axis='y', alpha=0.3)
    
    # 6. Statistik Summary
    axes[2, 1].axis('off')
    
    summary_text = f"""
    STATISTIK BALANCING
    {'='*40}
    
    BEFORE:
    • Total Samples: {len(df_before):,}
    • Unique Categories: {len(df_before.groupby(['race','gender','age']))}
    
    AFTER:
    • Total Samples: {len(df_after):,}
    • Unique Categories: {len(df_after.groupby(['race','gender','age']))}
    
    REDUCTION:
    • Samples Removed: {len(df_before) - len(df_after):,}
    • Reduction Rate: {((len(df_before)-len(df_after))/len(df_before)*100):.1f}%
    
    BALANCE QUALITY:
    • Min per category: {df_after.groupby(['race','gender','age']).size().min()}
    • Max per category: {df_after.groupby(['race','gender','age']).size().max()}
    • Imbalance ratio: {df_after.groupby(['race','gender','age']).size().max() / df_after.groupby(['race','gender','age']).size().min():.2f}:1
    """
    
    axes[2, 1].text(0.1, 0.5, summary_text, fontsize=11, 
                    family='monospace', verticalalignment='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"   ✅ Comparison plot disimpan: {save_path}")
    
    plt.show()
    plt.close()


# =============================================================================
# FUNGSI UTAMA: Main
# =============================================================================
def main():
    """Fungsi utama untuk menjalankan proses balancing"""
    
    print("=" * 70)
    print("FAIRFACE DATASET BALANCING DENGAN VISUALISASI")
    print("=" * 70)
    
    # =========================================================================
    # 1. VALIDASI PATH
    # =========================================================================
    print("\n🔍 Validating paths...")
    
    if not os.path.exists(CSV_PATH):
        print(f"❌ CSV file not found: {CSV_PATH}")
        return False
    print(f"✅ CSV file found")
    
    if not os.path.exists(BASE_DIR):
        print(f"❌ Base directory not found: {BASE_DIR}")
        return False
    print(f"✅ Base directory found")
    
    # =========================================================================
    # 2. LOAD DATA
    # =========================================================================
    print("\n📥 Loading data...")
    df = pd.read_csv(CSV_PATH)
    print(f"✅ Loaded {len(df):,} samples")
    
    # Fix path separators
    df['file'] = df['file'].str.replace('/', os.sep, regex=False)
    if os.sep == '\\':
        df['file'] = df['file'].str.replace('\\\\', '\\', regex=False)
    print(f"✅ Path separators fixed")

    # Map labels jika masih integer
    print("\n🔄 Mapping labels...")
    if pd.api.types.is_numeric_dtype(df['race']):
        df['race'] = df['race'].map(RACE_MAP)
        print("   ✓ Mapped race labels")
    
    if pd.api.types.is_numeric_dtype(df['gender']):
        df['gender'] = df['gender'].map(GENDER_MAP)
        print("   ✓ Mapped gender labels")

    if pd.api.types.is_numeric_dtype(df['age']):
        df['age'] = df['age'].map(AGE_MAP)
        print("   ✓ Mapped age labels")
    
    # =========================================================================
    # 3. VISUALISASI DISTRIBUSI AWAL
    # =========================================================================
    print("\n📊 Creating distribution visualization (BEFORE balancing)...")
    viz_before_path = os.path.join(VIZ_DIR, 'distribution_before_balancing.png')
    visualize_distribution(df, "Dataset Distribution - BEFORE Balancing", viz_before_path)
    
    # =========================================================================
    # 4. ANALISIS DISTRIBUSI
    # =========================================================================
    counts, stats = analyze_category_distribution(df)
    
    # =========================================================================
    # 5. PERBANDINGAN STRATEGI
    # =========================================================================
    show_strategy_comparison(counts, len(df))
    
    # =========================================================================
    # 6. APPLY STRATEGI YANG DIPILIH
    # =========================================================================
    print("\n" + "=" * 70)
    print(f"APPLYING STRATEGY: {STRATEGY.upper()}")
    print("=" * 70)
    
    strategy_config = BALANCING_STRATEGIES[STRATEGY]
    target = calculate_target_samples(counts, STRATEGY)
    
    print(f"\nTarget samples per category: {target}")
    
    # Prediksi ukuran final
    predicted_size = predict_final_size(counts, target, strategy_config)
    reduction_pct = ((len(df) - predicted_size) / len(df)) * 100
    
    print(f"Predicted final size: {predicted_size:,} samples")
    print(f"Reduction: {reduction_pct:.1f}%")
    
    # Warning jika dataset akan sangat kecil
    if predicted_size < 5000:
        print(f"\n⚠️  WARNING: Final dataset akan KECIL ({predicted_size:,} samples)")
        print(f"   Ini bisa menyebabkan AKURASI RENDAH!")
        print(f"\n   Rekomendasi:")
        print(f"   1. Gunakan 'aggressive' atau 'smart' strategy")
        print(f"   2. Enable AGGRESSIVE data augmentation")
        print(f"   3. Gunakan transfer learning (EfficientNet/ResNet)")
        print(f"   4. Pertimbangkan class weighting sebagai alternatif")
        
        response = input("\n   Continue dengan strategi ini? (yes/no): ")
        if response.lower() != 'yes':
            print("   Balancing cancelled.")
            return False
    
    # =========================================================================
    # 7. PROSES BALANCING
    # =========================================================================
    balanced_df, balance_stats = balance_dataset_smart(df, counts, target, strategy_config)
    
    # =========================================================================
    # 8. VALIDASI KUALITAS BALANCE
    # =========================================================================
    print("\n🔍 Validating balance quality...")
    
    final_counts = balanced_df.groupby(["race", "gender", "age"]).size()
    
    print(f"\nFinal distribution:")
    print(f"  Min per category: {final_counts.min()}")
    print(f"  Max per category: {final_counts.max()}")
    print(f"  Median per category: {int(final_counts.median())}")
    print(f"  Mean per category: {final_counts.mean():.1f}")
    
    final_imbalance = final_counts.max() / final_counts.min() if final_counts.min() > 0 else float('inf')
    print(f"\nFinal imbalance ratio: {final_imbalance:.2f}:1")
    
    if final_imbalance <= 2:
        print("✅ Excellent balance!")
    elif final_imbalance <= 3:
        print("✅ Good balance")
    elif final_imbalance <= 5:
        print("⚠️  Acceptable balance")
    else:
        print("⚠️  Poor balance - consider different strategy")
    
    # =========================================================================
    # 9. VISUALISASI SETELAH BALANCING
    # =========================================================================
    print("\n📊 Creating distribution visualization (AFTER balancing)...")
    viz_after_path = os.path.join(VIZ_DIR, 'distribution_after_balancing.png')
    visualize_distribution(balanced_df, "Dataset Distribution - AFTER Balancing", viz_after_path)
    
    # =========================================================================
    # 10. VISUALISASI PERBANDINGAN
    # =========================================================================
    print("\n📊 Creating comparison visualization...")
    viz_comparison_path = os.path.join(VIZ_DIR, 'comparison_before_after.png')
    visualize_comparison(df, balanced_df, viz_comparison_path)
    
    # =========================================================================
    # 11. SAVE BALANCED DATASET
    # =========================================================================
    print(f"\n💾 Saving balanced dataset to: {OUTPUT_CSV}")
    balanced_df.to_csv(OUTPUT_CSV, index=False)
    file_size = os.path.getsize(OUTPUT_CSV) / (1024 * 1024)
    print(f"✅ File saved ({file_size:.2f} MB)")
    
    # =========================================================================
    # 12. FINAL REPORT
    # =========================================================================
    print("\n" + "=" * 70)
    print("✅ BALANCING COMPLETE")
    print("=" * 70)
    
    print(f"\n📊 Summary:")
    print(f"  Strategy used: {STRATEGY}")
    print(f"  Original samples: {len(df):,}")
    print(f"  Balanced samples: {len(balanced_df):,}")
    print(f"  Reduction: {len(df) - len(balanced_df):,} samples ({reduction_pct:.1f}%)")
    
    print(f"\n📊 Per-race distribution:")
    for race in RACES:
        count = len(balanced_df[balanced_df['race'] == race])
        pct = (count / len(balanced_df)) * 100
        print(f"  {race:<20}: {count:>6,} ({pct:>5.1f}%)")
    
    print(f"\n📊 Per-gender distribution:")
    for gender in GENDERS:
        count = len(balanced_df[balanced_df['gender'] == gender])
        pct = (count / len(balanced_df)) * 100
        print(f"  {gender:<20}: {count:>6,} ({pct:>5.1f}%)")
    
    print(f"\n📊 Visualizations saved:")
    print(f"  • Before: {viz_before_path}")
    print(f"  • After: {viz_after_path}")
    print(f"  • Comparison: {viz_comparison_path}")
    
    return True

# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    try:
        success = main()
        if success:
            print("\n🎉 Ready for training!")
            print("\n📝 Next steps:")
            print("   1. python train.py")
            print("   2. Monitor training di TensorBoard")
            print("   3. python evaluate.py")
            sys.exit(0)
        else:
            print("\n❌ Balancing failed.")
            sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)