# Prediksi Keberlanjutan Repositori Open-Source Python Machine Learning di GitHub Menggunakan GraphSAGE pada Graf Hybrid

**Permasalahan Graf:** *Node Prediction* (Klasifikasi Biner: `Active = 1` vs. `Stale = 0`)

---

## Ringkasan Proyek

Banyak repositori Python Machine Learning di GitHub berhenti terawat (*stale*) meskipun memiliki ratusan hingga ribuan *stars*. Proyek ini membangun dataset mandiri dari GitHub REST API secara bebas kebocoran data (*anti-leakage*), membentuk **Graf Hybrid** berbasis relasi kontributor bersama (`CO_CONTRIB`) dan kesamaan topik spesifik (`SHARED_TOPIC`), lalu mengevaluasi **MLP (Baseline Tabular)**, **GraphSAGE**, dan **WeightedGraphSAGE** dengan skema *Full-Batch Transductive Learning* (`60/20/20`).

### Spesifikasi Data & Graf Hybrid
- **Dataset berlabel (`data/repos_labeled.csv`):** `1.844` repositori (`62–1.490` stars), `499` Active (`27,06%`) vs. `1.345` Stale (`72,94%`). Kolom `pushed_at` dan `archived` dihapus langsung setelah pelabelan.
- **Graf Hybrid (`data/edges_hybrid_clean.csv`):** `1.033` simpul terhubung (`56,0%`), `2.328` busur tak berarah (`1.633` `CO_CONTRIB` bobot `2,0x`, `606` `SHARED_TOPIC` bobot `0,5x`, `89` `BOTH`), *sparsity* `99,56%`, *avg degree* `4,51`, LCC `733` simpul (`71,0%`), dan *Edge Homophily* `68,90%` (di atas *random baseline* `58,30%`).
- **Fitur Simpul (`32` dimensi, di-fit hanya pada `train_mask`):** `7` numerik (`log1p` + `StandardScaler`), `9` kategorikal/boolean (termasuk Top-5 lisensi dari `train_mask`), dan `16` teks (`TfidfVectorizer` + `TruncatedSVD`).

---

## Ringkasan Hasil Evaluasi

### 1. Evaluasi Utama 1-Split (3 Random Seed: `42, 43, 44`), Uji Missing Value & Ablasi Umur

| Model | Test Macro-F1 (Imputasi `""`) | Test ROC-AUC (Imputasi `""`) | Test Macro-F1 (Hapus Missing `description`) | Test Macro-F1 (Tanpa `repo_age_days`) |
|---|---:|---:|---:|---:|
| **MLP (Baseline)** | `0,7596 ± 0,0012` | `0,8713 ± 0,0047` | `0,7487` | `0,7402` |
| **GraphSAGE (Standar)** | `0,7479 ± 0,0144` | `0,8442 ± 0,0108` | `0,7535` | `0,7123` |
| **WeightedGraphSAGE** | `0,7582 ± 0,0131` | `0,8535 ± 0,0076` | **`0,7689`** | `0,6978` |

### 2. Evaluasi Stabilitas *Repeated Stratified 5-Split* (`5 split × 3 seed = 15 run/model`, Anti-Leakage Fit Ulang Penuh)

| Model | Test Macro-F1 (Mean ± Std) | F1 (Val-Thresh) | Test ROC-AUC (Mean ± Std) | Test Accuracy |
|---|---:|---:|---:|---:|
| **MLP (Baseline)** | `0,7734 ± 0,0176` | `0,7739` | `0,8652 ± 0,0218` | `81,00%` |
| **GraphSAGE (Standar)** | `0,7585 ± 0,0175` | `0,7573` | `0,8472 ± 0,0138` | `79,10%` |
| **WeightedGraphSAGE** | `0,7572 ± 0,0250` | `0,7596` | `0,8466 ± 0,0093` | `79,23%` |
| **WeightedGraphSAGE + log1p** | **`0,7629 ± 0,0232`** | `0,7561` | **`0,8479 ± 0,0112`** | **`79,77%`** |
| **WeightedGraphSAGE + ResL2** | `0,7617 ± 0,0233` | `0,7630` | `0,8464 ± 0,0128` | `79,36%` |

- **Uji Signifikansi (*Paired t-test* lintas 5 split, `WeightedGraphSAGE + log1p` vs. `MLP`):** `t = -1,623`, `p = 0,1799 > 0,05` (secara statistik setara, dengan varians ROC-AUC GNN lebih stabil).
- **Analisis Error 4 Kuadran (`Test = 207`, Seed 42):** `Sama Benar` `156` repo (`avg degree 4,27`, tetangga sekelas `77,2%`), `GNN Menang` `13` repo (`avg degree 6,46`, tetangga sekelas `76,8%`), `MLP Menang` `11` repo (`avg degree 3,27`, tetangga sekelas `50,0%`), `Sama Salah` `27` repo (`avg degree 4,00`, tetangga sekelas `55,5%`).
- ***Permutation Feature Importance* (`WeightedGraphSAGE + log1p`):** `[Struktur Graf / Edges]` menempati peringkat **#3** (`-0,0621` Macro-F1 saat diacak), tepat di bawah `num_num_contributors` (`-0,1263`) dan `num_repo_age_days` (`-0,0825`).

---

## Struktur Repositori

```text
pyml-repo-gnn/
├── 01_scraping_github_gsd26.ipynb          # Akuisisi data GitHub REST API & pelabelan awal
├── 02_eda_graph_gsd26_awal.ipynb           # Eksplorasi awal (jejak pengerjaan)
├── 02_eda_graph_gsd26_baru.ipynb           # EDA tabular awal
├── 02b_neo4j_viz_and_graph_b.ipynb         # Uji parameter graf & visualisasi Neo4j
├── 02c_eda_graf_hybrid_gsd26.ipynb         # EDA struktur graf hybrid awal
├── 03_gnn_experiments_gsd26.ipynb          # Eksperimen pemodelan awal
├── pipeline_eda_gnn.ipynb                  # Notebook final lengkap: EDA, ENA, Preprocessing, Modeling, 5-Split, Error & Permutation Importance
├── data/
│   ├── repos_raw.csv                       # Data mentah hasil scraping
│   ├── contributors_raw.csv                # Top-30 kontributor non-bot per repositori
│   ├── repos_labeled.csv                   # Dataset berlabel anti-leakage (1.844 x 18)
│   ├── edges_cocontributor.csv             # Busur kontributor bersama
│   ├── edges_hybrid_clean.csv              # Busur Graf Hybrid bersih (CO_CONTRIB, SHARED_TOPIC, BOTH)
│   ├── graph_preprocessed.pt               # Tensor graf anti-leakage siap latih
│   └── preprocessed_meta.json              # Metadata fitur & bobot kelas
└── outputs/
    ├── eda_clean/                          # Visualisasi EDA tabular & graf bersih
    ├── laporan_kemajuan/                   # Graf Full, 3 skenario sampel graf, diagram ontologi & arsitektur
    └── modeling_clean/                     # Hasil CSV & kurva evaluasi (1-split, tuning, 5-split, ablasi, error kuadran & permutation importance)
```

---

## Cara Menjalankan

1. Buka notebook final (`pipeline_eda_gnn.ipynb`) di Google Colab atau Jupyter.
2. Jalankan seluruh sel secara berurutan; dependensi `torch_geometric` akan terpasang otomatis pada Bagian 5.

---

## Referensi Utama
1. Coelho et al. (2020) — *Information and Software Technology* (Elsevier), `https://doi.org/10.1016/j.infsof.2020.106274`
2. Xiao et al. (2021) — *Machine Vision and Applications* (Springer), `https://doi.org/10.1007/s00138-021-01251-0`
3. *Neurocomputing* Vol. 502 (2022) — `https://doi.org/10.1016/j.neucom.2022.05.073`
4. Alami et al. (2024) — *Empirical Software Engineering* (Springer), `https://doi.org/10.1007/s10664-024-10529-6`
