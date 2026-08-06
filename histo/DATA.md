# Histopathology data — download & preprocessing

The histopathology track evolves a **MIL aggregator** on top of **frozen UNI
patch embeddings**. It does *not* read whole-slide images (WSIs) directly:
every slide is represented by a pre-extracted tensor of patch features. You
therefore reproduce the data in two steps — download the WSIs, then extract UNI
features — after which the evolution loop runs on the features alone.

The three cohorts and their exact train/validation/test folds are fixed by the
bundled split files in [`labels/`](labels), following Shi et al.:

| Cohort        | Task              | Classes    | Slides (train/val/test) | Split file |
|---------------|-------------------|------------|-------------------------|------------|
| TCGA-BRCA     | Breast subtyping  | IDC / ILC  | 794 / 95 / 234          | `labels/tcga_brca_labels.csv` |
| TCGA-NSCLC    | Lung subtyping    | LUAD / LUSC| 739 / 156 / 157         | `labels/tcga_nsclc_labels.csv` |
| CPTAC-NSCLC   | Lung subtyping    | LUAD / LUSC| 1505 / 316 / 325        | `labels/cptac_nsclc_labels.csv` |

Each split file has columns `case, slide, label, fold`. The `slide` column is
the exact slide identifier you must download and, later, the basename of its
feature file (`<slide>.pt`).

---

## Step 1 — Download the whole-slide images

**TCGA-BRCA and TCGA-NSCLC** diagnostic (DX) slides come from the NIH Genomic
Data Commons (GDC):

1. Open the [GDC Data Portal](https://portal.gdc.cancer.gov) and build a cohort
   of *Diagnostic Slide* images for `TCGA-BRCA` (and `TCGA-LUAD` + `TCGA-LUSC`
   for NSCLC), or filter directly to the `slide` barcodes listed in the split
   files.
2. Download with the [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool)
   using the manifest produced by the portal:
   ```bash
   gdc-client download -m gdc_manifest.txt -d /path/to/wsi/brca
   ```

**CPTAC-NSCLC** slides come from the CPTAC pathology imaging collection, hosted
on the [Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net)
and linked from the [Proteomic Data Commons](https://proteomic.datacommons.cancer.gov).
Download the LUAD and LUSC slides whose IDs appear in `labels/cptac_nsclc_labels.csv`.

All three cohorts are public; TCGA/CPTAC case and slide IDs are not protected
health information.

---

## Step 2 — Extract UNI patch features

Each WSI must be tiled and each tile encoded with the **UNI** foundation model
into a 1024-dimensional embedding, yielding one tensor of shape
`[num_patches, 1024]` per slide.

1. **Get UNI.** Request access to
   [`MahmoodLab/UNI`](https://huggingface.co/MahmoodLab/UNI) on Hugging Face
   (gated) — the Vision Transformer used in the paper (Chen et al., *Nature
   Medicine* 2024).
2. **Tile + encode.** We used the standard UNI preprocessing (tissue
   segmentation, ~256×256 tiles at 20× / ≈0.5 µm-px, UNI encoder). Any of the
   maintained tools produce exactly the per-slide feature tensors we need:
   - [CLAM](https://github.com/mahmoodlab/CLAM) — `create_patches_fp.py` then
     `extract_features_fp.py --model_name uni_v1`, or
   - [Trident](https://github.com/mahmoodlab/trident) — a newer, single-command
     WSI-to-features pipeline with a UNI backbone.
3. **Save one file per slide** named by its `slide` identifier:
   ```
   <slide>.pt   # torch.load(...) -> FloatTensor [num_patches, 1024]
   ```
   (If your tool writes `.h5`, convert the `features` dataset to a `.pt` tensor.)

---

## Step 3 — Arrange the features and point the loader at them

Place the per-slide feature files under one directory per cohort:

```
features/
├── brca/     <slide>.pt ...   # TCGA-BRCA
├── nsclc/    <slide>.pt ...   # TCGA-NSCLC
└── cptac/    <slide>.pt ...   # CPTAC-NSCLC
```

Then tell the loader where the `features/` root is:

```bash
export MEDEVONET_HISTO_FEATURES=/path/to/features
```

If unset, the loader defaults to `histo/features/`. The split CSVs in
`labels/` are read automatically — no configuration needed.

A slide is included only if both its label row and its `<slide>.pt` file are
present, so a partial download still runs on whatever subset is available
(numbers will differ from the paper).

---

## Step 4 — Run the evolution

```bash
cd histo
python run_evolution.py meanpool    # shared-baseline mean-pooling seed
python run_evolution.py vanilla     # vanilla self-attention seed
```

See the top-level `README.md` for provider setup (`.env`) and the
`autoresearch/` directory for the greedy-agentic baseline on the same features.
