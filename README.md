# Handwriting-Analysis

Image-based handwriting analysis for **screening support of learning-difficulty risk** in primary-school children (ages 9-12).
A photo of a child's handwriting goes in; the system cleans it into an ink-only image, measures it, and a model estimates whether the child is likely to have a learning difficulty.

> **Research prototype. Not a diagnostic tool.** Labels come from class teachers, a school counsellor and previous marks, not from clinical assessment.

Authors: Kavana S, Jeevitha N, Akash S U. Project guide: Dr. Vedhavathi N, Department of Computer Science, Vidyavardhaka College of Engineering, Mysuru.

## What is compared

| Approach | Input |
|---|---|
| Handcrafted features + Random Forest | 16 measurements (letter size, spacing, strokes, slant, baseline) |
| ResNet-50, frozen and fine-tuned | ink-only image |
| DINOv2, frozen and fine-tuned | ink-only image |
| Sanity checks | metadata-only model, shuffled-label model |

All approaches use the **same child-grouped splits**: every photo of a child stays on the same side of a split. A cross-phone test trains on the main phone and tests on two other phones.

## Repository layout

```
src/         preprocess.py, lines.py, features.py   (cleaning, line finding, 16 features)
notebooks/   Handwriting_DL_Colab_Notebook.ipynb     (all experiments; run on Google Colab with a GPU)
data/        README.md only (no images are stored here)
```

## How to run

1. Open `notebooks/Handwriting_DL_Colab_Notebook.ipynb` in Google Colab and choose a GPU runtime.
2. Put your dataset zip in Google Drive (layout in `data/README.md`) and edit the paths in the configuration cell.
3. First run with `FINE_TUNE = False` (about 5 minutes) to check everything, then with `FINE_TUNE = True`.
4. Results (tables, figure, CSV files) are written to `/content/results`.

## Data and ethics

The school images are private (children's data, collected with permission and consent) and are not in this repository. The public Mendeley dysgraphia dataset is CC BY 4.0 and must be downloaded from its source.

## Results

See the paper (link to be added after publication).

## Licence

To be decided by the authors before release.
