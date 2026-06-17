# Pipeline Overview: Detailed Technical Description

## Clinical Context

This pipeline processes multi-parametric MRI (mpMRI) data from **93 prostate cancer patients** at Dongfang Hospital for lymph node metastasis prediction. The imaging protocol includes three MRI sequences:

- **T2-weighted (T2)**: High-resolution anatomical imaging, small field-of-view (FOV), typically 512×512 matrix
- **Diffusion-weighted imaging (DWI)**: Functional imaging reflecting water molecule diffusion, large FOV, typically 256×256 matrix
- **Apparent diffusion coefficient (ADC)**: Quantitative map derived from DWI, same large FOV as DWI

The clinical endpoint is **lymph node metastasis (LNM) status**, determined by post-surgical pathology.

---

## Complete Data Flow

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                            │
│  RAW DICOM DATA                                                            │
│  ├── T2_ORI/    (127 patient folders, each containing .dcm slices)         │
│  ├── DWI_ORI/   (117 patient folders)                                      │
│  └── ADC_ORI/   (105 patient folders)                                      │
│                                                                            │
│  Step 1 ─── DICOM → NIfTI Conversion                                       │
│  ├── SimpleITK reads DICOM series, sorts by Instance Number               │
│  ├── Extracts Patient ID (0010,0020) and Date (0008,0020) from DICOM tags │
│  ├── Outputs: {PatientID}_{Date}.nii.gz                                    │
│  └──→ T2_niigz/ (127), DWI_niigz/ (117), ADC_niigz/ (104)               │
│                                                                            │
│  Step 2 ─── Cohort Filtering (Set Intersection)                            │
│  ├── Finds filenames common to all 3 modality directories                 │
│  ├── Reduces to patients with COMPLETE mpMRI data                          │
│  └──→ T2_niigz_common/ (93), DWI_niigz_common/ (93), ADC_niigz/ (93)    │
│                                                                            │
│  ┌───── Two alternative paths from here ─────┐                            │
│  │                                             │                            │
│  │  PATH A: Without Registration               │  PATH B: With Registration │
│  │  (direct FOV alignment)                     │  (recommended)             │
│  │                                             │                            │
│  │  Step 4 (direct)                            │  Step 3                    │
│  │  align_fov_by_crop.py                       │  Register DWI/ADC → T2    │
│  │  Method: 'both'                             │  using BSpline resampling │
│  │  (crop + resample to 512×512)               │  → DWI_reg_image/         │
│  │                                             │  → ADC_reg_image/         │
│  │                                             │                            │
│  │                                             │  Step 2 (repeat)          │
│  │                                             │  Find common files        │
│  │                                             │  after registration       │
│  │                                             │                            │
│  │                                             │  Step 4                   │
│  │                                             │  align_fov_by_crop.py     │
│  │                                             │  Method: 'both'           │
│  │                                             │                            │
│  └─────────────────────────────────────────────┘                            │
│                                                                            │
│  ──→ *_common_crop/ directories (FOV-aligned, 512×512 in-plane)           │
│                                                                            │
│  Step 5 ─── Label Remapping                                                │
│  ├── Original nnUNet masks may have 3-class or 5-class labels             │
│  ├── Remap to binary masks: background (0) vs. tumor (1)                  │
│  ├── Option A: {1→0, 3→1} for 3-class masks                               │
│  ├── Option B: {3→0, 4→0, 5→0} for 5-class masks                          │
│  └──→ MASK_t_j/ or MASK_2_qt/                                             │
│                                                                            │
│  Step 6 ─── nnUNet Preprocessing                                           │
│  ├── Resample to target voxel: 0.39 × 0.39 × 3.0 mm                       │
│  │   (cubic for images, nearest-neighbor for masks)                        │
│  ├── Crop ROI around prostate + 15 mm margin                              │
│  │   (bounding box from mask, fallback: center crop 70%)                  │
│  ├── Resize to 128 × 128 × 32                                             │
│  ├── Update affine matrix with target spacing                              │
│  └──→ pre_two_label_1300/                                                 │
│       ├── T2/   (93 .nii.gz files, 128×128×32)                            │
│       ├── DWI/  (93 .nii.gz files)                                         │
│       ├── ADC/  (93 .nii.gz files)                                         │
│       └── MASK/ (93 .nii.gz files)                                         │
│                                                                            │
│  Step 7 ─── nnUNet Segmentation (External Tool)                           │
│  ├── Train nnUNet model on preprocessed data                               │
│  ├── Run inference on test set                                             │
│  └──→ Segmentation masks (labels: 0=bg, 1=prostate, 2=tumor)             │
│                                                                            │
│  Step 8 ─── Quantitative Metrics Extraction                                │
│  ├── Read segmentation mask + clinical Excel                               │
│  ├── Compute 7 imaging biomarkers per patient                              │
│  ├── Merge metrics into clinical spreadsheet                               │
│  └──→ clinical_data_processed.xlsx                                        │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## Detailed Step Descriptions

### Step 1: DICOM to NIfTI Conversion

**Technical details:**
- Uses `SimpleITK.ImageSeriesReader.GetGDCMSeriesFileNames()` to discover all DICOM slices in a patient folder
- Reads DICOM metadata tags:
  - `(0010,0020)` — Patient ID → used in output filename
  - `(0008,0020)` — Acquisition Date → used in output filename
  - `(0020,0013)` — Instance Number → used for slice ordering
- Slices are sorted by Instance Number in descending order (axial head-to-foot)
- Output saved as `.nii.gz` (compressed NIfTI) with filename `{PatientID}_{Date}.nii.gz`

**Why this matters:** Different PACS systems may store DICOM files with inconsistent naming conventions. Extracting the true Patient ID from DICOM tags ensures correct patient identification and prevents mismatches.

### Step 2: Cohort Filtering

**Technical details:**
- Computes the set intersection of filenames across `ADC_niigz`, `T2_niigz`, and `DWI_niigz`
- Copies common files to `*_niigz_common` directories
- Patients without complete 3-modality data are excluded

**Why this matters:** Downstream prediction models require all three modalities per patient. Missing DWI or ADC data for a patient would create incomplete feature vectors.

### Step 3: Spatial Registration

**Technical details:**
- DWI and ADC images are registered to T2 space using `SimpleITK.ResampleImageFilter`
- Identity transform with BSpline interpolation (3rd order) for images
- Nearest-neighbor interpolation for label masks
- The reference image (T2) defines the target grid: size, spacing, origin, and direction

**Why this matters:** T2, DWI, and ADC images may have different voxel grids (origin, spacing, direction). Registration ensures they share the same physical coordinate system, which is critical for:
1. Multi-channel input to nnUNet
2. Accurate ROI cropping based on T2 masks
3. Consistent feature extraction

### Step 4: FOV Alignment

**Technical details:**
- T2 images typically have a small FOV (512×512 matrix, ~160mm coverage)
- DWI/ADC images typically have a large FOV (256×256 matrix, ~250mm coverage)
- The `both` method (recommended) first crops the large-FOV images to the approximate extent of the small-FOV, then resamples all images to a unified 512×512 in-plane size
- Crop calculation: physical center alignment — the crop region matches the T2 physical extent centered at the DWI/ADC center
- Mask images use nearest-neighbor interpolation and label enforcement (only labels 0,1,2,3 allowed)

**Three methods compared:**

| Method | Pros | Cons |
|--------|------|------|
| `crop_center` | Preserves original resolution of T2 | DWI/ADC may lose peripheral anatomy |
| `resample_dwi` | Simple, no cropping | Resolution mismatch may affect features |
| `both` | Balanced: crop removes irrelevant anatomy, resample unifies resolution | Two-step process, slight resolution change for T2 |

### Step 5: Label Remapping

**Technical details:**
- Original nnUNet output may have 3-class labels (0=background, 1=prostate, 3=tumor) or 5-class labels (0-5 including seminal vesicles and other structures)
- For binary prediction tasks, we remap to: 0=background/benign, 1=tumor
- Two common schemes:
  - `{1→0, 3→1}`: Prostate gland becomes background, tumor becomes foreground
  - `{3→0, 4→0, 5→0}`: Non-tumor structures become background, keeping labels 0,1,2

**Why this matters:** The prediction task (lymph node metastasis) requires tumor-specific features. Including prostate gland tissue in the foreground class would dilute tumor signal.

### Step 6: nnUNet Preprocessing

**Technical details:**
- **Resample**: `scipy.ndimage.zoom` with factors `original_voxel / target_voxel`
  - Cubic interpolation (order=3) for T2, DWI, ADC
  - Nearest-neighbor interpolation (order=0) for MASK
- **ROI cropping**: Bounding box from mask with 15mm expansion in all directions
  - If no mask ROI found (empty mask), fallback to center crop (70% of image)
- **Resize**: `scipy.ndimage.zoom` with factors `target_size / cropped_size`
- **Affine update**: New affine matrix preserves target voxel spacing in header
- **Multi-threaded**: `concurrent.futures.ThreadPoolExecutor` with configurable workers

**Parameter rationale:**
- Voxel spacing (0.39, 0.39, 3.0 mm): Matches the typical acquisition resolution of T2 prostate MRI
- Image size (128, 128, 32): Compact enough for efficient nnUNet training while preserving anatomical detail
- 15mm margin: Ensures full prostate coverage including peripheral zone and potential extracapsular extension

### Step 7: nnUNet Segmentation

**Not included in this repository** — uses the standard [nnUNet v2](https://github.com/MIC-DKFZ/nnUNet) pipeline.

**Setup notes:**
- Organize preprocessed data into nnUNet dataset format (Task folder with imagesTr, labelsTr, imagesTs)
- Configure dataset.json with modality information (T2=0, DWI=1, ADC=2)
- Run `nnUNetv2_plan_and_preprocess`, then `nnUNetv2_train`
- Expected output labels: 0=background, 1=prostate gland, 2=tumor

### Step 8: Quantitative Metrics Extraction

**Seven imaging biomarkers:**

#### 1. Prostate Volume (cm³)
```python
prostate_gland_mask = np.isin(mask_data, [1, 2])  # labels 1 (prostate) + 2 (tumor)
volume_mm3 = np.sum(prostate_gland_mask) * voxel_volume
volume_cm3 = volume_mm3 / 1000
```
The entire prostate gland volume, including both benign tissue and tumor.

#### 2. PSA Density
```python
psa_density = psa_value / prostate_volume_cm3
```
PSA normalized by prostate volume. Higher PSA density correlates with more aggressive disease.

#### 3. Tumor Volume (cm³)
```python
lesion_mask = (mask_data == 2).astype(np.uint8)  # label 2 only
```
Total volume of all tumor foci combined.

#### 4. Tumor Max Diameter (mm)
```python
max_diameter = max(prop.major_axis_length for prop in regionprops(labeled_mask))
```
The longest axis of the largest connected tumor component, approximating maximum tumor extent.

#### 5. Tumor Count
```python
labeled_mask, num_lesions = label(lesion_mask_data, return_num=True)
```
Number of separate connected tumor foci (multifocality indicator).

#### 6. Tumor Max Area (mm²)
```python
# Maximum cross-sectional area across z-slices for the largest lesion
for z_slice in unique_z_slices:
    slice_area = voxel_count * voxel_volume^(2/3)
max_area = max(all_slice_areas)
```
The largest single-slice tumor area, reflecting the most aggressive cross-section.

#### 7. Tumor to Capsule Distance (mm)
```python
# Minimum 3D Euclidean distance from tumor to background
distance_map = distance_transform_edt(~background_mask, sampling=voxel_spacing)
min_distance = np.min(distance_map[lesion_mask])
```
**Clinical significance**: This metric approximates the distance from the tumor edge to the prostate capsule (boundary between prostate and surrounding tissue). A smaller distance indicates higher risk of **extracapsular extension (ECE)**, which is a key pathological feature associated with lymph node metastasis.

The computation uses `scipy.ndimage.distance_transform_edt` (Euclidean Distance Transform) with physical voxel spacing to yield a true 3D distance in millimeters.

---

## Data Scale Summary

| Stage | Patient Count | Notes |
|-------|--------------|-------|
| Raw DICOM (T2) | 127 | Most complete modality |
| Raw DICOM (DWI) | 117 | Some patients missing DWI |
| Raw DICOM (ADC) | 105 | Some patients missing ADC |
| After cohort filtering | 93 | Complete mpMRI for all 3 modalities |
| Segmentation masks | 93 | One mask per patient |
| Clinical spreadsheet | 93 | With pathology-confirmed LNM status |

---

## Mask Label Definitions

| Label Scheme | 0 | 1 | 2 | 3 | 4 | 5 |
|-------------|---|---|---|---|---|---|
| 3-class (nnUNet output) | Background | Prostate | — | Tumor | — | — |
| 5-class (nnUNet output) | Background | Prostate | Tumor | Seminal vesicle | Other | Other |
| 2-class (remapped) | Background | — | Tumor | — | — | — |

**Note**: The exact label scheme depends on nnUNet task configuration. The 3-class scheme uses an unconventional mapping where label 3 represents tumor (nnUNet assigns labels sequentially; if only prostate and tumor are segmented, they may be labels 1 and 3 with label 2 unused).

---

## Software Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| SimpleITK | ≥2.1 | DICOM I/O, registration, resampling |
| nibabel | ≥3.2 | NIfTI I/O, affine manipulation |
| scipy | ≥1.7 | Resampling (zoom), distance transform (EDT) |
| scikit-image | ≥0.18 | Connected components (label), regionprops |
| pandas | ≥1.3 | Clinical data I/O and manipulation |
| numpy | ≥1.21 | Array operations |
| tqdm | ≥4.62 | Progress tracking |
| openpyxl | ≥3.0 | Excel file I/O |
