# Prostate MRI Lymph Node Metastasis Prediction Pipeline

A complete processing pipeline for multi-parametric MRI (mpMRI) data of prostate cancer patients, covering DICOM-to-NIfTI conversion, spatial registration, field-of-view alignment, nnUNet preprocessing, and quantitative imaging biomarker extraction for lymph node metastasis prediction.

## Overview

This pipeline was developed for a study of **93 prostate cancer patients** at Dongfang Hospital, using **T2-weighted (T2), diffusion-weighted imaging (DWI), and apparent diffusion coefficient (ADC)** MRI sequences. The goal is to extract imaging-derived features from nnUNet segmentation masks and combine them with clinical variables to predict lymph node metastasis.

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Pipeline Flow Diagram                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Step 1: DICOM Download & Conversion                               │
│  ├── Raw DICOM folders (T2_ORI, DWI_ORI, ADC_ORI)                  │
│  └──→ NIfTI volumes (T2_niigz, DWI_niigz, ADC_niigz)               │
│       [step1_dicom_to_nifti.py]                                     │
│                                                                     │
│  Step 2: Cohort Filtering                                           │
│  ├── Find intersection across T2, DWI, ADC                         │
│  └──→ Common patients (93 with all 3 modalities)                    │
│       [step2_find_common_patients.py]                               │
│                                                                     │
│  Step 3: Spatial Registration                                       │
│  ├── Register DWI & ADC to T2 space (BSpline resampling)           │
│  └──→ DWI_reg_image, ADC_reg_image                                 │
│       [step3_register_images.py]                                    │
│                                                                     │
│  Step 4: FOV Alignment                                              │
│  ├── Crop + resample to unified 512×512 in-plane size              │
│  └──→ *_common_crop directories                                     │
│       [step4_align_fov.py]                                          │
│                                                                     │
│  Step 5: Label Remapping                                            │
│  ├── Convert multi-class masks to binary (tumor vs. background)    │
│  └──→ MASK_t_j or MASK_2_qt                                        │
│       [step5_remap_labels.py]                                       │
│                                                                     │
│  Step 6: nnUNet Preprocessing                                       │
│  ├── Resample to 0.39×0.39×3.0 mm                                   │
│  ├── Crop ROI around prostate + 15mm margin                        │
│  ├── Resize to 128×128×32                                          │
│  └──→ pre_two_label_1300/ (ADC, DWI, MASK, T2)                     │
│       [step6_preprocess_for_nnunet.py]                              │
│                                                                     │
│  Step 7: nnUNet Segmentation (external)                            │
│  ├── Run nnUNet inference                                           │
│  └──→ Segmentation masks (label 0=bg, 1=prostate, 2=tumor)        │
│                                                                     │
│  Step 8: Quantitative Metrics Extraction                            │
│  ├── Prostate Volume, PSA Density, Tumor Volume                    │
│  ├── Tumor Max Diameter, Tumor Count                                │
│  ├── Tumor Max Area, Tumor to Capsule Distance                     │
│  └──→ Enhanced clinical spreadsheet                                │
│       [step7_extract_metrics.py]                                    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

## Pipeline Steps

### Step 1: DICOM to NIfTI Conversion

**Script**: `step1_dicom_to_nifti.py`

Converts raw DICOM series folders into 3D NIfTI volumes using SimpleITK. Patient ID and acquisition date are extracted from DICOM tags (0010,0020) and (0008,0020) to form output filenames: `{PatientID}_{AcquisitionDate}.nii.gz`. Slices are sorted by instance number before volume assembly.

Run separately for each modality:
```bash
python step1_dicom_to_nifti.py  # Edit DICOM_ROOT_FOLDER and OUTPUT_ROOT_FOLDER for each modality
```

### Step 2: Find Common Patients

**Script**: `step2_find_common_patients.py`

Computes the set intersection of filenames across T2, DWI, and ADC directories. Only patients with complete mpMRI data (all three modalities) are retained. This reduces the cohort from 127/117/104 to **93 patients**.

```bash
python step2_find_common_patients.py
```

### Step 3: Register DWI/ADC to T2 Space

**Script**: `step3_register_images.py`

Registers DWI and ADC images to T2-weighted image space using SimpleITK resampling with BSpline interpolation and identity transform. This ensures spatial alignment across modalities. Also includes a bounding-box crop utility with configurable margin.

```bash
python step3_register_images.py
```

**Note**: After registration, re-run Step 2 on the registered images to find the common file set.

### Step 4: FOV Alignment

**Script**: `step4_align_fov.py`

T2 images have a small FOV (512×512) while DWI/ADC images have a large FOV (256×256). This script unifies them using three methods:

| Method | Description |
|--------|-------------|
| `crop_center` | Crop the center region of large-FOV images to match small-FOV |
| `resample_dwi` | Directly resample DWI/ADC to target size |
| `both` | **Recommended**: First crop large-FOV, then resample all to 512×512 |

```bash
python step4_align_fov.py  # Uses method='both' by default
```

### Step 5: Remap Segmentation Labels

**Script**: `step5_remap_labels.py`

nnUNet segmentation masks may contain multiple classes. This script remaps labels to create binary masks for downstream prediction tasks:

- **Option A**: 3-class → 2-class (label 1→0, label 3→1)
- **Option B**: 5-class → 2-class (labels 3,4,5→0)

```bash
python step5_remap_labels.py  # Edit INPUT_DIR, OUTPUT_DIR, and LABEL_MAPPING
```

### Step 6: Preprocess for nnUNet

**Script**: `step6_preprocess_for_nnunet.py`

Multi-threaded preprocessing that prepares mpMRI data for nnUNet:

1. **Resample** to target voxel spacing (0.39 × 0.39 × 3.0 mm)
2. **Crop ROI** around the prostate with 15 mm expansion margin
3. **Resize** to target dimensions (128 × 128 × 32)

Mask images use nearest-neighbor interpolation; intensity images use cubic interpolation.

```bash
python step6_preprocess_for_nnunet.py  # Edit DATA_ROOT, OUTPUT_ROOT, and parameters
```

### Step 7: nnUNet Segmentation (External)

Use the [nnUNet](https://github.com/MIC-DKFZ/nnUNet) framework to train and run segmentation. The preprocessed data from Step 6 should be organized according to nnUNet's dataset format conventions. This step is not included in this repository as it uses the standard nnUNet pipeline.

**Expected output**: Segmentation masks with labels:
- Label 0: Background
- Label 1: Prostate gland (benign tissue)
- Label 2: Tumor (cancerous lesion)

### Step 8: Extract Quantitative Metrics

**Script**: `step7_extract_metrics.py`

Computes 7 imaging-derived biomarkers from segmentation masks and merges them into the clinical spreadsheet:

| Metric | Unit | Description |
|--------|------|-------------|
| **Prostate Volume** | cm³ | Volume of the entire prostate gland (labels 1+2) |
| **PSA Density** | — | PSA value ÷ prostate volume |
| **Tumor Volume** | cm³ | Total tumor volume (label 2 only) |
| **Tumor Max Diameter** | mm | Major axis length of the largest lesion |
| **Tumor Count** | — | Number of separate tumor foci (connected components) |
| **Tumor Max Area** | mm² | Maximum cross-sectional area across z-slices |
| **Tumor to Capsule Distance** | mm | Min 3D distance from tumor edge to background (capsule proximity) |

**Tumor to Capsule Distance** uses `scipy.ndimage.distance_transform_edt` to compute the shortest 3D Euclidean distance from any tumor voxel (label 2) to the nearest background voxel (label 0). This approximates extracapsular extension risk.

```bash
python step7_extract_metrics.py  # Edit EXCEL_FILE, OUTPUT_EXCEL_FILE, IMAGE_FOLDER, and column names
```

## Installation

### Requirements

```
Python >= 3.8
```

### Dependencies

```bash
pip install -r requirements.txt
```

See `requirements.txt` for the full list.

### nnUNet (for Step 7)

```bash
pip install nnunetv2
```

Follow the [nnUNet documentation](https://github.com/MIC-DKFZ/nnUNet) for setup and training instructions.

## Directory Structure

```
prostate-mri-pipeline/
├── scripts/
│   ├── step1_dicom_to_nifti.py
│   ├── step2_find_common_patients.py
│   ├── step3_register_images.py
│   ├── step4_align_fov.py
│   ├── step5_remap_labels.py
│   ├── step6_preprocess_for_nnunet.py
│   └── step7_extract_metrics.py
├── docs/
│   └── pipeline_overview.md
├── requirements.txt
├── LICENSE
└── README.md
```

## Expected Data Organization

Before running the pipeline, organize your data as follows:

```
project_root/
├── T2_ORI/           # Raw DICOM folders for T2 (one subfolder per patient)
├── DWI_ORI/          # Raw DICOM folders for DWI
├── ADC_ORI/          # Raw DICOM folders for ADC
├── clinical_data.xlsx  # Clinical spreadsheet with patient IDs and PSA values
```

After each step, the following directories are created:

```
project_root/
├── T2_niigz/                     # Step 1 output: NIfTI volumes
├── DWI_niigz/
├── ADC_niigz/
├── T2_niigz_common/              # Step 2 output: common patients
├── DWI_niigz_common/
├── ADC_niigz_common/
├── DWI_reg_image/                # Step 3 output: registered images
├── ADC_reg_image/
├── T2_niigz_common_crop/         # Step 4 output: FOV-aligned images
├── DWI_niigz_common_crop/
├── ADC_niigz_common_crop/
├── MASK/                          # nnUNet segmentation masks (Step 7 output)
├── MASK_t_j/                      # Step 5 output: remapped binary masks
├── pre_two_label_1300/            # Step 6 output: preprocessed for nnUNet
│   ├── T2/
│   ├── DWI/
│   ├── ADC/
│   └── MASK/
├── clinical_data_processed.xlsx   # Step 8 output: enhanced spreadsheet
```

## Key Parameters

| Parameter | Default Value | Description |
|-----------|--------------|-------------|
| Target voxel spacing | (0.39, 0.39, 3.0) mm | Isotropic-ish spacing for nnUNet input |
| Target image size | (128, 128, 32) | Network input dimensions |
| ROI expansion margin | 15 mm | Padding around prostate bounding box |
| FOV alignment method | `both` | Crop + resample (recommended) |
| FOV target size | (512, 512) | Unified in-plane resolution |
| Registration interpolation | BSpline | For DWI/ADC registration to T2 space |
| Mask interpolation | Nearest-neighbor | For all mask resampling operations |

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@article{YourPaper2026,
  title={Multi-parametric MRI-derived Biomarkers for Prostate Cancer Lymph Node Metastasis Prediction},
  author={Your Names},
  journal={Your Journal},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [nnUNet](https://github.com/MIC-DKFZ/nnUNet) - Neural network for medical image segmentation
- [SimpleITK](https://simpleitk.org/) - Image analysis toolkit
- [nibabel](https://nipy.org/nibabel/) - NIfTI I/O library
