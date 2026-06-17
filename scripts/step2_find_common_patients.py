#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 2: Find Common Patients Across Modalities

Identifies patients present in all three MRI modalities (T2, DWI, ADC)
by computing the set intersection of filenames, then copies the common
files to separate output directories.

This step reduces the cohort from 127/117/104 patients (modality-specific)
to 93 patients with complete multi-parametric MRI data.

Usage:
    python step2_find_common_patients.py

Input:
    Three directories of NIfTI files: ADC_niigz/, T2_niigz/, DWI_niigz/

Output:
    Three directories of common NIfTI files: ADC_niigz_common/, T2_niigz_common/, DWI_niigz_common/
"""

import os
import shutil


def find_common_files(dir_a, dir_b, dir_c, out_a, out_b, out_c):
    """
    Find files present in all three directories and copy them to output directories.

    Args:
        dir_a, dir_b, dir_c: Input directories (one per modality).
        out_a, out_b, out_c: Corresponding output directories for common files.
    """
    # Create output directories
    for out_dir in [out_a, out_b, out_c]:
        os.makedirs(out_dir, exist_ok=True)

    # Get filename sets from each directory
    files_a = set(os.listdir(dir_a))
    files_b = set(os.listdir(dir_b))
    files_c = set(os.listdir(dir_c))

    # Compute intersection
    common_files = files_a & files_b & files_c
    print(f"Common files across all modalities: {len(common_files)}")

    # Copy common files to output directories
    for fname in sorted(common_files):
        shutil.copy(os.path.join(dir_a, fname), os.path.join(out_a, fname))
        shutil.copy(os.path.join(dir_b, fname), os.path.join(out_b, fname))
        shutil.copy(os.path.join(dir_c, fname), os.path.join(out_c, fname))

    print(f"Done. Common files copied to {out_a}, {out_b}, {out_c}")


if __name__ == "__main__":
    # --- Configuration ---
    # Input directories (one per modality)
    ADC_DIR = "ADC_niigz"
    T2_DIR = "T2_niigz"
    DWI_DIR = "DWI_niigz"

    # Output directories for common files
    ADC_OUT = "ADC_niigz_common"
    T2_OUT = "T2_niigz_common"
    DWI_OUT = "DWI_niigz_common"

    find_common_files(ADC_DIR, T2_DIR, DWI_DIR, ADC_OUT, T2_OUT, DWI_OUT)
