#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 5: Remap Segmentation Labels

Remaps label values in segmentation masks to create binary or
reduced-class masks suitable for downstream tasks.

Two common remapping schemes:
    - 2-class (tumor vs. background): label 1 -> 0, label 3 -> 1
    - 2-class from multi-class: labels 3,4,5 -> 0 (keep only labels 0,1,2)

Usage:
    python step5_remap_labels.py

Input:
    MASK/ or MASK_three/ directory containing NIfTI segmentation masks.

Output:
    MASK_t_j/ or MASK_2_qt/ directory with remapped masks.
"""

import os
import glob
import numpy as np
import SimpleITK as sitk


def remap_labels(input_dir, output_dir, label_mapping):
    """
    Remap label values in all NIfTI masks in a directory.

    Args:
        input_dir: Directory containing input NIfTI masks.
        output_dir: Directory for remapped output masks.
        label_mapping: Dict of {old_label: new_label} remapping rules.
    """
    os.makedirs(output_dir, exist_ok=True)

    pattern = os.path.join(input_dir, "*.nii.gz")
    files = sorted(glob.glob(pattern))
    print(f"Found {len(files)} mask files in {input_dir}")

    for fpath in files:
        print(f"Processing: {os.path.basename(fpath)}")

        image = sitk.ReadImage(fpath)
        arr = sitk.GetArrayFromImage(image)

        # Apply remapping
        for old_label, new_label in label_mapping.items():
            arr[arr == old_label] = new_label

        print(f"  Unique labels after remapping: {np.unique(arr)}")

        # Create new image with remapped data
        out_image = sitk.GetImageFromArray(arr)

        # Preserve metadata
        for key in image.GetMetaDataKeys():
            out_image.SetMetaData(key, image.GetMetaData(key))
        out_image.SetOrigin(image.GetOrigin())
        out_image.SetSpacing(image.GetSpacing())
        out_image.SetDirection(image.GetDirection())

        # Save
        output_path = os.path.join(output_dir, os.path.basename(fpath))
        sitk.WriteImage(out_image, output_path)

    print(f"\nDone. Remapped masks saved to {output_dir}")


if __name__ == "__main__":
    # --- Configuration ---

    # Option A: 2-class remapping (original 3-class mask: 0=bg, 1=prostate, 3=tumor)
    # Maps: label 1 -> 0 (prostate becomes background), label 3 -> 1 (tumor becomes foreground)
    INPUT_DIR = "MASK"
    OUTPUT_DIR = "MASK_t_j"
    LABEL_MAPPING = {1: 0, 3: 1}

    # Option B: Multi-class to 2-class (5-class mask: 0,1,2,3,4,5)
    # Maps: labels 3,4,5 -> 0 (keep only prostate=label1 and tumor=label2)
    # INPUT_DIR = "MASK_three"
    # OUTPUT_DIR = "MASK_2_qt"
    # LABEL_MAPPING = {3: 0, 4: 0, 5: 0}

    remap_labels(INPUT_DIR, OUTPUT_DIR, LABEL_MAPPING)
