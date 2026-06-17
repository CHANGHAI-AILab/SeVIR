#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 6: Preprocess for nnUNet Segmentation

Multi-threaded preprocessing pipeline that prepares multi-parametric MRI
data for nnUNet training/inference. The pipeline performs:

1. Resample to target voxel spacing (0.39 x 0.39 x 3.0 mm)
2. Crop ROI around the prostate with configurable margin (default: 15 mm)
3. Resize to target image size (128 x 128 x 32)

Mask images use nearest-neighbor interpolation (order=0);
Intensity images use cubic interpolation (order=3).

Usage:
    python step6_preprocess_for_nnunet.py

Input:
    data_root/ with subdirectories: T2/, DWI/, ADC/, MASK/
    Each containing NIfTI files named {patient_id}.nii.gz

Output:
    output_root/ with subdirectories: T2/, DWI/, ADC/, MASK/
    Each containing preprocessed NIfTI files.
"""

import os
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
from tqdm import tqdm
import concurrent.futures


def get_roi_coords(mask_data, voxel_size, expand_mm):
    """
    Compute ROI bounding box coordinates from a binary mask with margin expansion.

    Args:
        mask_data: 3D numpy array with non-zero regions defining the ROI.
        voxel_size: Tuple of voxel spacings (x, y, z) in mm.
        expand_mm: Margin to expand the bounding box in mm.

    Returns:
        List of [[zmin, zmax], [ymin, ymax], [xmin, xmax]] or None if no ROI found.
    """
    roi_mask = (mask_data >= 1)
    if np.sum(roi_mask) == 0:
        return None

    non_zero = np.where(roi_mask)
    min_coords = [np.min(non_zero[0]), np.min(non_zero[1]), np.min(non_zero[2])]
    max_coords = [np.max(non_zero[0]), np.max(non_zero[1]), np.max(non_zero[2])]

    expand_voxels = [
        int(expand_mm / voxel_size[0]),
        int(expand_mm / voxel_size[1]),
        int(expand_mm / voxel_size[2])
    ]

    shape = mask_data.shape
    return [
        [max(0, min_coords[0] - expand_voxels[0]),
         min(shape[0], max_coords[0] + expand_voxels[0])],
        [max(0, min_coords[1] - expand_voxels[1]),
         min(shape[1], max_coords[1] + expand_voxels[1])],
        [max(0, min_coords[2] - expand_voxels[2]),
         min(shape[2], max_coords[2] + expand_voxels[2])]
    ]


def get_center_crop(shape, crop_ratio=0.7):
    """
    Compute center crop coordinates as a fallback when no ROI is found.

    Args:
        shape: 3D image shape (z, y, x).
        crop_ratio: Fraction of the image to retain (centered).

    Returns:
        List of [[zmin, zmax], [ymin, ymax], [xmin, xmax]].
    """
    return [
        [int(shape[0] * (1 - crop_ratio) / 2), int(shape[0] * (1 + crop_ratio) / 2)],
        [int(shape[1] * (1 - crop_ratio) / 2), int(shape[1] * (1 + crop_ratio) / 2)],
        [int(shape[2] * (1 - crop_ratio) / 2), int(shape[2] * (1 + crop_ratio) / 2)]
    ]


def process_single_patient(mask_file, data_root, output_root,
                           target_voxel, target_size, expand_mm):
    """
    Preprocess a single patient's multi-modal MRI data.

    Steps:
        1. Load mask and determine original voxel spacing.
        2. Resample all modalities to target voxel spacing.
        3. Crop ROI around the prostate (with margin).
        4. Resize cropped volume to target image size.
        5. Save preprocessed images with updated affine.

    Args:
        mask_file: Filename of the mask (e.g., "patient001.nii.gz").
        data_root: Root directory containing T2/, DWI/, ADC/, MASK/ subdirs.
        output_root: Root directory for preprocessed output.
        target_voxel: Target voxel spacing tuple (x, y, z) in mm.
        target_size: Target image size tuple (x, y, z).
        expand_mm: ROI expansion margin in mm.

    Returns:
        (patient_id, success_bool)
    """
    pid = mask_file.split('.')[0]
    try:
        # Load mask to get original voxel spacing
        mask_path = os.path.join(data_root, 'MASK', mask_file)
        mask_img = nib.load(mask_path)
        original_voxel = mask_img.header.get_zooms()[:3]

        # Compute resampling factors
        resample_factors = [
            original_voxel[0] / target_voxel[0],
            original_voxel[1] / target_voxel[1],
            original_voxel[2] / target_voxel[2]
        ]

        # Resample mask to get ROI coordinates
        mask_data = mask_img.get_fdata()
        resampled_mask = zoom(mask_data, resample_factors, order=0)
        roi_coords = get_roi_coords(resampled_mask, target_voxel, expand_mm)
        if roi_coords is None:
            roi_coords = get_center_crop(resampled_mask.shape)

        # Process each modality
        for modality in ['DWI', 'ADC', 'T2', 'MASK']:
            img_path = os.path.join(data_root, modality, f"{pid}.nii.gz")
            img = nib.load(img_path)
            img_data = img.get_fdata()

            # Resample to target voxel spacing
            interp_order = 0 if modality == 'MASK' else 3
            resampled = zoom(img_data, resample_factors, order=interp_order)

            # Crop ROI
            cropped = resampled[
                roi_coords[0][0]:roi_coords[0][1],
                roi_coords[1][0]:roi_coords[1][1],
                roi_coords[2][0]:roi_coords[2][1]
            ]

            # Resize to target image size
            resize_factors = [
                target_size[0] / cropped.shape[0],
                target_size[1] / cropped.shape[1],
                target_size[2] / cropped.shape[2]
            ]
            final_img = zoom(cropped, resize_factors, order=interp_order)

            # Round mask values to integers
            if modality == 'MASK':
                final_img = np.round(final_img).astype(np.uint8)

            # Update affine matrix with target voxel spacing
            new_affine = img.affine.copy()
            new_affine[:3, :3] = np.diag(target_voxel + (1,))[:3, :3]

            # Save
            output_path = os.path.join(output_root, modality, f"{pid}.nii.gz")
            nib.save(nib.Nifti1Image(final_img, new_affine), output_path)

    except Exception as e:
        print(f"Error processing {pid}: {e}")
        return pid, False

    return pid, True


def resample_and_crop(data_root, output_root,
                      target_voxel=(0.39, 0.39, 3),
                      target_size=(128, 128, 32),
                      expand_mm=15,
                      num_workers=4):
    """
    Multi-threaded batch preprocessing for nnUNet.

    Args:
        data_root: Root directory with T2/, DWI/, ADC/, MASK/ subdirs.
        output_root: Output directory for preprocessed data.
        target_voxel: Target voxel spacing in mm.
        target_size: Target image dimensions.
        expand_mm: ROI expansion margin in mm.
        num_workers: Number of parallel workers.
    """
    os.makedirs(output_root, exist_ok=True)
    for modality in ['DWI', 'ADC', 'T2', 'MASK']:
        os.makedirs(os.path.join(output_root, modality), exist_ok=True)

    mask_files = sorted(os.listdir(os.path.join(data_root, 'MASK')))
    print(f"Found {len(mask_files)} patients to process")

    # Process in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(
                process_single_patient,
                mask_file, data_root, output_root,
                target_voxel, target_size, expand_mm
            )
            for mask_file in mask_files
        ]

        results = []
        for future in tqdm(concurrent.futures.as_completed(futures),
                           total=len(futures), desc="Preprocessing"):
            results.append(future.result())

    # Summary
    success = sum(1 for _, status in results if status)
    failed = [pid for pid, status in results if not status]
    print(f"\nPreprocessing complete. Success: {success}, Failed: {len(failed)}")
    if failed:
        print(f"Failed cases: {failed}")


if __name__ == "__main__":
    # --- Configuration ---
    DATA_ROOT = "./"                          # Directory containing T2/, DWI/, ADC/, MASK/
    OUTPUT_ROOT = "./pre_two_label_1300"      # Output directory for preprocessed data

    TARGET_VOXEL = (0.39, 0.39, 3.0)         # Target voxel spacing in mm
    TARGET_SIZE = (128, 128, 32)              # Target image dimensions
    EXPAND_MM = 15                            # ROI expansion margin in mm
    NUM_WORKERS = 10                          # Number of parallel workers

    resample_and_crop(
        data_root=DATA_ROOT,
        output_root=OUTPUT_ROOT,
        target_voxel=TARGET_VOXEL,
        target_size=TARGET_SIZE,
        expand_mm=EXPAND_MM,
        num_workers=NUM_WORKERS
    )
