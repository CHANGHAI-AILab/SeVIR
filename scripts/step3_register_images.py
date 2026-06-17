#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 3: Register DWI/ADC Images to T2 Space

Registers DWI and ADC images to T2-weighted image space using SimpleITK
resampling with BSpline interpolation. This ensures spatial alignment
across modalities before further processing.

Also includes a bounding-box crop utility for prostate ROI extraction
with configurable margin expansion.

Usage:
    python step3_register_images.py

Input:
    T2/, DWI/, ADC/ directories containing NIfTI files with matching names.

Output:
    DWI_reg_image/, ADC_reg_image/ directories with registered NIfTI files.
"""

import os
import numpy as np
import SimpleITK as sitk


def register_image_to_target(source_path, target_path, output_path, is_label=False):
    """
    Register (resample) a source image to the target image's physical space.

    Uses identity transform with BSpline interpolation for images and
    nearest-neighbor interpolation for label masks.

    Args:
        source_path: Path to the source NIfTI image (e.g., DWI or ADC).
        target_path: Path to the target NIfTI image (e.g., T2).
        output_path: Path for the registered output NIfTI image.
        is_label: If True, use nearest-neighbor interpolation (for masks).
    """
    source_img = sitk.ReadImage(source_path)
    target_img = sitk.ReadImage(target_path)

    # Select interpolation method
    if is_label:
        interpolator = sitk.sitkNearestNeighbor
        output_pixel_type = sitk.sitkUInt16
    else:
        interpolator = sitk.sitkBSpline
        output_pixel_type = sitk.sitkInt16

    # Resample source to target space using identity transform
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(target_img)
    resampler.SetSize(target_img.GetSize())
    resampler.SetOutputOrigin(target_img.GetOrigin())
    resampler.SetOutputDirection(target_img.GetDirection())
    resampler.SetOutputSpacing(target_img.GetSpacing())
    resampler.SetOutputPixelType(output_pixel_type)
    resampler.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    resampler.SetInterpolator(interpolator)

    resampled_img = resampler.Execute(source_img)
    sitk.WriteImage(resampled_img, output_path)


def get_bounding_box(mask):
    """
    Compute the bounding box of non-zero voxels in a 3D mask.

    Args:
        mask: 3D numpy array with non-zero regions.

    Returns:
        numpy array [zmin, ymin, xmin, zmax, ymax, xmax].
    """
    yx = np.any(mask, axis=0)
    zx = np.any(mask, axis=1)
    zmin, zmax = np.where(zx)[0][[0, -1]]
    ymin, ymax = np.where(yx)[0][[0, -1]]
    xmin, xmax = np.min(np.where(yx)[1]), np.max(np.where(yx)[1])
    return np.array([zmin, ymin, xmin, zmax, ymax, xmax])


def crop_image_with_mask(image_path, mask_path, save_path=None, margin_xy=60, margin_z_mm=18):
    """
    Crop an image using a prostate segmentation mask with margin expansion.

    Args:
        image_path: Path to the NIfTI image to crop.
        mask_path: Path to the prostate segmentation mask.
        save_path: Optional output path for the cropped image.
        margin_xy: Margin in voxels for x/y directions.
        margin_z_mm: Margin in mm for z direction (converted to voxels using spacing).

    Returns:
        Cropped SimpleITK image.
    """
    image_sitk = sitk.ReadImage(image_path)
    mask_sitk = sitk.ReadImage(mask_path)
    mask_arr = sitk.GetArrayFromImage(mask_sitk)

    # Compute bounding box with margins
    d, h, w = mask_arr.shape
    spacing = image_sitk.GetSpacing()
    offset_z = int(margin_z_mm / spacing[2])

    bbox = get_bounding_box(mask_arr)
    bbox = bbox + [-margin_xy, -margin_xy, -margin_xy, margin_xy, margin_xy, margin_xy]
    bbox = np.minimum(np.maximum(bbox, 0), [d - 1, h - 1, w - 1, d - 1, h - 1, w - 1])

    zmin, ymin, xmin, zmax, ymax, xmax = bbox
    img_arr = sitk.GetArrayFromImage(image_sitk)
    assert mask_arr.shape == img_arr.shape, "Image and mask shapes must match"

    cropped_arr = img_arr[zmin:zmax + 1, ymin:ymax + 1, xmin:xmax + 1]
    cropped_sitk = sitk.GetImageFromArray(cropped_arr)
    cropped_sitk.SetSpacing(image_sitk.GetSpacing())
    cropped_sitk.SetDirection(image_sitk.GetDirection())

    if save_path:
        sitk.WriteImage(cropped_sitk, save_path)

    return cropped_sitk


def batch_register_images(t2_dir, dwi_dir, adc_dir, output_dwi_dir, output_adc_dir):
    """
    Batch register all DWI and ADC images to T2 space.

    Args:
        t2_dir: Directory containing T2 NIfTI images (reference).
        dwi_dir: Directory containing DWI NIfTI images (to register).
        adc_dir: Directory containing ADC NIfTI images (to register).
        output_dwi_dir: Output directory for registered DWI images.
        output_adc_dir: Output directory for registered ADC images.
    """
    os.makedirs(output_dwi_dir, exist_ok=True)
    os.makedirs(output_adc_dir, exist_ok=True)

    t2_files = set(os.listdir(t2_dir))
    dwi_files = set(os.listdir(dwi_dir))
    adc_files = set(os.listdir(adc_dir))
    common_files = sorted(t2_files & dwi_files & adc_files)

    print(f"Found {len(common_files)} patients with all three modalities")

    for fname in common_files:
        print(f"Registering: {fname}")

        # Register DWI to T2
        register_image_to_target(
            source_path=os.path.join(dwi_dir, fname),
            target_path=os.path.join(t2_dir, fname),
            output_path=os.path.join(output_dwi_dir, fname)
        )

        # Register ADC to T2
        register_image_to_target(
            source_path=os.path.join(adc_dir, fname),
            target_path=os.path.join(t2_dir, fname),
            output_path=os.path.join(output_adc_dir, fname)
        )

    print(f"\nRegistration complete. Output: {output_dwi_dir}, {output_adc_dir}")


if __name__ == "__main__":
    # --- Configuration ---
    T2_DIR = "T2"
    DWI_DIR = "DWI"
    ADC_DIR = "ADC"
    DWI_REG_OUTPUT = "DWI_reg_image"
    ADC_REG_OUTPUT = "ADC_reg_image"

    batch_register_images(T2_DIR, DWI_DIR, ADC_DIR, DWI_REG_OUTPUT, ADC_REG_OUTPUT)
