#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 4: Align Field-of-View (FOV) Across Modalities

Aligns different FOV MRI images by cropping and/or resampling.
T2 images have a small FOV (typically 512x512), while DWI/ADC images
have a large FOV (typically 256x256). This script unifies them to a
common target size.

Three alignment methods are supported:
    - 'crop_center': Crop the center region of large-FOV images to match small-FOV.
    - 'resample_dwi': Directly resample DWI/ADC to the target size.
    - 'both': First crop, then resample to target size (recommended).

Usage:
    python step4_align_fov.py

Input:
    T2_niigz_common/, DWI_niigz_common/, ADC_niigz_common/ directories.

Output:
    T2_niigz_common_crop/, DWI_niigz_common_crop/, ADC_niigz_common_crop/ directories.
"""

import SimpleITK as sitk
import numpy as np
import os


def enforce_label_set(img, allowed_labels=(0, 1, 2, 3)):
    """
    Force image values outside the allowed label set to 0 and cast to uint8.

    Args:
        img: SimpleITK image (label mask).
        allowed_labels: Tuple of valid label values.

    Returns:
        SimpleITK image with enforced labels, cast to UInt8.
    """
    arr = sitk.GetArrayFromImage(img)
    arr_round = np.rint(arr).astype(np.int16)
    allowed_labels = np.array(allowed_labels, dtype=np.int16)
    is_allowed = np.isin(arr_round, allowed_labels)
    arr_clean = np.where(is_allowed, arr_round, 0)
    out = sitk.GetImageFromArray(arr_clean)
    out.CopyInformation(img)
    return sitk.Cast(out, sitk.sitkUInt8)


def analyze_image_info(img, name):
    """Print image size, spacing, origin, direction, and physical size."""
    print(f"\n{name}:")
    print(f"  Size (x,y,z): {img.GetSize()}")
    print(f"  Spacing (mm): {img.GetSpacing()}")
    print(f"  Origin (mm): {img.GetOrigin()}")
    print(f"  Direction: {img.GetDirection()[:3]}")

    size = img.GetSize()
    spacing = img.GetSpacing()
    physical_size = [s * sp for s, sp in zip(size, spacing)]
    print(f"  Physical size (mm): {physical_size}")
    return physical_size


def calculate_crop_params(img_large, img_small):
    """
    Calculate cropping parameters to align a large-FOV image to a small-FOV image.

    Both images are assumed to share the same physical center. The crop region
    is computed to match the small-FOV image's physical extent within the
    large-FOV image's coordinate system.

    Args:
        img_large: Large-FOV image (DWI/ADC).
        img_small: Small-FOV image (T2).

    Returns:
        crop_start: Starting index [x, y, z] for cropping.
        crop_size: Cropped size [x, y, z].
    """
    size_large = np.array(img_large.GetSize())
    spacing_large = np.array(img_large.GetSpacing())
    origin_large = np.array(img_large.GetOrigin())

    size_small = np.array(img_small.GetSize())
    spacing_small = np.array(img_small.GetSpacing())

    # Compute physical center of both images
    center_large = origin_large + (size_large - 1) * spacing_large / 2.0

    # Compute the physical extent of the small FOV centered at the large FOV center
    physical_size_small = (size_small - 1) * spacing_small
    start_physical = center_large - physical_size_small / 2.0
    end_physical = center_large + physical_size_small / 2.0

    # Convert to voxel indices in the large-FOV image
    start_index = (start_physical - origin_large) / spacing_large
    end_index = (end_physical - origin_large) / spacing_large

    start_index = np.maximum(np.round(start_index).astype(int), 0)
    end_index = np.minimum(np.round(end_index).astype(int), size_large - 1)
    crop_size = end_index - start_index + 1

    return start_index.tolist(), crop_size.tolist()


def crop_image_to_match(img, crop_start, crop_size):
    """
    Crop an image using SimpleITK ExtractImageFilter.

    Args:
        img: SimpleITK image to crop.
        crop_start: Starting index [x, y, z].
        crop_size: Cropped size [x, y, z].

    Returns:
        Cropped SimpleITK image.
    """
    extract = sitk.ExtractImageFilter()
    extract.SetIndex(crop_start)
    extract.SetSize(crop_size)
    return extract.Execute(img)


def resample_to_target_size(img, target_size, is_label=False):
    """
    Resample an image to a target size, adjusting spacing accordingly.

    Args:
        img: SimpleITK image to resample.
        target_size: Target size [x, y, z].
        is_label: If True, use nearest-neighbor interpolation (for masks).

    Returns:
        Resampled SimpleITK image.
    """
    original_size = img.GetSize()
    original_spacing = img.GetSpacing()

    new_spacing = [
        (original_size[i] - 1) * original_spacing[i] / (target_size[i] - 1)
        if target_size[i] > 1 else original_spacing[i]
        for i in range(3)
    ]

    interpolator = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(target_size)
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetInterpolator(interpolator)
    resampler.SetOutputPixelType(img.GetPixelID())

    return resampler.Execute(img)


def align_fov(t2_path, dwi_path, adc_path, output_dir,
              method='both', target_size=(512, 512),
              write_paths=None, t2_mask_path=None, t2_mask_write_path=None):
    """
    Align FOV across T2, DWI, and ADC images for a single patient.

    Args:
        t2_path: Path to T2 image (small FOV, e.g., 512x512).
        dwi_path: Path to DWI image (large FOV, e.g., 256x256).
        adc_path: Path to ADC image (large FOV, e.g., 256x256).
        output_dir: Fallback output directory.
        method: Alignment method ('crop_center', 'resample_dwi', or 'both').
        target_size: Target in-plane size (x, y), default 512x512.
        write_paths: Optional dict with keys 't2', 'dwi', 'adc' for custom output paths.
        t2_mask_path: Optional path to T2 segmentation mask.
        t2_mask_write_path: Optional output path for the aligned mask.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Read images
    t2 = sitk.ReadImage(t2_path, sitk.sitkFloat32)
    dwi = sitk.ReadImage(dwi_path, sitk.sitkFloat32)
    adc = sitk.ReadImage(adc_path, sitk.sitkFloat32)
    t2_mask = None
    if t2_mask_path and os.path.isfile(t2_mask_path):
        t2_mask = sitk.ReadImage(t2_mask_path)

    # Analyze image info
    analyze_image_info(t2, "T2 (small FOV)")
    analyze_image_info(dwi, "DWI (large FOV)")
    analyze_image_info(adc, "ADC (large FOV)")
    if t2_mask is not None:
        analyze_image_info(t2_mask, "T2 Mask (label)")

    # Determine final 3D target size (preserve z-dimension from T2)
    t2_z_size = t2.GetSize()[2]
    final_target_size = (target_size[0], target_size[1], t2_z_size)

    # Apply alignment method
    if method == 'crop_center':
        crop_start, crop_size = calculate_crop_params(dwi, t2)
        dwi_aligned = crop_image_to_match(dwi, crop_start, crop_size)
        adc_aligned = crop_image_to_match(adc, crop_start, crop_size)
        t2_aligned = resample_to_target_size(t2, list(final_target_size))
        dwi_aligned = resample_to_target_size(dwi_aligned, list(final_target_size))
        adc_aligned = resample_to_target_size(adc_aligned, list(final_target_size))

    elif method == 'resample_dwi':
        t2_aligned = resample_to_target_size(t2, list(final_target_size))
        dwi_aligned = resample_to_target_size(dwi, list(final_target_size))
        adc_aligned = resample_to_target_size(adc, list(final_target_size))

    elif method == 'both':
        # First crop large-FOV images, then resample all to target size
        crop_start, crop_size = calculate_crop_params(dwi, t2)
        dwi_cropped = crop_image_to_match(dwi, crop_start, crop_size)
        adc_cropped = crop_image_to_match(adc, crop_start, crop_size)
        t2_aligned = resample_to_target_size(t2, list(final_target_size))
        dwi_aligned = resample_to_target_size(dwi_cropped, list(final_target_size))
        adc_aligned = resample_to_target_size(adc_cropped, list(final_target_size))

    else:
        raise ValueError(f"Unknown alignment method: {method}")

    # Align mask if provided
    if t2_mask is not None:
        t2_mask_aligned = resample_to_target_size(t2_mask, list(final_target_size), is_label=True)
        t2_mask_aligned = enforce_label_set(t2_mask_aligned, (0, 1, 2, 3))

    # Save results
    if write_paths and all(k in write_paths for k in ['t2', 'dwi', 'adc']):
        for path in write_paths.values():
            os.makedirs(os.path.dirname(path), exist_ok=True)
        sitk.WriteImage(t2_aligned, write_paths['t2'])
        sitk.WriteImage(dwi_aligned, write_paths['dwi'])
        sitk.WriteImage(adc_aligned, write_paths['adc'])
        if t2_mask is not None and t2_mask_write_path:
            os.makedirs(os.path.dirname(t2_mask_write_path), exist_ok=True)
            sitk.WriteImage(t2_mask_aligned, t2_mask_write_path)
    else:
        sitk.WriteImage(t2_aligned, os.path.join(output_dir, "T2_aligned.nii.gz"))
        sitk.WriteImage(dwi_aligned, os.path.join(output_dir, "DWI_aligned.nii.gz"))
        sitk.WriteImage(adc_aligned, os.path.join(output_dir, "ADC_aligned.nii.gz"))
        if t2_mask is not None:
            sitk.WriteImage(t2_mask_aligned, os.path.join(output_dir, "T2_mask_aligned.nii.gz"))

    # Verify alignment
    if t2_aligned.GetSize() == dwi_aligned.GetSize() == adc_aligned.GetSize():
        print("  All image sizes aligned successfully.")
    else:
        print("  WARNING: Image sizes still differ after alignment.")


def extract_patient_key(filename):
    """Extract patient key from filename (first two underscore-separated segments)."""
    name = os.path.basename(filename)
    if name.endswith('.nii.gz'):
        name_no_ext = name[:-7]
    elif name.endswith('.nii'):
        name_no_ext = name[:-4]
    else:
        name_no_ext = os.path.splitext(name)[0]
    parts = name_no_ext.split('_')
    return '_'.join(parts[:2]) if len(parts) >= 2 else parts[0]


def build_key_to_file_map(directory):
    """Build a mapping from patient key to file path for a directory."""
    mapping = {}
    if not os.path.isdir(directory):
        return mapping
    for fname in os.listdir(directory):
        if not (fname.endswith('.nii') or fname.endswith('.nii.gz')):
            continue
        key = extract_patient_key(fname)
        mapping.setdefault(key, os.path.join(directory, fname))
    return mapping


def batch_align_fov(t2_dir, dwi_dir, adc_dir, t2_out_dir, dwi_out_dir, adc_out_dir,
                    mask_dir=None, mask_out_dir=None, method='both', target_size=(512, 512)):
    """
    Batch align FOV for all patients across three modalities.

    Args:
        t2_dir, dwi_dir, adc_dir: Input directories per modality.
        t2_out_dir, dwi_out_dir, adc_out_dir: Output directories per modality.
        mask_dir: Optional mask directory.
        mask_out_dir: Optional mask output directory.
        method: Alignment method.
        target_size: Target in-plane size.
    """
    for d in [t2_out_dir, dwi_out_dir, adc_out_dir]:
        os.makedirs(d, exist_ok=True)
    if mask_dir and os.path.isdir(mask_dir) and mask_out_dir:
        os.makedirs(mask_out_dir, exist_ok=True)

    t2_map = build_key_to_file_map(t2_dir)
    dwi_map = build_key_to_file_map(dwi_dir)
    adc_map = build_key_to_file_map(adc_dir)
    mask_map = build_key_to_file_map(mask_dir) if mask_dir and os.path.isdir(mask_dir) else {}

    common_keys = sorted(set(t2_map.keys()) & set(dwi_map.keys()) & set(adc_map.keys()))
    print(f"Found {len(common_keys)} patients with all three modalities")

    processed, skipped = 0, []
    for key in common_keys:
        try:
            print(f"\nProcessing patient: {key}")
            mask_in = mask_map.get(key)
            mask_out = os.path.join(mask_out_dir, f"{key}.nii.gz") if mask_in and mask_out_dir else None

            align_fov(
                t2_path=t2_map[key],
                dwi_path=dwi_map[key],
                adc_path=adc_map[key],
                output_dir=t2_out_dir,
                method=method,
                target_size=target_size,
                write_paths={
                    't2': os.path.join(t2_out_dir, f"{key}.nii.gz"),
                    'dwi': os.path.join(dwi_out_dir, f"{key}.nii.gz"),
                    'adc': os.path.join(adc_out_dir, f"{key}.nii.gz"),
                },
                t2_mask_path=mask_in,
                t2_mask_write_path=mask_out
            )
            processed += 1
        except Exception as e:
            print(f"  Skipped {key}: {e}")
            skipped.append(key)

    print(f"\nDone: {processed} succeeded, {len(skipped)} skipped")
    if skipped:
        print(f"Skipped: {', '.join(skipped)}")


if __name__ == "__main__":
    # --- Configuration ---
    T2_DIR = "T2_niigz_common"
    DWI_DIR = "DWI_niigz_common"
    ADC_DIR = "ADC_niigz_common"
    T2_MASK_DIR = "MASK"  # Set to None if no mask alignment is needed

    T2_OUT_DIR = T2_DIR + "_crop"
    DWI_OUT_DIR = DWI_DIR + "_crop"
    ADC_OUT_DIR = ADC_DIR + "_crop"
    T2_MASK_OUT_DIR = T2_MASK_DIR + "_crop" if T2_MASK_DIR else None

    METHOD = 'both'            # 'crop_center' | 'resample_dwi' | 'both'
    TARGET_SIZE = (512, 512)   # Unified in-plane size

    batch_align_fov(
        t2_dir=T2_DIR, dwi_dir=DWI_DIR, adc_dir=ADC_DIR,
        t2_out_dir=T2_OUT_DIR, dwi_out_dir=DWI_OUT_DIR, adc_out_dir=ADC_OUT_DIR,
        mask_dir=T2_MASK_DIR, mask_out_dir=T2_MASK_OUT_DIR,
        method=METHOD, target_size=TARGET_SIZE
    )
