#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 7: Extract Quantitative Imaging Metrics from Segmentation Masks

Reads nnUNet segmentation masks and a clinical spreadsheet, then computes
seven imaging-derived biomarkers for each patient:

1. Prostate Volume (cm^3)       - Volume of the entire prostate gland (labels 1+2)
2. PSA Density                  - PSA value divided by prostate volume
3. Tumor Volume (cm^3)          - Total tumor volume (label 2 only)
4. Tumor Max Diameter (mm)      - Major axis length of the largest lesion
5. Tumor Count                  - Number of separate tumor foci
6. Tumor Max Area (mm^2)        - Maximum cross-sectional area across z-slices
7. Tumor to Capsule Distance (mm) - Min distance from tumor edge to background (capsule proximity)

Mask label definitions:
    - Label 0: Background
    - Label 1: Prostate gland (benign tissue)
    - Label 2: Tumor (cancerous lesion)

Usage:
    python step7_extract_metrics.py

Input:
    - Clinical Excel spreadsheet with patient IDs and PSA values
    - Directory of NIfTI segmentation masks

Output:
    - Enhanced Excel spreadsheet with 7 new imaging-derived columns
"""

import pandas as pd
import os
import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.measure import regionprops, label


def get_voxel_volume(nii_image):
    """
    Calculate the volume of a single voxel in mm^3 from the NIfTI header.

    Args:
        nii_image: nibabel NIfTI image object.

    Returns:
        Voxel volume in mm^3.
    """
    voxel_dims = nii_image.header.get_zooms()
    return np.prod(voxel_dims)


def calculate_volume(mask_data, voxel_volume):
    """
    Calculate the total volume of a binary mask in mm^3.

    Args:
        mask_data: 3D binary mask array.
        voxel_volume: Volume of a single voxel in mm^3.

    Returns:
        Total volume in mm^3.
    """
    return np.sum(mask_data) * voxel_volume


def get_lesion_properties(lesion_mask_data, voxel_volume):
    """
    Compute morphological properties for each connected lesion component.

    Uses connected component analysis (skimage.measure.label) and
    regionprops to extract:
        - Number of separate lesions
        - Total tumor volume
        - Maximum diameter (major axis length of the largest lesion)
        - Maximum cross-sectional area across z-slices

    Args:
        lesion_mask_data: 3D binary mask of tumor regions (label 2).
        voxel_volume: Volume of a single voxel in mm^3.

    Returns:
        Tuple of (num_lesions, total_volume_mm3, max_diameter, max_area).
        Returns (0, 0, 0, 0) if no lesions are found.
    """
    labeled_mask, num_lesions = label(lesion_mask_data, return_num=True)
    if num_lesions == 0:
        return 0, 0, 0, 0

    props = regionprops(labeled_mask, intensity_image=lesion_mask_data)

    volumes = [prop.area * voxel_volume for prop in props]
    max_diameters = [prop.major_axis_length for prop in props]

    # Compute max cross-sectional area per lesion across z-slices
    max_areas = []
    for prop in props:
        coords = prop.coords
        z_slices = np.unique(coords[:, 0])
        slice_areas = []
        for z in z_slices:
            # Each voxel in a slice contributes voxel_volume^(2/3) as area
            slice_area = np.sum(coords[:, 0] == z) * (voxel_volume ** (2 / 3))
            slice_areas.append(slice_area)
        if slice_areas:
            max_areas.append(max(slice_areas))

    total_volume = sum(volumes)
    max_diameter = max(max_diameters) if max_diameters else 0
    max_area = max(max_areas) if max_areas else 0

    return num_lesions, total_volume, max_diameter, max_area


def calculate_tumor_distance_to_background(mask_data, voxel_spacing):
    """
    Calculate the shortest 3D Euclidean distance from any tumor voxel (label 2)
    to the nearest background voxel (label 0).

    This metric approximates how close the tumor is to the prostate capsule,
    where a smaller distance suggests higher risk of extracapsular extension.

    Args:
        mask_data: 3D segmentation mask with labels 0 (background), 1 (prostate), 2 (tumor).
        voxel_spacing: Tuple of voxel spacings (x, y, z) in mm.

    Returns:
        Minimum distance in mm, or NaN if no tumor is present.
    """
    lesion_mask = (mask_data == 2)
    if not np.any(lesion_mask):
        return np.nan

    background_mask = (mask_data == 0)

    # Distance transform: distance from every non-background voxel to nearest background voxel
    distance_map = distance_transform_edt(
        np.logical_not(background_mask), sampling=voxel_spacing
    )

    # Minimum distance within the tumor region
    min_distance = np.min(distance_map[lesion_mask])
    return min_distance


def find_segmentation_mask_file(patient_id, image_folder):
    """
    Find the segmentation mask file for a given patient ID.

    Searches for files starting with the patient ID string.

    Args:
        patient_id: Patient identifier string.
        image_folder: Directory containing mask files.

    Returns:
        Full path to the mask file, or None if not found.
    """
    patient_id_str = str(patient_id)
    for f in os.listdir(image_folder):
        if f.startswith(patient_id_str):
            return os.path.join(image_folder, f)
    return None


def process_patient_data(df, patient_id_col, psa_col, image_folder):
    """
    Process all patients in a clinical DataFrame, extracting imaging metrics
    from segmentation masks and adding them as new columns.

    Args:
        df: pandas DataFrame with clinical data.
        patient_id_col: Column name for patient identifiers.
        psa_col: Column name for PSA values (or T-stage, depending on the dataset).
        image_folder: Directory containing NIfTI segmentation masks.

    Returns:
        DataFrame with 7 new imaging-derived columns added.
    """
    # Initialize new columns
    df['Prostate Volume (cm^3)'] = np.nan
    df['PSA Density'] = np.nan
    df['Tumor Volume (cm^3)'] = np.nan
    df['Tumor Max Diameter (mm)'] = np.nan
    df['Tumor Count'] = np.nan
    df['Tumor Max Area (mm^2)'] = np.nan
    df['Tumor to Capsule Distance (mm)'] = np.nan

    # Ensure PSA column is numeric
    if psa_col in df.columns:
        df[psa_col] = pd.to_numeric(df[psa_col], errors='coerce')

    for index, row in df.iterrows():
        patient_id = row[patient_id_col]
        print(f"Processing patient: {patient_id}")

        mask_path = find_segmentation_mask_file(patient_id, image_folder)
        if not mask_path:
            print(f"  Could not find mask file for patient {patient_id}. Skipping.")
            continue

        try:
            mask_nii = nib.load(mask_path)
            mask_data = mask_nii.get_fdata()

            voxel_vol_mm3 = get_voxel_volume(mask_nii)
            voxel_spacing = mask_nii.header.get_zooms()

            # --- Mask Definitions ---
            # Label 1 = prostate gland, Label 2 = tumor
            prostate_gland_mask = np.isin(mask_data, [1, 2])
            lesion_mask = (mask_data == 2).astype(np.uint8)

            # --- Calculations ---
            prostate_volume_mm3 = calculate_volume(prostate_gland_mask, voxel_vol_mm3)
            num_tumors, tumor_volume_mm3, tumor_max_diam, tumor_max_area = \
                get_lesion_properties(lesion_mask, voxel_vol_mm3)
            distance_mm = calculate_tumor_distance_to_background(mask_data, voxel_spacing)

            # Convert volumes: mm^3 -> cm^3
            prostate_volume_cm3 = prostate_volume_mm3 / 1000
            tumor_volume_cm3 = tumor_volume_mm3 / 1000

            # PSA Density = PSA / Prostate Volume
            psa_value = row[psa_col]
            psa_density = psa_value / prostate_volume_cm3

            # Update DataFrame
            df.loc[index, 'Prostate Volume (cm^3)'] = prostate_volume_cm3
            df.loc[index, 'PSA Density'] = psa_density
            df.loc[index, 'Tumor Volume (cm^3)'] = tumor_volume_cm3
            df.loc[index, 'Tumor Max Diameter (mm)'] = tumor_max_diam
            df.loc[index, 'Tumor Count'] = num_tumors
            df.loc[index, 'Tumor Max Area (mm^2)'] = tumor_max_area
            df.loc[index, 'Tumor to Capsule Distance (mm)'] = distance_mm

            print(f"  Prostate Volume: {prostate_volume_cm3:.2f} cm^3")
            print(f"  Tumor Volume: {tumor_volume_cm3:.2f} cm^3")
            print(f"  Tumor Count: {num_tumors}")
            print(f"  Tumor to Capsule Distance: {distance_mm:.2f} mm")

        except Exception as e:
            print(f"  Error processing patient {patient_id}: {e}")

    return df


if __name__ == "__main__":
    # --- Configuration ---
    EXCEL_FILE = "clinical_data.xlsx"           # Input clinical spreadsheet
    OUTPUT_EXCEL_FILE = "clinical_data_processed.xlsx"  # Output with metrics
    IMAGE_FOLDER = "MASK"                        # Directory with segmentation masks

    # Column names in the Excel file
    PATIENT_ID_COLUMN = "MRI_ID"                 # Patient identifier column
    PSA_COLUMN = "PSA"                           # PSA value column

    try:
        input_df = pd.read_excel(EXCEL_FILE)
        print(f"Loaded {len(input_df)} patients from {EXCEL_FILE}")
        print(f"Columns: {list(input_df.columns)}")

        # Validate columns
        if PATIENT_ID_COLUMN not in input_df.columns:
            raise ValueError(f"Patient ID column '{PATIENT_ID_COLUMN}' not found.")
        if PSA_COLUMN not in input_df.columns:
            raise ValueError(f"PSA column '{PSA_COLUMN}' not found.")

        # Process and save
        processed_df = process_patient_data(
            input_df, PATIENT_ID_COLUMN, PSA_COLUMN, image_folder=IMAGE_FOLDER
        )
        processed_df.to_excel(OUTPUT_EXCEL_FILE, index=False)
        print(f"\nProcessing complete. Output saved to '{OUTPUT_EXCEL_FILE}'")

    except FileNotFoundError:
        print(f"Error: File '{EXCEL_FILE}' not found.")
    except ValueError as ve:
        print(f"Configuration Error: {ve}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
