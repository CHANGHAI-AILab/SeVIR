#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 1: Batch DICOM to NIfTI Conversion

Converts DICOM series from patient folders into 3D NIfTI volumes (.nii.gz).
Uses SimpleITK to read DICOM series, sorts slices by instance number,
and saves as {PatientID}_{AcquisitionDate}.nii.gz.

Usage:
    python step1_dicom_to_nifti.py

Input:
    Directory containing patient subdirectories, each with DICOM (.dcm) files.

Output:
    Directory of .nii.gz files, one per patient.
"""

import os
import SimpleITK as sitk


def get_instance_number(file_path):
    """Read the Instance Number (0020,0013) from a DICOM file."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(file_path)
    reader.LoadPrivateTagsOn()
    reader.ReadImageInformation()
    tag_value = reader.GetMetaData("0020|0013").strip() \
        if "0020|0013" in reader.GetMetaDataKeys() else "Unknown"
    return int(tag_value)


def convert_dicom_folder_to_nifti(folder_path, output_root_folder):
    """
    Convert a single DICOM series folder to a NIfTI volume.

    Args:
        folder_path: Path to the folder containing DICOM slices for one patient.
        output_root_folder: Directory where the output .nii.gz file will be saved.
    """
    try:
        series_file_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(folder_path)
        series_file_names_list = list(series_file_names)

        # Read patient metadata from the first slice
        reader = sitk.ImageFileReader()
        reader.SetFileName(series_file_names[0])
        reader.LoadPrivateTagsOn()
        reader.ReadImageInformation()

        patient_id = reader.GetMetaData("0010|0020").strip() \
            if "0010|0020" in reader.GetMetaDataKeys() else "Unknown"
        acquisition_date = reader.GetMetaData("0008|0020").strip() \
            if "0008|0020" in reader.GetMetaDataKeys() else "Unknown"

        # Sort slices by instance number (descending for axial head-to-foot order)
        series_file_names_list.sort(key=lambda x: get_instance_number(x), reverse=True)

        # Read the 3D volume
        series_reader = sitk.ImageSeriesReader()
        series_reader.SetFileNames(series_file_names_list)
        image_3d = series_reader.Execute()

        # Save as NIfTI
        os.makedirs(output_root_folder, exist_ok=True)
        save_filename = os.path.join(output_root_folder, f"{patient_id}_{acquisition_date}.nii.gz")
        sitk.WriteImage(image_3d, save_filename)
        print(f"  Saved: {save_filename}")

    except Exception as e:
        print(f"  Error converting {folder_path}: {e}")


def batch_convert_dicom_to_nifti(input_root_folder, output_root_folder):
    """
    Batch convert all patient DICOM folders to NIfTI format.

    Args:
        input_root_folder: Root directory containing patient subdirectories.
        output_root_folder: Output directory for NIfTI files.
    """
    os.makedirs(output_root_folder, exist_ok=True)

    for folder_name in sorted(os.listdir(input_root_folder)):
        folder_path = os.path.join(input_root_folder, folder_name)
        if os.path.isdir(folder_path):
            print(f"Converting: {folder_name}")
            convert_dicom_folder_to_nifti(folder_path, output_root_folder)

    print(f"\nBatch conversion complete. Output: {output_root_folder}")


if __name__ == "__main__":
    # --- Configuration ---
    # Input: directory of patient DICOM subdirectories (e.g., "T2_ORI", "DWI_ORI", "ADC_ORI")
    DICOM_ROOT_FOLDER = "T2_ORI"

    # Output: directory for converted NIfTI files (e.g., "T2_niigz", "DWI_niigz", "ADC_niigz")
    OUTPUT_ROOT_FOLDER = "T2_niigz"

    batch_convert_dicom_to_nifti(DICOM_ROOT_FOLDER, OUTPUT_ROOT_FOLDER)
