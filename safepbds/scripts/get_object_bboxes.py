#!/usr/bin/env python3
"""Compute bounding box sizes for all objects used in the grasping experiments."""

import argparse
import csv
import os
import tempfile
import zipfile
from pathlib import Path

import trimesh

# Mapping from CSV object name (lowercased) -> folder name inside the zip
OBJECT_FOLDER_MAP = {
    "ball": "ball",
    "bottle": "bottle",
    "cameratape (smallcamera)": "cameratape",
    "cereal": "cereal",
    "cheezit (cracker)": "cheezit",
    "chicken": "chicken",
    "chips": "chips",
    "cocoatape (cocoa)": "cocoatape",
    "cube": "cube",
    "cylinder": "cylinder",
    "eufy (largecamera)": "eufy",
    "flapjack": "flapjack",
    "meat": "meat",
    "mustard": "mustard",
    "oniontape  (onion)": "oniontape",
    "ramen": "ramen",
    "soup": "Soup",
    "triangletape (prism)": "triangletape",
    "wafer": "wafer",
    "ycbmustard": "Ycbmustard",
}


def get_unique_objects(csv_path):
    """Extract unique object names from the CSV."""
    objects = set()
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        next(reader)  # skip header row 1
        next(reader)  # skip header row 2
        for row in reader:
            if row and row[0].strip():
                objects.add(row[0].strip())
    return sorted(objects, key=str.lower)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--scans-zip",
        required=True,
        type=Path,
        help="Path to the object_scans zip archive (each object as object_scans/<folder>/OBJ/3DModel.obj)",
    )
    ap.add_argument(
        "--csv",
        required=True,
        type=Path,
        help="Path to the grasping-experiments CSV; first column holds object names, first two rows are headers",
    )
    args = ap.parse_args()

    objects = get_unique_objects(args.csv)

    print(f"{'Object':<30} {'Folder':<15} {'X (m)':<10} {'Y (m)':<10} {'Z (m)':<10}")
    print("-" * 75)

    with zipfile.ZipFile(args.scans_zip, "r") as zf:
        with tempfile.TemporaryDirectory() as tmpdir:
            for obj_name in objects:
                key = obj_name.lower()
                # Find matching key (handle case and whitespace variations)
                folder = None
                for k, v in OBJECT_FOLDER_MAP.items():
                    if k == key:
                        folder = v
                        break

                if folder is None:
                    print(
                        f"{obj_name:<30} {'UNKNOWN':<15} {'--':<10} {'--':<10} {'--':<10}"
                    )
                    continue

                member = f"object_scans/{folder}/OBJ/3DModel.obj"
                try:
                    zf.extract(member, tmpdir)
                    mesh_path = os.path.join(tmpdir, member)
                    mesh = trimesh.load(mesh_path, force="mesh")
                    dims = mesh.bounds[1] - mesh.bounds[0]
                    print(
                        f"{obj_name:<30} {folder:<15} {dims[0]:<10.4f} {dims[1]:<10.4f} {dims[2]:<10.4f}"
                    )
                except Exception as e:
                    print(f"{obj_name:<30} {folder:<15} ERROR: {e}")


if __name__ == "__main__":
    main()
