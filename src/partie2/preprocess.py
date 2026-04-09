"""Prétraitement d'images pour la Partie 2.
Fonctions:
 - list_image_paths_from_csv
 - load_image
 - preprocess_image (grayscale, resize)
 - extract_hog_lbp_features
 - build_feature_matrix_from_paths
"""
from typing import List, Tuple
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from skimage import exposure
import os


def list_image_paths_from_csv(df, images_dir: str, image_col: str = 'image_path') -> List[str]:
    paths = []
    base = Path(images_dir)
    for fname in df[image_col].values:
        if not isinstance(fname, str):
            continue
        # If CSV already contains an absolute or project-root relative path, try it first
        fname_path = Path(fname)
        # absolute path exists
        if fname_path.is_absolute() and fname_path.exists():
            paths.append(str(fname_path))
            continue

        # If the CSV value contains the images_dir as a prefix (e.g., 'jsrt_subset/malin/..'),
        # try to strip the prefix and join with base
        try:
            parts = fname_path.parts
            if images_dir in parts:
                idx = parts.index(images_dir)
                rel = Path(*parts[idx+1:]) if idx + 1 < len(parts) else Path(fname_path.name)
                p = base / rel
                if p.exists():
                    paths.append(str(p))
                    continue
        except Exception:
            pass

        # direct join (handles values like 'malin/JPCLN001.jpg')
        p = base / fname_path
        if p.exists():
            paths.append(str(p))
            continue

        # fallback: search by basename inside images_dir recursively
        basename = fname_path.name
        candidates = list(base.rglob(basename))
        if candidates:
            paths.append(str(candidates[0]))
            continue

        # try common extensions appended to the basename
        for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
            p2 = base / (basename + ext)
            if p2.exists():
                paths.append(str(p2))
                break
    return paths


def load_image(path: str) -> Image.Image:
    return Image.open(path)


def preprocess_image(img: Image.Image, size: Tuple[int,int]=(224,224)) -> np.ndarray:
    img = img.convert('L')
    img = img.resize(size)
    arr = np.array(img).astype(np.uint8)
    return arr


def extract_hog_lbp_features(img_array: np.ndarray, hog_pixels_per_cell=(16,16), lbp_points=24, lbp_radius=3) -> np.ndarray:
    # HOG
    hog_feat = hog(img_array, pixels_per_cell=hog_pixels_per_cell, cells_per_block=(2,2), orientations=9, block_norm='L2-Hys')
    # LBP histogram
    lbp = local_binary_pattern(img_array, P=lbp_points, R=lbp_radius, method='uniform')
    n_bins = int(lbp.max() + 1)
    (hist, _) = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    feat = np.concatenate([hog_feat, hist])
    return feat


def build_feature_matrix_from_paths(paths: List[str], size=(224,224)) -> np.ndarray:
    feats = []
    for p in paths:
        img = load_image(p)
        arr = preprocess_image(img, size=size)
        f = extract_hog_lbp_features(arr)
        feats.append(f)
    return np.vstack(feats)
