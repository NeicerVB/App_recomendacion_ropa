"""
Módulo para descarga y carga del dataset de ropa desde Kaggle.

Utiliza kagglehub para descargar el dataset 'gustavofadel/clothes-dataset'
y construye un DataFrame con las rutas de imágenes, categorías y splits.
"""

import os
import shutil
from typing import Optional

import pandas as pd
from pathlib import Path


# Categorías esperadas en el dataset
CATEGORIES = ["T-Shirts", "Shirts", "Pants", "Shorts", "Shoes", "Sneakers"]

# Directorio base del proyecto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def download_dataset(destination: Optional[str] = None) -> str:
    """
    Descarga el dataset de ropa desde Kaggle usando kagglehub.

    Args:
        destination: Directorio destino. Si es None, usa data/ del proyecto.

    Returns:
        Ruta al directorio donde se descargó el dataset.
    """
    import kagglehub

    if destination is None:
        destination = str(DATA_DIR)

    print("Descargando dataset desde Kaggle...")
    dataset_path = kagglehub.dataset_download("gustavofadel/clothes-dataset")
    print(f"Dataset descargado en: {dataset_path}")

    # Copiar al directorio del proyecto si no está ahí
    dest_clothes = os.path.join(destination, "clothes")
    source_clothes = os.path.join(dataset_path, "clothes")

    if not os.path.exists(source_clothes):
        # El dataset puede estar directamente en dataset_path
        source_clothes = dataset_path

    if os.path.abspath(source_clothes) != os.path.abspath(dest_clothes):
        if os.path.exists(dest_clothes):
            print(f"El directorio {dest_clothes} ya existe. Se usará el existente.")
        else:
            print(f"Copiando dataset a {dest_clothes}...")
            shutil.copytree(source_clothes, dest_clothes)
            print("Dataset copiado exitosamente.")

    return destination


def build_dataframe(data_dir: Optional[str] = None) -> pd.DataFrame:
    """
    Construye un DataFrame con las rutas de imágenes, categorías y splits.

    Recorre la estructura de carpetas:
        data/clothes/train/{category}/image.jpg
        data/clothes/test/{category}/image.jpg

    Args:
        data_dir: Directorio raíz de datos. Si es None, usa data/ del proyecto.

    Returns:
        DataFrame con columnas: image_path, category, split, filename
    """
    if data_dir is None:
        data_dir = str(DATA_DIR)

    clothes_dir = os.path.join(data_dir, "clothes")

    if not os.path.exists(clothes_dir):
        raise FileNotFoundError(
            f"No se encontró el directorio '{clothes_dir}'.\n"
            "Ejecuta primero download_dataset() para descargar los datos."
        )

    records = []
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for split in ["train", "test"]:
        split_dir = os.path.join(clothes_dir, split)
        if not os.path.exists(split_dir):
            print(f"Advertencia: No se encontró el directorio '{split_dir}'")
            continue

        for category in os.listdir(split_dir):
            category_dir = os.path.join(split_dir, category)
            if not os.path.isdir(category_dir):
                continue

            for filename in os.listdir(category_dir):
                ext = os.path.splitext(filename)[1].lower()
                if ext in valid_extensions:
                    image_path = os.path.join(category_dir, filename)
                    records.append({
                        "image_path": image_path,
                        "category": category,
                        "split": split,
                        "filename": filename,
                    })

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError(
            "No se encontraron imágenes en el dataset. "
            "Verifica la estructura de carpetas."
        )

    print(f"Dataset cargado: {len(df)} imágenes")
    print(f"  - Train: {len(df[df['split'] == 'train'])} imágenes")
    print(f"  - Test:  {len(df[df['split'] == 'test'])} imágenes")
    print(f"  - Categorías: {sorted(df['category'].unique())}")

    return df


def get_category_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Obtiene el conteo de imágenes por categoría y split.

    Args:
        df: DataFrame generado por build_dataframe().

    Returns:
        DataFrame con conteos por categoría y split.
    """
    return df.groupby(["category", "split"]).size().unstack(fill_value=0)


if __name__ == "__main__":
    # Descargar y cargar el dataset
    download_dataset()
    df = build_dataframe()
    print("\nDistribución del dataset:")
    print(get_category_counts(df))
