"""
Script para pre-computar y almacenar los features de todas las imágenes del dataset.

Carga los modelos fine-tuned, extrae embeddings de cada imagen y los serializa
con joblib para uso rápido en la app de Streamlit.
"""

import os
from typing import Optional

import joblib

from data_loader import build_dataframe
from feature_extractor import FeatureExtractor, MODELS_DIR


def build_feature_index(
    model_names: Optional[list] = None,
    save_dir: Optional[str] = None,
    batch_size: int = 32,
):
    """
    Pre-computa features de todas las imágenes del dataset y las guarda en disco.

    Args:
        model_names: Lista de modelos a usar. Default: ["mobilenet", "resnet", "combined"].
        save_dir: Directorio donde guardar los archivos. Default: models/.
        batch_size: Tamaño del lote para extracción de features.
    """
    if model_names is None:
        model_names = ["mobilenet", "resnet", "combined"]

    if save_dir is None:
        save_dir = str(MODELS_DIR)

    os.makedirs(save_dir, exist_ok=True)

    # --- 1. Cargar datos ---
    print("[1/4] Cargando metadata del dataset...")
    df = build_dataframe()
    image_paths = df["image_path"].tolist()

    # --- 2. Cargar modelos ---
    print("\n[2/4] Cargando modelos fine-tuned...")
    extractor = FeatureExtractor()
    extractor.load_models(save_dir)

    # --- 3. Extraer features ---
    print("\n[3/4] Extrayendo features...")

    for model_name in model_names:
        print(f"\n  Extrayendo con {model_name.upper()}...")
        features = extractor.extract_batch_features(
            image_paths, model_name=model_name, batch_size=batch_size
        )

        # Guardar features
        features_path = os.path.join(save_dir, f"features_{model_name}.pkl")
        joblib.dump(features, features_path)
        print(f"  Features guardados: {features_path}")
        print(f"  Dimensiones: {features.shape}")

    # --- 4. Guardar metadata ---
    print("\n[4/4] Guardando metadata...")
    metadata = df[["image_path", "category", "split", "filename"]].to_dict("records")
    metadata_path = os.path.join(save_dir, "metadata.pkl")
    joblib.dump(metadata, metadata_path)
    print(f"Metadata guardada: {metadata_path}")

    # Resumen
    print("\n" + "=" * 60)
    print("  ÍNDICE DE FEATURES CONSTRUIDO")
    print("=" * 60)
    print(f"  Imágenes procesadas: {len(image_paths)}")
    print(f"  Modelos usados: {model_names}")
    print(f"  Archivos generados en: {save_dir}")

    for model_name in model_names:
        features_path = os.path.join(save_dir, f"features_{model_name}.pkl")
        size_mb = os.path.getsize(features_path) / (1024 * 1024)
        print(f"    - features_{model_name}.pkl ({size_mb:.2f} MB)")

    print("=" * 60)


if __name__ == "__main__":
    build_feature_index()
