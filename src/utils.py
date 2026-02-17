"""
Funciones utilitarias para el sistema de recomendación de ropa.
"""

import os
import numpy as np
from PIL import Image
from typing import Optional


def clean_text(text: str) -> str:
    """Limpiar texto para procesamiento."""
    return text.strip().lower()


def format_output(recommendations: list):
    """Formatear las recomendaciones para mostrar al usuario."""
    for i, rec in enumerate(recommendations, 1):
        if isinstance(rec, dict):
            category = rec.get("category", "Desconocida")
            similarity = rec.get("similarity", 0.0)
            filename = rec.get("filename", "")
            print(f"{i}. [{category}] {filename} (similitud: {similarity:.2%})")
        else:
            print(f"{i}. {rec}")


def load_and_preprocess_image(
    image_path: str,
    target_size: tuple = (224, 224),
) -> Image.Image:
    """
    Carga y preprocesa una imagen para visualización.

    Args:
        image_path: Ruta a la imagen.
        target_size: Tamaño deseado (ancho, alto).

    Returns:
        Imagen PIL redimensionada.
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    return img


def load_image_for_display(
    image_path: str,
    max_size: int = 400,
) -> Image.Image:
    """
    Carga una imagen manteniendo el aspect ratio para visualización.

    Args:
        image_path: Ruta a la imagen.
        max_size: Tamaño máximo del lado más largo.

    Returns:
        Imagen PIL redimensionada.
    """
    img = Image.open(image_path).convert("RGB")
    ratio = min(max_size / img.width, max_size / img.height)
    new_size = (int(img.width * ratio), int(img.height * ratio))
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    return img


def get_category_from_path(image_path: str) -> str:
    """
    Extrae la categoría de una imagen a partir de su ruta.

    Asume la estructura: .../split/category/filename.jpg

    Args:
        image_path: Ruta de la imagen.

    Returns:
        Nombre de la categoría.
    """
    parts = os.path.normpath(image_path).split(os.sep)
    # La categoría es el penúltimo directorio
    if len(parts) >= 2:
        return parts[-2]
    return "Desconocida"


def get_similarity_label(score: float) -> str:
    """
    Convierte un score de similitud en una etiqueta descriptiva.

    Args:
        score: Score de similitud coseno (0.0 - 1.0).

    Returns:
        Etiqueta descriptiva.
    """
    if score >= 0.95:
        return "Casi idéntico"
    elif score >= 0.85:
        return "Muy similar"
    elif score >= 0.70:
        return "Similar"
    elif score >= 0.50:
        return "Algo similar"
    else:
        return "Poco similar"


def validate_image_path(path: str) -> bool:
    """
    Verifica que un archivo existe y es una imagen válida.

    Args:
        path: Ruta al archivo.

    Returns:
        True si es una imagen válida.
    """
    if not os.path.exists(path):
        return False

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ext = os.path.splitext(path)[1].lower()
    if ext not in valid_extensions:
        return False

    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def save_uploaded_image(uploaded_file, save_dir: str = "temp") -> str:
    """
    Guarda una imagen subida por el usuario (desde Streamlit) en disco.

    Args:
        uploaded_file: Archivo subido (st.UploadedFile).
        save_dir: Directorio donde guardar.

    Returns:
        Ruta al archivo guardado.
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, uploaded_file.name)

    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return save_path


# Mapeo de categorías a español
CATEGORY_TRANSLATIONS = {
    "T-Shirts": "Camisetas",
    "Shirts": "Camisas",
    "Pants": "Pantalones",
    "Shorts": "Shorts",
    "Shoes": "Zapatos",
    "Sneakers": "Zapatillas",
}


def translate_category(category: str) -> str:
    """
    Traduce el nombre de una categoría al español.

    Args:
        category: Nombre de la categoría en inglés.

    Returns:
        Nombre traducido al español.
    """
    return CATEGORY_TRANSLATIONS.get(category, category)
