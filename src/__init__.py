"""
App de Recomendación de Ropa

Sistema de recomendación basado en similitud visual usando
MobileNetV2 y ResNet50 con fine-tuning.
"""

from .recommender import ClothingRecommender
from .feature_extractor import FeatureExtractor
from .data_loader import download_dataset, build_dataframe
from .utils import (
    clean_text,
    format_output,
    load_and_preprocess_image,
    translate_category,
    get_similarity_label,
)

__version__ = "1.0.0"
__all__ = [
    "ClothingRecommender",
    "FeatureExtractor",
    "download_dataset",
    "build_dataframe",
    "clean_text",
    "format_output",
    "load_and_preprocess_image",
    "translate_category",
    "get_similarity_label",
]
