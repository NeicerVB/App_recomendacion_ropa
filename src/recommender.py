"""
Sistema de recomendación de ropa basado en similitud visual.

Utiliza embeddings pre-computados de MobileNetV2 y ResNet50 para encontrar
las prendas más similares a una imagen de consulta mediante similitud coseno.
"""

import os
import json
import numpy as np
import joblib
from pathlib import Path
from typing import Optional, Literal

from sklearn.metrics.pairwise import cosine_similarity

from feature_extractor import FeatureExtractor, MODELS_DIR


class ClothingRecommender:
    """
    Recomendador de ropa que busca prendas visualmente similares
    usando embeddings de CNNs fine-tuned.
    """

    def __init__(self, models_dir: str = None):
        """
        Inicializa el recomendador.

        Args:
            models_dir: Directorio con los modelos y features pre-computados.
        """
        self.models_dir = models_dir or str(MODELS_DIR)
        self.features = {}  # {model_name: numpy array}
        self.metadata = []  # Lista de dicts con info de cada imagen
        self.class_names = []
        self.extractor = None
        self._loaded = False

    def load_data(self):
        """
        Carga los features pre-computados y metadata desde disco.

        Carga features de todos los modelos disponibles (mobilenet, resnet, combined)
        y la metadata de las imágenes.
        """
        print("Cargando datos del recomendador...")

        # Cargar metadata
        metadata_path = os.path.join(self.models_dir, "metadata.pkl")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"No se encontró metadata en {metadata_path}.\n"
                "Ejecuta primero: python src/build_index.py"
            )
        self.metadata = joblib.load(metadata_path)
        print(f"  Metadata cargada: {len(self.metadata)} imágenes")

        # Cargar features disponibles
        for model_name in ["mobilenet", "resnet", "combined"]:
            features_path = os.path.join(
                self.models_dir, f"features_{model_name}.pkl"
            )
            if os.path.exists(features_path):
                self.features[model_name] = joblib.load(features_path)
                print(
                    f"  Features {model_name}: {self.features[model_name].shape}"
                )

        if not self.features:
            raise FileNotFoundError(
                "No se encontraron archivos de features.\n"
                "Ejecuta primero: python src/build_index.py"
            )

        # Cargar class_names
        class_names_path = os.path.join(self.models_dir, "class_names.json")
        if os.path.exists(class_names_path):
            with open(class_names_path, "r", encoding="utf-8") as f:
                self.class_names = json.load(f)
            print(f"  Categorías: {self.class_names}")

        # Cargar extractor para imágenes nuevas
        self.extractor = FeatureExtractor()
        self.extractor.load_models(self.models_dir)

        self._loaded = True
        print("Recomendador listo.")

    def preprocess(self, image_path: str) -> np.ndarray:
        """
        Preprocesa una imagen de consulta y extrae su vector de features.

        Args:
            image_path: Ruta a la imagen de consulta.

        Returns:
            Vector de features normalizado.
        """
        if self.extractor is None:
            raise RuntimeError("El extractor no está cargado. Ejecuta load_data() primero.")

        return self.extractor.load_and_preprocess_image(image_path)

    def get_recommendations(
        self,
        image_path: str,
        top_n: int = 5,
        model_name: Literal["mobilenet", "resnet", "combined"] = "combined",
        category_filter: Optional[str] = None,
        exclude_self: bool = True,
    ) -> list:
        """
        Genera recomendaciones de prendas similares a la imagen dada.

        Args:
            image_path: Ruta a la imagen de consulta.
            top_n: Número de recomendaciones a devolver.
            model_name: Modelo de features a usar.
            category_filter: Filtrar resultados por categoría (ej: "Shoes").
            exclude_self: Si True, excluye la misma imagen de los resultados.

        Returns:
            Lista de dicts con: image_path, category, similarity, filename.
        """
        if not self._loaded:
            raise RuntimeError("Datos no cargados. Ejecuta load_data() primero.")

        if model_name not in self.features:
            available = list(self.features.keys())
            raise ValueError(
                f"Features del modelo '{model_name}' no disponibles. "
                f"Disponibles: {available}"
            )

        # Extraer features de la imagen de consulta
        query_features = self.extractor.extract_features(
            image_path, model_name=model_name
        )
        query_features = query_features.reshape(1, -1)

        # Calcular similitud coseno contra todas las imágenes del catálogo
        catalog_features = self.features[model_name]
        similarities = cosine_similarity(query_features, catalog_features)[0]

        # Crear índices con sus scores
        scored_indices = list(enumerate(similarities))

        # Filtrar por categoría si se especifica
        if category_filter is not None:
            scored_indices = [
                (idx, score)
                for idx, score in scored_indices
                if self.metadata[idx]["category"] == category_filter
            ]

        # Excluir la misma imagen si es del catálogo
        if exclude_self:
            query_path_norm = os.path.normpath(image_path)
            scored_indices = [
                (idx, score)
                for idx, score in scored_indices
                if os.path.normpath(self.metadata[idx]["image_path"]) != query_path_norm
            ]

        # Ordenar por similitud descendente
        scored_indices.sort(key=lambda x: x[1], reverse=True)

        # Tomar top-N
        recommendations = []
        for idx, score in scored_indices[:top_n]:
            rec = {
                "image_path": self.metadata[idx]["image_path"],
                "category": self.metadata[idx]["category"],
                "filename": self.metadata[idx]["filename"],
                "similarity": float(score),
                "split": self.metadata[idx]["split"],
            }
            recommendations.append(rec)

        return recommendations

    def get_recommendations_from_index(
        self,
        image_index: int,
        top_n: int = 5,
        model_name: Literal["mobilenet", "resnet", "combined"] = "combined",
        category_filter: Optional[str] = None,
    ) -> list:
        """
        Genera recomendaciones a partir del índice de una imagen del catálogo.

        Más eficiente que get_recommendations() porque no necesita re-extraer features.

        Args:
            image_index: Índice de la imagen en el catálogo.
            top_n: Número de recomendaciones.
            model_name: Modelo de features a usar.
            category_filter: Filtrar por categoría.

        Returns:
            Lista de dicts con recomendaciones.
        """
        if not self._loaded:
            raise RuntimeError("Datos no cargados. Ejecuta load_data() primero.")

        if model_name not in self.features:
            raise ValueError(f"Features del modelo '{model_name}' no disponibles.")

        catalog_features = self.features[model_name]
        query_features = catalog_features[image_index].reshape(1, -1)

        similarities = cosine_similarity(query_features, catalog_features)[0]

        scored_indices = list(enumerate(similarities))

        # Excluir la imagen de consulta
        scored_indices = [
            (idx, score) for idx, score in scored_indices if idx != image_index
        ]

        # Filtrar por categoría
        if category_filter is not None:
            scored_indices = [
                (idx, score)
                for idx, score in scored_indices
                if self.metadata[idx]["category"] == category_filter
            ]

        scored_indices.sort(key=lambda x: x[1], reverse=True)

        recommendations = []
        for idx, score in scored_indices[:top_n]:
            rec = {
                "image_path": self.metadata[idx]["image_path"],
                "category": self.metadata[idx]["category"],
                "filename": self.metadata[idx]["filename"],
                "similarity": float(score),
                "split": self.metadata[idx]["split"],
                "index": idx,
            }
            recommendations.append(rec)

        return recommendations

    def get_categories(self) -> list:
        """Retorna la lista de categorías disponibles."""
        if not self.metadata:
            return self.class_names
        return sorted(set(item["category"] for item in self.metadata))

    def get_catalog_size(self) -> int:
        """Retorna el número total de imágenes en el catálogo."""
        return len(self.metadata)

    def get_images_by_category(self, category: str) -> list:
        """
        Retorna todas las imágenes de una categoría específica.

        Args:
            category: Nombre de la categoría.

        Returns:
            Lista de dicts con info de las imágenes.
        """
        return [
            {**item, "index": idx}
            for idx, item in enumerate(self.metadata)
            if item["category"] == category
        ]
