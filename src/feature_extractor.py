"""
Módulo de extracción de características usando CNNs preentrenadas.

Implementa fine-tuning y transferencia de aprendizaje con MobileNetV2 y ResNet50
para extraer embeddings de imágenes de ropa.
"""

import os
import numpy as np
from pathlib import Path
from typing import Literal, Optional

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from sklearn.preprocessing import normalize


# Configuraciones por defecto
IMG_SIZE = (224, 224)
MOBILENET_EMBEDDING_DIM = 1280
RESNET_EMBEDDING_DIM = 2048
COMBINED_EMBEDDING_DIM = MOBILENET_EMBEDDING_DIM + RESNET_EMBEDDING_DIM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


class FeatureExtractor:
    """
    Extractor de características usando MobileNetV2 y/o ResNet50 con fine-tuning.

    Puede operar en dos modos:
    - Entrenamiento: Fine-tuning sobre el dataset de ropa (clasificación de categorías).
    - Extracción: Usar los modelos fine-tuned para extraer embeddings de imágenes.
    """

    def __init__(self, num_classes: int = 6, img_size: tuple = IMG_SIZE):
        """
        Inicializa el extractor de características.

        Args:
            num_classes: Número de categorías de ropa.
            img_size: Tamaño de entrada de las imágenes (alto, ancho).
        """
        self.num_classes = num_classes
        self.img_size = img_size
        self.mobilenet_model = None
        self.resnet_model = None
        self.mobilenet_extractor = None
        self.resnet_extractor = None

    def build_mobilenet(self, fine_tune_layers: int = 20) -> tf.keras.Model:
        """
        Construye el modelo MobileNetV2 para fine-tuning.

        Args:
            fine_tune_layers: Número de capas finales a descongelar para fine-tuning.

        Returns:
            Modelo compilado listo para entrenamiento.
        """
        base_model = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=(*self.img_size, 3),
        )

        # Congelar todas las capas base
        base_model.trainable = False

        # Construir modelo de clasificación
        inputs = tf.keras.Input(shape=(*self.img_size, 3))
        x = mobilenet_preprocess(inputs)
        x = base_model(x, training=False)
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.3)(x)
        x = Dense(256, activation="relu", name="embedding_dense")(x)
        x = Dropout(0.2)(x)
        outputs = Dense(self.num_classes, activation="softmax", name="classifier")(x)

        model = Model(inputs, outputs, name="mobilenet_classifier")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        self.mobilenet_model = model
        self._base_mobilenet = base_model
        self._fine_tune_layers_mobilenet = fine_tune_layers
        return model

    def build_resnet(self, fine_tune_layers: int = 30) -> tf.keras.Model:
        """
        Construye el modelo ResNet50 para fine-tuning.

        Args:
            fine_tune_layers: Número de capas finales a descongelar para fine-tuning.

        Returns:
            Modelo compilado listo para entrenamiento.
        """
        base_model = ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=(*self.img_size, 3),
        )

        # Congelar todas las capas base
        base_model.trainable = False

        # Construir modelo de clasificación
        inputs = tf.keras.Input(shape=(*self.img_size, 3))
        x = resnet_preprocess(inputs)
        x = base_model(x, training=False)
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.3)(x)
        x = Dense(512, activation="relu", name="embedding_dense")(x)
        x = Dropout(0.2)(x)
        outputs = Dense(self.num_classes, activation="softmax", name="classifier")(x)

        model = Model(inputs, outputs, name="resnet_classifier")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        self.resnet_model = model
        self._base_resnet = base_model
        self._fine_tune_layers_resnet = fine_tune_layers
        return model

    def unfreeze_for_fine_tuning(
        self, model_name: Literal["mobilenet", "resnet"] = "mobilenet"
    ):
        """
        Descongela las últimas capas de la base para fine-tuning con learning rate bajo.

        Debe llamarse después de la fase inicial de entrenamiento (transfer learning).

        Args:
            model_name: Nombre del modelo a descongelar.
        """
        if model_name == "mobilenet":
            base = self._base_mobilenet
            model = self.mobilenet_model
            fine_tune_layers = self._fine_tune_layers_mobilenet
        else:
            base = self._base_resnet
            model = self.resnet_model
            fine_tune_layers = self._fine_tune_layers_resnet

        base.trainable = True

        # Congelar todas excepto las últimas `fine_tune_layers`
        for layer in base.layers[:-fine_tune_layers]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        print(
            f"[{model_name}] Descongeladas las últimas {fine_tune_layers} capas "
            f"para fine-tuning."
        )

    def _build_extractor(
        self, model: tf.keras.Model, model_name: str
    ) -> tf.keras.Model:
        """
        Construye un modelo extractor de features a partir del modelo de clasificación.

        Toma la salida de la capa 'embedding_dense' (antes del clasificador)
        como embedding del contenido visual.

        Args:
            model: Modelo de clasificación entrenado.
            model_name: Nombre del modelo ("mobilenet" o "resnet").

        Returns:
            Modelo extractor que produce vectores de embedding.
        """
        # Encontrar la capa de embedding
        embedding_layer = model.get_layer("embedding_dense")
        extractor = Model(
            inputs=model.input,
            outputs=embedding_layer.output,
            name=f"{model_name}_extractor",
        )
        return extractor

    def setup_extractors(self):
        """
        Configura los extractores de features usando los modelos entrenados.

        Debe llamarse después de entrenar o cargar los modelos.
        """
        if self.mobilenet_model is not None:
            self.mobilenet_extractor = self._build_extractor(
                self.mobilenet_model, "mobilenet"
            )
            print("Extractor MobileNetV2 configurado (256-d)")

        if self.resnet_model is not None:
            self.resnet_extractor = self._build_extractor(
                self.resnet_model, "resnet"
            )
            print("Extractor ResNet50 configurado (512-d)")

    def load_and_preprocess_image(self, img_path: str) -> np.ndarray:
        """
        Carga y preprocesa una imagen para los modelos.

        Args:
            img_path: Ruta a la imagen.

        Returns:
            Array numpy con la imagen preprocesada (1, 224, 224, 3).
        """
        img = keras_image.load_img(img_path, target_size=self.img_size)
        img_array = keras_image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        return img_array

    def extract_features(
        self,
        img_path: str,
        model_name: Literal["mobilenet", "resnet", "combined"] = "combined",
    ) -> np.ndarray:
        """
        Extrae el vector de features de una imagen.

        Args:
            img_path: Ruta a la imagen.
            model_name: Modelo a usar ("mobilenet", "resnet", "combined").

        Returns:
            Vector de features normalizado.
        """
        img_array = self.load_and_preprocess_image(img_path)

        if model_name == "mobilenet":
            if self.mobilenet_extractor is None:
                raise ValueError("Extractor MobileNetV2 no configurado.")
            features = self.mobilenet_extractor.predict(img_array, verbose=0).flatten()

        elif model_name == "resnet":
            if self.resnet_extractor is None:
                raise ValueError("Extractor ResNet50 no configurado.")
            features = self.resnet_extractor.predict(img_array, verbose=0).flatten()

        elif model_name == "combined":
            if self.mobilenet_extractor is None or self.resnet_extractor is None:
                raise ValueError("Ambos extractores deben estar configurados.")
            feat_mobile = self.mobilenet_extractor.predict(
                img_array, verbose=0
            ).flatten()
            feat_resnet = self.resnet_extractor.predict(
                img_array, verbose=0
            ).flatten()
            features = np.concatenate([feat_mobile, feat_resnet])

        else:
            raise ValueError(f"Modelo no reconocido: {model_name}")

        # Normalizar L2
        features = normalize(features.reshape(1, -1))[0]
        return features

    def extract_batch_features(
        self,
        image_paths: list,
        model_name: Literal["mobilenet", "resnet", "combined"] = "combined",
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Extrae features de un lote de imágenes.

        Args:
            image_paths: Lista de rutas a imágenes.
            model_name: Modelo a usar.
            batch_size: Tamaño del lote para procesamiento.

        Returns:
            Matriz numpy de features (n_images, embedding_dim).
        """
        all_features = []
        total = len(image_paths)

        for i in range(0, total, batch_size):
            batch_paths = image_paths[i : i + batch_size]
            batch_images = []

            for path in batch_paths:
                try:
                    img_array = self.load_and_preprocess_image(path)
                    batch_images.append(img_array[0])
                except Exception as e:
                    print(f"Error al cargar {path}: {e}")
                    # Usar imagen negra como fallback
                    batch_images.append(np.zeros((*self.img_size, 3)))

            batch_array = np.array(batch_images)

            if model_name == "mobilenet":
                feats = self.mobilenet_extractor.predict(batch_array, verbose=0)
            elif model_name == "resnet":
                feats = self.resnet_extractor.predict(batch_array, verbose=0)
            elif model_name == "combined":
                feat_m = self.mobilenet_extractor.predict(batch_array, verbose=0)
                feat_r = self.resnet_extractor.predict(batch_array, verbose=0)
                feats = np.concatenate([feat_m, feat_r], axis=1)
            else:
                raise ValueError(f"Modelo no reconocido: {model_name}")

            all_features.append(feats)
            print(f"  Procesadas {min(i + batch_size, total)}/{total} imágenes")

        features_matrix = np.vstack(all_features)
        # Normalizar L2 por fila
        features_matrix = normalize(features_matrix)
        return features_matrix

    def save_models(self, save_dir: Optional[str] = None):
        """
        Guarda los modelos entrenados en disco.

        Args:
            save_dir: Directorio de destino. Si es None, usa models/ del proyecto.
        """
        if save_dir is None:
            save_dir = str(MODELS_DIR)

        os.makedirs(save_dir, exist_ok=True)

        if self.mobilenet_model is not None:
            path = os.path.join(save_dir, "mobilenet_finetuned.keras")
            self.mobilenet_model.save(path)
            print(f"MobileNetV2 guardado en: {path}")

        if self.resnet_model is not None:
            path = os.path.join(save_dir, "resnet_finetuned.keras")
            self.resnet_model.save(path)
            print(f"ResNet50 guardado en: {path}")

    def load_models(self, load_dir: Optional[str] = None):
        """
        Carga modelos entrenados desde disco.

        Args:
            load_dir: Directorio con los modelos. Si es None, usa models/ del proyecto.
        """
        if load_dir is None:
            load_dir = str(MODELS_DIR)

        mobilenet_path = os.path.join(load_dir, "mobilenet_finetuned.keras")
        resnet_path = os.path.join(load_dir, "resnet_finetuned.keras")

        if os.path.exists(mobilenet_path):
            self.mobilenet_model = tf.keras.models.load_model(mobilenet_path)
            print(f"MobileNetV2 cargado desde: {mobilenet_path}")
        else:
            print(f"No se encontró el modelo MobileNetV2 en {mobilenet_path}")

        if os.path.exists(resnet_path):
            self.resnet_model = tf.keras.models.load_model(resnet_path)
            print(f"ResNet50 cargado desde: {resnet_path}")
        else:
            print(f"No se encontró el modelo ResNet50 en {resnet_path}")

        self.setup_extractors()


def create_data_generators(
    data_dir: str,
    img_size: tuple = IMG_SIZE,
    batch_size: int = 32,
    validation_split: float = 0.2,
) -> tuple:
    """
    Crea generadores de datos con data augmentation para entrenamiento.

    Args:
        data_dir: Ruta al directorio train/ del dataset.
        img_size: Tamaño de las imágenes.
        batch_size: Tamaño del lote.
        validation_split: Proporción de datos para validación.

    Returns:
        Tupla (train_generator, validation_generator).
    """
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.15,
        shear_range=0.15,
        fill_mode="nearest",
        validation_split=validation_split,
    )

    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )

    validation_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    return train_generator, validation_generator


def create_test_generator(
    test_dir: str, img_size: tuple = IMG_SIZE, batch_size: int = 32
):
    """
    Crea un generador de datos para evaluación (sin augmentation).

    Args:
        test_dir: Ruta al directorio test/ del dataset.
        img_size: Tamaño de las imágenes.
        batch_size: Tamaño del lote.

    Returns:
        Generador de test.
    """
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator()

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    return test_generator
