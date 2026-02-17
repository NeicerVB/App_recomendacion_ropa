"""
Script de entrenamiento para fine-tuning de MobileNetV2 y ResNet50.

Pipeline:
1. Descargar/cargar dataset
2. Crear generadores con data augmentation
3. Fase 1: Transfer learning (capas base congeladas)
4. Fase 2: Fine-tuning (últimas capas descongeladas)
5. Evaluar en test set
6. Guardar modelos y métricas
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from data_loader import download_dataset, build_dataframe, DATA_DIR
from feature_extractor import (
    FeatureExtractor,
    create_data_generators,
    create_test_generator,
    MODELS_DIR,
)


def train_model(
    extractor: FeatureExtractor,
    model_name: str,
    train_gen,
    val_gen,
    epochs_phase1: int = 15,
    epochs_phase2: int = 10,
) -> dict:
    """
    Entrena un modelo en dos fases: transfer learning + fine-tuning.

    Args:
        extractor: Instancia de FeatureExtractor con el modelo construido.
        model_name: "mobilenet" o "resnet".
        train_gen: Generador de datos de entrenamiento.
        val_gen: Generador de datos de validación.
        epochs_phase1: Épocas para transfer learning (capas congeladas).
        epochs_phase2: Épocas para fine-tuning (capas descongeladas).

    Returns:
        Diccionario con historiales de entrenamiento.
    """
    model = (
        extractor.mobilenet_model
        if model_name == "mobilenet"
        else extractor.resnet_model
    )

    print(f"\n{'='*60}")
    print(f"  Entrenando {model_name.upper()}")
    print(f"{'='*60}")

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # --- Fase 1: Transfer Learning ---
    print(f"\n--- Fase 1: Transfer Learning ({epochs_phase1} épocas) ---")
    history_phase1 = model.fit(
        train_gen,
        epochs=epochs_phase1,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    # --- Fase 2: Fine-Tuning ---
    print(f"\n--- Fase 2: Fine-Tuning ({epochs_phase2} épocas) ---")
    extractor.unfreeze_for_fine_tuning(model_name)

    callbacks_ft = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-8,
            verbose=1,
        ),
    ]

    history_phase2 = model.fit(
        train_gen,
        epochs=epochs_phase2,
        validation_data=val_gen,
        callbacks=callbacks_ft,
        verbose=1,
    )

    return {
        "phase1": history_phase1.history,
        "phase2": history_phase2.history,
    }


def evaluate_model(model, test_gen, class_names: list) -> dict:
    """
    Evalúa un modelo en el test set y genera reporte de clasificación.

    Args:
        model: Modelo de Keras entrenado.
        test_gen: Generador de datos de test.
        class_names: Lista de nombres de categorías.

    Returns:
        Diccionario con métricas de evaluación.
    """
    print("\nEvaluando en test set...")
    test_loss, test_accuracy = model.evaluate(test_gen, verbose=1)
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_accuracy:.4f}")

    # Predicciones
    predictions = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes

    # Reporte de clasificación
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )
    print("\nReporte de clasificación:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Matriz de confusión
    cm = confusion_matrix(y_true, y_pred)

    return {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "y_pred": y_pred.tolist(),
        "y_true": y_true.tolist(),
    }


def plot_training_history(histories: dict, save_dir: str):
    """
    Genera gráficas del historial de entrenamiento.

    Args:
        histories: Dict con historiales por modelo.
        save_dir: Directorio donde guardar las gráficas.
    """
    os.makedirs(save_dir, exist_ok=True)

    for model_name, history_data in histories.items():
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"Entrenamiento - {model_name.upper()}", fontsize=14)

        # Combinar fases
        acc = history_data["phase1"]["accuracy"] + history_data["phase2"]["accuracy"]
        val_acc = (
            history_data["phase1"]["val_accuracy"]
            + history_data["phase2"]["val_accuracy"]
        )
        loss = history_data["phase1"]["loss"] + history_data["phase2"]["loss"]
        val_loss = (
            history_data["phase1"]["val_loss"] + history_data["phase2"]["val_loss"]
        )

        phase1_epochs = len(history_data["phase1"]["accuracy"])

        # Accuracy
        axes[0].plot(acc, label="Train", linewidth=2)
        axes[0].plot(val_acc, label="Validación", linewidth=2)
        axes[0].axvline(
            x=phase1_epochs - 1,
            color="red",
            linestyle="--",
            alpha=0.5,
            label="Inicio Fine-Tuning",
        )
        axes[0].set_title("Accuracy")
        axes[0].set_xlabel("Época")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Loss
        axes[1].plot(loss, label="Train", linewidth=2)
        axes[1].plot(val_loss, label="Validación", linewidth=2)
        axes[1].axvline(
            x=phase1_epochs - 1,
            color="red",
            linestyle="--",
            alpha=0.5,
            label="Inicio Fine-Tuning",
        )
        axes[1].set_title("Loss")
        axes[1].set_xlabel("Época")
        axes[1].set_ylabel("Loss")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(save_dir, f"training_history_{model_name}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Gráfica guardada: {path}")


def plot_confusion_matrices(evaluations: dict, class_names: list, save_dir: str):
    """
    Genera gráficas de matrices de confusión.

    Args:
        evaluations: Dict con resultados de evaluación por modelo.
        class_names: Lista de nombres de categorías.
        save_dir: Directorio donde guardar las gráficas.
    """
    os.makedirs(save_dir, exist_ok=True)

    for model_name, eval_data in evaluations.items():
        cm = np.array(eval_data["confusion_matrix"])

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(
            f"Matriz de Confusión - {model_name.upper()}\n"
            f"Accuracy: {eval_data['test_accuracy']:.2%}"
        )
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")

        plt.tight_layout()
        path = os.path.join(save_dir, f"confusion_matrix_{model_name}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Matriz de confusión guardada: {path}")


def main():
    """Pipeline principal de entrenamiento."""
    print("=" * 60)
    print("  SISTEMA DE RECOMENDACIÓN DE ROPA - ENTRENAMIENTO")
    print("=" * 60)

    # --- 1. Preparar datos ---
    print("\n[1/6] Descargando/verificando dataset...")
    download_dataset()
    build_dataframe()  # Verificar que el dataset existe

    train_dir = os.path.join(str(DATA_DIR), "clothes", "train")
    test_dir = os.path.join(str(DATA_DIR), "clothes", "test")

    # --- 2. Crear generadores ---
    print("\n[2/6] Creando generadores de datos...")
    train_gen, val_gen = create_data_generators(train_dir, batch_size=16)
    test_gen = create_test_generator(test_dir, batch_size=16)

    class_names = sorted(train_gen.class_indices.keys())
    num_classes = len(class_names)
    print(f"  Categorías ({num_classes}): {class_names}")
    print(f"  Imágenes de entrenamiento: {train_gen.samples}")
    print(f"  Imágenes de validación: {val_gen.samples}")
    print(f"  Imágenes de test: {test_gen.samples}")

    # --- 3. Construir modelos ---
    print("\n[3/6] Construyendo modelos...")
    extractor = FeatureExtractor(num_classes=num_classes)
    extractor.build_mobilenet(fine_tune_layers=20)
    extractor.build_resnet(fine_tune_layers=30)

    # --- 4. Entrenar ---
    print("\n[4/6] Entrenando modelos...")
    histories = {}

    histories["mobilenet"] = train_model(
        extractor, "mobilenet", train_gen, val_gen,
        epochs_phase1=15, epochs_phase2=10,
    )

    histories["resnet"] = train_model(
        extractor, "resnet", train_gen, val_gen,
        epochs_phase1=15, epochs_phase2=10,
    )

    # --- 5. Evaluar ---
    print("\n[5/6] Evaluando modelos...")
    evaluations = {}

    print("\n--- MobileNetV2 ---")
    evaluations["mobilenet"] = evaluate_model(
        extractor.mobilenet_model, test_gen, class_names
    )

    print("\n--- ResNet50 ---")
    evaluations["resnet"] = evaluate_model(
        extractor.resnet_model, test_gen, class_names
    )

    # --- 6. Guardar resultados ---
    print("\n[6/6] Guardando modelos y resultados...")
    extractor.save_models()

    # Guardar métricas
    metrics = {
        "timestamp": datetime.now().isoformat(),
        "class_names": class_names,
        "dataset_info": {
            "train_samples": train_gen.samples,
            "validation_samples": val_gen.samples,
            "test_samples": test_gen.samples,
        },
        "evaluations": {
            k: {key: val for key, val in v.items() if key != "y_pred" and key != "y_true"}
            for k, v in evaluations.items()
        },
    }

    metrics_path = os.path.join(str(MODELS_DIR), "training_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Métricas guardadas en: {metrics_path}")

    # Guardar class_names para uso posterior
    class_names_path = os.path.join(str(MODELS_DIR), "class_names.json")
    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False)

    # Gráficas
    plots_dir = os.path.join(str(MODELS_DIR), "plots")
    plot_training_history(histories, plots_dir)
    plot_confusion_matrices(evaluations, class_names, plots_dir)

    print("\n" + "=" * 60)
    print("  ENTRENAMIENTO COMPLETADO")
    print("=" * 60)
    print(f"  MobileNetV2 - Test Accuracy: {evaluations['mobilenet']['test_accuracy']:.2%}")
    print(f"  ResNet50    - Test Accuracy: {evaluations['resnet']['test_accuracy']:.2%}")
    print(f"\n  Modelos guardados en: {MODELS_DIR}")
    print(f"  Gráficas guardadas en: {plots_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
