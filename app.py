"""
App de Recomendación de Ropa - Interfaz Streamlit

Aplicación web interactiva para buscar prendas de ropa similares
usando embeddings de MobileNetV2 y ResNet50 con fine-tuning.

Ejecutar con:
    streamlit run app.py
"""

import os
import sys
from pathlib import Path

# Agregar src/ al path (antes de las importaciones del proyecto)
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from recommender import ClothingRecommender  # noqa: E402
from utils import (  # noqa: E402
    translate_category,
    get_similarity_label,
    save_uploaded_image,
    CATEGORY_TRANSLATIONS,
)

# =====================================================================
# Configuración de la página
# =====================================================================
st.set_page_config(
    page_title="Recomendador de Ropa",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# Inicializar session_state (persistencia entre reruns de Streamlit)
# =====================================================================
if "selected_index" not in st.session_state:
    st.session_state.selected_index = None
if "selected_category" not in st.session_state:
    st.session_state.selected_category = None

# =====================================================================
# CSS personalizado
# =====================================================================
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .similarity-high { color: #2E7D32; font-weight: bold; }
    .similarity-medium { color: #F57F17; font-weight: bold; }
    .similarity-low { color: #C62828; font-weight: bold; }
    .category-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 16px;
        background-color: #E3F2FD;
        color: #1565C0;
        font-size: 0.85rem;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# Cargar el recomendador (con cache)
# =====================================================================
@st.cache_resource
def load_recommender():
    """Carga el recomendador con los modelos y features pre-computados."""
    recommender = ClothingRecommender()
    try:
        recommender.load_data()
        return recommender, None
    except FileNotFoundError as e:
        return None, str(e)


# =====================================================================
# Callbacks para botones (persisten estado entre reruns de Streamlit)
# =====================================================================
def on_select_image(index: int, category: str):
    """Callback cuando se selecciona una imagen del catálogo."""
    st.session_state.selected_index = index
    st.session_state.selected_category = category


def on_clear_selection():
    """Callback para limpiar la selección actual."""
    st.session_state.selected_index = None
    st.session_state.selected_category = None


# =====================================================================
# Sidebar: Configuración
# =====================================================================
def render_sidebar():
    """Renderiza la barra lateral con opciones de configuración."""
    st.sidebar.image(
        "https://img.icons8.com/fluency/96/clothes.png",
        width=80,
    )
    st.sidebar.title("⚙️ Configuración")

    # Modo de uso
    mode = st.sidebar.radio(
        "Modo de búsqueda",
        ["📤 Subir imagen", "📂 Navegar catálogo"],
        help="Elige cómo quieres buscar prendas similares.",
        on_change=on_clear_selection,
    )

    st.sidebar.markdown("---")

    # Modelo
    model_option = st.sidebar.selectbox(
        "Modelo de embeddings",
        ["combined", "mobilenet", "resnet"],
        format_func=lambda x: {
            "combined": "🔗 Combinado (MobileNetV2 + ResNet50)",
            "mobilenet": "📱 MobileNetV2",
            "resnet": "🏗️ ResNet50",
        }[x],
        help=(
            "Cada modelo genera distintos embeddings y puede dar "
            "recomendaciones diferentes. Prueba cambiar el modelo "
            "después de seleccionar una prenda para comparar resultados."
        ),
    )

    # Top-N
    top_n = st.sidebar.slider(
        "Número de recomendaciones",
        min_value=1,
        max_value=20,
        value=6,
        help="Cantidad de prendas similares a mostrar cuando selecciones una imagen.",
    )

    # Filtro por categoría (aplica a los RESULTADOS, no al catálogo)
    st.sidebar.markdown("---")
    filter_category = st.sidebar.selectbox(
        "Filtrar recomendaciones por categoría",
        ["Todas"] + list(CATEGORY_TRANSLATIONS.keys()),
        format_func=lambda x: (
            "🏷️ Todas las categorías"
            if x == "Todas"
            else f"{translate_category(x)} ({x})"
        ),
        help=(
            "Filtra los RESULTADOS de las recomendaciones. "
            "Por ejemplo, selecciona una camiseta y filtra por 'Zapatos' "
            "para ver qué zapatos son visualmente similares a esa camiseta."
        ),
    )

    category_filter = None if filter_category == "Todas" else filter_category

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        **Acerca de:**
        Sistema de recomendación basado en
        similitud visual usando CNNs
        preentrenadas con fine-tuning.
        """
    )

    return mode, model_option, top_n, category_filter


# =====================================================================
# Funciones de visualización
# =====================================================================
def display_recommendations(recommendations: list, cols_per_row: int = 3):
    """Muestra las recomendaciones en una grilla con imágenes y scores."""
    if not recommendations:
        st.warning("No se encontraron recomendaciones con los filtros seleccionados.")
        return

    for i in range(0, len(recommendations), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, col in enumerate(cols):
            idx = i + j
            if idx >= len(recommendations):
                break

            rec = recommendations[idx]
            with col:
                try:
                    img = Image.open(rec["image_path"]).convert("RGB")
                    st.image(img, width="stretch")
                except Exception:
                    st.error(f"No se pudo cargar: {rec['filename']}")

                # Score de similitud con color
                score = rec["similarity"]
                label = get_similarity_label(score)

                if score >= 0.70:
                    color_class = "similarity-high"
                elif score >= 0.50:
                    color_class = "similarity-medium"
                else:
                    color_class = "similarity-low"

                st.markdown(
                    f'<span class="{color_class}">{score:.1%}</span> — {label}',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<span class="category-badge">'
                    f'{translate_category(rec["category"])}</span>',
                    unsafe_allow_html=True,
                )
                st.caption(rec["filename"])


def display_catalog_grid(
    recommender: ClothingRecommender,
    category: str,
    cols_per_row: int = 5,
):
    """Muestra imágenes del catálogo en una grilla seleccionable."""
    images = recommender.get_images_by_category(category)

    if not images:
        st.info(f"No hay imágenes en la categoría '{category}'.")
        return

    st.markdown(
        f"**{translate_category(category)}** — {len(images)} imágenes"
    )

    for i in range(0, len(images), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, col in enumerate(cols):
            idx = i + j
            if idx >= len(images):
                break

            item = images[idx]
            with col:
                try:
                    img = Image.open(item["image_path"]).convert("RGB")
                    st.image(img, width="stretch")
                except Exception:
                    st.error("Error")

                # Resaltar si es la imagen actualmente seleccionada
                is_selected = st.session_state.selected_index == item["index"]
                btn_label = "✅ Seleccionada" if is_selected else "Seleccionar"
                btn_type = "primary" if is_selected else "secondary"

                st.button(
                    btn_label,
                    key=f"cat_{category}_{idx}",
                    type=btn_type,
                    use_container_width=True,
                    on_click=on_select_image,
                    args=(item["index"], category),
                )


# =====================================================================
# Mostrar selección + recomendaciones (modo catálogo)
# =====================================================================
def _show_selection_and_recommendations(
    recommender: ClothingRecommender,
    model_option: str,
    top_n: int,
    category_filter,
):
    """Muestra la prenda seleccionada y sus recomendaciones."""
    selected_index = st.session_state.selected_index
    query_info = recommender.metadata[selected_index]

    col1, col2 = st.columns([1, 3])

    with col1:
        st.markdown("**Prenda seleccionada:**")
        try:
            query_img = Image.open(query_info["image_path"]).convert("RGB")
            st.image(query_img, width="stretch")
        except Exception:
            st.error("No se pudo cargar la imagen.")

        st.markdown(
            f'<span class="category-badge">'
            f'{translate_category(query_info["category"])}</span>',
            unsafe_allow_html=True,
        )
        st.caption(query_info["filename"])

        # Botón para volver al catálogo sin selección
        st.button(
            "← Volver al catálogo",
            on_click=on_clear_selection,
            use_container_width=True,
        )

    with col2:
        with st.spinner("🔍 Buscando prendas similares..."):
            recommendations = recommender.get_recommendations_from_index(
                image_index=selected_index,
                top_n=top_n,
                model_name=model_option,
                category_filter=category_filter,
            )

            st.markdown(
                f"### 🎯 Top {len(recommendations)} recomendaciones"
            )
            display_recommendations(recommendations, cols_per_row=3)

    st.markdown("---")


# =====================================================================
# Página principal
# =====================================================================
def main():
    """Punto de entrada principal de la aplicación."""

    # Header
    st.markdown(
        '<div class="main-header">👗 Recomendador de Ropa</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">'
        "Encuentra prendas similares usando inteligencia artificial"
        "</div>",
        unsafe_allow_html=True,
    )

    # Sidebar
    mode, model_option, top_n, category_filter = render_sidebar()

    # Cargar recomendador
    recommender, error = load_recommender()

    if error:
        st.error(
            f"⚠️ No se pudo cargar el sistema de recomendación.\n\n"
            f"**Error:** {error}\n\n"
            f"**Solución:** Ejecuta primero el entrenamiento:\n"
            f"```\n"
            f"cd src\n"
            f"python train.py\n"
            f"python build_index.py\n"
            f"```"
        )
        return

    # ---- Modo: Subir imagen ----
    if "Subir imagen" in mode:
        st.markdown("### 📤 Sube una imagen de ropa")
        st.markdown(
            "Sube una foto de una prenda y encontraremos las más parecidas del catálogo."
        )

        uploaded_file = st.file_uploader(
            "Selecciona una imagen",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Sube una foto de una prenda de ropa.",
        )

        if uploaded_file is not None:
            col1, col2 = st.columns([1, 2])

            with col1:
                st.markdown("**Tu imagen:**")
                uploaded_img = Image.open(uploaded_file).convert("RGB")
                st.image(uploaded_img, width="stretch")

            # Guardar temporalmente para procesar
            temp_path = save_uploaded_image(uploaded_file,
                                            save_dir=str(PROJECT_ROOT / "temp"))

            with col2:
                with st.spinner("🔍 Buscando prendas similares..."):
                    try:
                        recommendations = recommender.get_recommendations(
                            image_path=temp_path,
                            top_n=top_n,
                            model_name=model_option,
                            category_filter=category_filter,
                        )

                        st.markdown(
                            f"### 🎯 Top {len(recommendations)} recomendaciones"
                        )
                        display_recommendations(recommendations, cols_per_row=3)

                    except Exception as e:
                        st.error(f"Error al generar recomendaciones: {e}")

            # Limpiar archivo temporal
            try:
                os.remove(temp_path)
            except OSError:
                pass

    # ---- Modo: Navegar catálogo ----
    else:
        # Si hay una imagen seleccionada, mostrar recomendaciones arriba
        if st.session_state.selected_index is not None:
            st.markdown("### 🎯 Recomendaciones")
            st.markdown(
                "Prendas similares a la que seleccionaste del catálogo."
            )
            _show_selection_and_recommendations(
                recommender, model_option, top_n, category_filter
            )

        # Catálogo siempre visible debajo
        st.markdown("### 📂 Navega el catálogo")
        st.markdown(
            "Explora las prendas por categoría y haz clic en **Seleccionar** "
            "para ver prendas similares."
        )

        categories = recommender.get_categories()

        tabs = st.tabs(
            [f"{translate_category(cat)} ({cat})" for cat in categories]
        )

        for tab, category in zip(tabs, categories):
            with tab:
                display_catalog_grid(recommender, category)


if __name__ == "__main__":
    main()
