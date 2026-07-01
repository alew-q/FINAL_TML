"""
app.py
------------------------------------------------------------------
Buscador de imagenes de animales con DOS interfaces:
  1. Busqueda por texto   (texto  -> imagenes)
  2. Busqueda por imagen  (imagen -> imagenes)

Carga el indice FAISS pre-construido por build_index.py y el modelo
CLIP. Como el indice ya esta listo, cada busqueda es practicamente
instantanea sin importar cuantas imagenes tenga el dataset.

Uso:
    python -m streamlit run app.py
------------------------------------------------------------------
"""

import json
import os
import torch
import faiss
import streamlit as st
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

INDEX_DIR = "index"
TOP_K = 6


@st.cache_resource
def load_index():
    """Carga el indice FAISS y los metadatos."""
    index_path = os.path.join(INDEX_DIR, "images.faiss")
    meta_path = os.path.join(INDEX_DIR, "metadata.json")

    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        st.error("No se encontro el indice. Ejecuta primero: python build_index.py --data_dir raw-img --out_dir index")
        st.stop()

    index = faiss.read_index(index_path)

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    return index, meta


@st.cache_resource
def load_model(model_name):
    """Carga el modelo CLIP."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_name)

    return model, processor, device


def encode_text(query, model, processor, device):
    """Convierte una consulta textual en embedding CLIP normalizado."""
    inputs = processor(
        text=[query],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        pooled_output = outputs.pooler_output
        feats = model.text_projection(pooled_output)

    feats = feats / feats.norm(dim=-1, keepdim=True)

    return feats.cpu().numpy().astype("float32")


def encode_image(image, model, processor, device):
    """Convierte una imagen en embedding CLIP normalizado."""
    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    pixel_values = inputs["pixel_values"].to(device)

    with torch.no_grad():
        outputs = model.vision_model(pixel_values=pixel_values)
        pooled_output = outputs.pooler_output
        feats = model.visual_projection(pooled_output)

    feats = feats / feats.norm(dim=-1, keepdim=True)

    return feats.cpu().numpy().astype("float32")


def search(query_emb, index, meta, k=TOP_K):
    """Busca los k vecinos mas cercanos al embedding de consulta."""
    scores, ids = index.search(query_emb, k)

    results = []

    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue

        results.append({
            "path": meta["paths"][idx],
            "label": meta["labels"][idx],
            "score": float(score),
        })

    return results


def show_results(results):
    """Muestra los resultados en una grilla de 3 columnas."""
    if not results:
        st.warning("No se encontraron resultados.")
        return

    cols = st.columns(3)

    for i, r in enumerate(results):
        with cols[i % 3]:
            try:
                st.image(r["path"], use_container_width=True)
            except Exception:
                st.write("(imagen no disponible)")

            st.caption(f"{r['label']} · sim: {r['score']:.2f}")


# ----------------------------- UI -----------------------------

st.set_page_config(
    page_title="Buscador de Animales",
    layout="wide"
)

st.title("Buscador de imagenes de animales (CLIP + FAISS)")

index, meta = load_index()
model, processor, device = load_model(meta["model"])

tab_texto, tab_imagen = st.tabs([
    "Busqueda por texto",
    "Busqueda por imagen"
])


# --- Interfaz 1: texto -> imagen ---

with tab_texto:
    col1, col2 = st.columns([4, 1])

    with col1:
        query = st.text_input(
            "Consulta",
            placeholder="gato, perro, caballo, elefante, mariposa...",
            label_visibility="collapsed",
        )

    with col2:
        buscar_txt = st.button(
            "Search",
            key="btn_txt",
            use_container_width=True
        )

    if buscar_txt:
        if not query.strip():
            st.warning("Escribe una consulta primero.")
        else:
            query_emb = encode_text(
                query=query.strip(),
                model=model,
                processor=processor,
                device=device
            )

            results = search(query_emb, index, meta)
            show_results(results)


# --- Interfaz 2: imagen -> imagen ---

with tab_imagen:
    uploaded = st.file_uploader(
        "Subir imagen de tu computadora",
        type=["jpg", "jpeg", "png", "webp"],
    )

    buscar_img = st.button(
        "Search",
        key="btn_img"
    )

    if uploaded is not None:
        st.image(
            uploaded,
            width=220,
            caption="Imagen de consulta"
        )

    if buscar_img:
        if uploaded is None:
            st.warning("Sube una imagen primero.")
        else:
            img = Image.open(uploaded).convert("RGB")

            query_emb = encode_image(
                image=img,
                model=model,
                processor=processor,
                device=device
            )

            results = search(query_emb, index, meta)
            show_results(results)