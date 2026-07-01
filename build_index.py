

import argparse
import os
import json
import numpy as np
import torch
import faiss
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

# Animals-10 trae las carpetas con nombres en italiano. Las traducimos
# a espanol para mostrar etiquetas legibles en los resultados.
LABELS_ES = {
    "cane": "perro",
    "cavallo": "caballo",
    "elefante": "elefante",
    "farfalla": "mariposa",
    "gallina": "gallina",
    "gatto": "gato",
    "mucca": "vaca",
    "pecora": "oveja",
    "ragno": "arana",
    "scoiattolo": "ardilla",
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_NAME = "openai/clip-vit-base-patch32"  # rapido y suficiente para el proyecto


def find_images(data_dir):
    """Recorre recursivamente data_dir y devuelve (rutas, etiquetas)."""
    paths, labels = [], []
    for root, _, files in os.walk(data_dir):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                full = os.path.join(root, f)
                folder = os.path.basename(os.path.dirname(full))
                paths.append(full)
                labels.append(LABELS_ES.get(folder, folder))
    return paths, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True,
                        help="Carpeta raiz del dataset (la que contiene las subcarpetas de animales)")
    parser.add_argument("--out_dir", default="index",
                        help="Carpeta donde se guarda el indice")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device}")

    print("Cargando modelo CLIP (la primera vez descarga ~600 MB)...")
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    print("Buscando imagenes...")
    paths, labels = find_images(args.data_dir)
    print(f"Se encontraron {len(paths)} imagenes")
    if len(paths) == 0:
        raise SystemExit("No se encontraron imagenes. Revisa la ruta --data_dir")

    all_embeddings = []
    valid_paths, valid_labels = [], []

    for i in tqdm(range(0, len(paths), args.batch_size), desc="Extrayendo embeddings"):
        batch_paths = paths[i:i + args.batch_size]
        batch_labels = labels[i:i + args.batch_size]
        images, ok_paths, ok_labels = [], [], []
        for p, l in zip(batch_paths, batch_labels):
            try:
                images.append(Image.open(p).convert("RGB"))
                ok_paths.append(p)
                ok_labels.append(l)
            except Exception:
                continue  # imagen corrupta -> se ignora

        if not images:
            continue

        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)

        with torch.no_grad():
            outputs = model.vision_model(pixel_values=pixel_values)
            pooled_output = outputs.pooler_output
            feats = model.visual_projection(pooled_output)

        # Normalizamos para que el producto interno = similaridad coseno
        feats = feats / feats.norm(dim=-1, keepdim=True)
        all_embeddings.append(feats.cpu().numpy())
        valid_paths.extend(ok_paths)    
        valid_labels.extend(ok_labels)

    embeddings = np.vstack(all_embeddings).astype("float32")
    dim = embeddings.shape[1]
    print(f"Matriz de embeddings: {embeddings.shape}")

    # IndexFlatIP = busqueda exacta por producto interno.
    # Con vectores normalizados esto equivale a similaridad coseno.
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    os.makedirs(args.out_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(args.out_dir, "images.faiss"))
    with open(os.path.join(args.out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"paths": valid_paths, "labels": valid_labels, "model": MODEL_NAME},
            f, ensure_ascii=False,
        )

    print(f"Listo. Indice con {index.ntotal} vectores guardado en '{args.out_dir}/'")


if __name__ == "__main__":
    main()
