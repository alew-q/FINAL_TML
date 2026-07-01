# Buscador de imágenes de animales (CLIP + FAISS)

Sistema de búsqueda multimodal sobre el dataset **Animals-10**:
- **Búsqueda por texto** → imágenes (ej: "a sleeping cat")
- **Búsqueda por imagen** → imágenes similares (subes una foto)

## Arquitectura

```
                 OFFLINE (1 sola vez)              ONLINE (cada búsqueda)
   imágenes ──► CLIP ──► embeddings ──► índice     consulta ──► CLIP ──► FAISS ──► top 6
                                         FAISS                            (rápido)
   [ build_index.py ]                              [ app.py ]
```

La separación **offline / online** es la clave de la escalabilidad: los
embeddings se calculan una sola vez y se guardan en un índice FAISS.
Las búsquedas posteriores no recalculan nada, solo consultan el índice,
así que la velocidad se mantiene aunque el dataset crezca mucho.

## 1. Instalación

```bash
pip install -r requirements.txt
```

## 2. Descargar el dataset

Animals-10 está en Kaggle: `alessiocorrado99/animals10`.
Descárgalo y descomprímelo. Quedará una carpeta `raw-img/` con 10
subcarpetas (una por animal).

## 3. Construir el índice (offline, una sola vez)

```bash
python build_index.py --data_dir raw-img --out_dir index
```

Esto crea la carpeta `index/` con:
- `images.faiss` → índice vectorial
- `metadata.json` → rutas y etiquetas de cada imagen

> La primera vez descarga el modelo CLIP (~600 MB). Con GPU tarda pocos
> minutos; con CPU puede tomar más, pero solo se hace una vez.

## 4. Lanzar la app

```bash
streamlit run app.py
```

Se abre en el navegador con las dos pestañas de búsqueda.

## Notas de escalabilidad (para el informe)

- **Índice FAISS**: ahora usamos `IndexFlatIP` (búsqueda exacta), ideal
  hasta cientos de miles de vectores. Para millones, se cambia a un
  índice aproximado como `IndexIVFFlat` o `IndexHNSWFlat` con muy poco
  código, ganando velocidad a cambio de precisión mínima.
- **Procesamiento por lotes (batches)** al extraer embeddings → mejor uso
  de GPU/CPU.
- **Separación cómputo / consulta**: agregar nuevas imágenes solo requiere
  `index.add(nuevos_embeddings)`, sin reprocesar todo.
- **Siguiente nivel**: migrar el índice a una base de datos vectorial
  (Qdrant, Milvus, Weaviate) para persistencia, filtros por metadatos y
  escalado horizontal.
- **Modelo**: `clip-vit-base-patch32` por velocidad; se puede subir a
  `clip-vit-large-patch14` para mayor calidad cambiando solo `MODEL_NAME`.
```
