# ingest_images_neo4j.py

import os
import uuid
from pathlib import Path

from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

# ---------- CONFIGURACIÓN ----------

# IP pública de tu EC2
NEO4J_URI = "bolt://3.90.143.84:7687"   # cambia si tienes otra
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password123"            # o la nueva que pusiste en el browser

IMAGES_DIR = "imagenes"   # carpeta local con las imágenes (en tu laptop)

# ---------- MODELOS ----------

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-large"
).to(device)

# SentenceTransformer para embeddings (768 dims, igual que antes)
emb_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

# ---------- NEO4J DRIVER ----------

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def setup_indexes():
    """
    Crear índice vectorial para imágenes en Neo4j.
    Solo necesitas ejecutarlo una vez por base de datos.
    """
    query = """
    CREATE VECTOR INDEX image_embeddings IF NOT EXISTS
    FOR (n:Imagen) ON (n.embedding)
    OPTIONS {indexConfig: {
      `vector.dimensions`: 768,
      `vector.similarity_function`: 'cosine'
    }}
    """
    with driver.session() as session:
        session.run(query)
    print("✓ Índice vectorial 'image_embeddings' creado (o ya existía)")


# ---------- CAPTIONING ----------

def generate_caption(image_path: str) -> str:
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    out = blip_model.generate(**inputs, max_length=64)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption


# ---------- INGESTA EN NEO4J ----------

def ingest_image(local_path: str):
    """
    Procesa 1 imagen:
    - Genera caption con BLIP
    - Calcula embedding del caption
    - Crea nodo (:Imagen) en Neo4j
    """
    print(f"Procesando imagen: {local_path}")
    caption = generate_caption(local_path)
    embedding = emb_model.encode(caption).tolist()  # convertir a lista para Neo4j
    img_id = str(uuid.uuid4())

    metadata_source = "local_directory"

    with driver.session() as session:
        session.run(
            """
            CREATE (i:Imagen {
                id: $id,
                path: $path,
                caption: $caption,
                embedding: $embedding,
                source: $source
            })
            """,
            id=img_id,
            path=local_path,
            caption=caption,
            embedding=embedding,
            source=metadata_source,
        )

    print(f"✓ Ingested image: {local_path} → {img_id}")
    print(f"   Caption: {caption}")


def ingest_directory_images(directory: str):
    directory = Path(directory)
    exts = [".png", ".jpg", ".jpeg"]

    if not directory.exists():
        print(f"⚠ La carpeta {directory} no existe.")
        return

    for file in directory.iterdir():
        if file.suffix.lower() in exts:
            ingest_image(str(file))


if __name__ == "__main__":
    setup_indexes()
    ingest_directory_images(IMAGES_DIR)
