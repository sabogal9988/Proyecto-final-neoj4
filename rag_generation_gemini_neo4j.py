# rag_generation_gemini_neo4j.py

from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

import numpy as np
import os

# -----------------------
# CONFIG
# -----------------------

NEO4J_URI = "bolt://3.90.143.84:7687"  # IMPORTANTE: puerto 7687 (bolt)
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password123"         # cambia si la modificaste

GENAI_API_KEY = os.environ.get("GOOGLE_API_KEY")
assert GENAI_API_KEY, "Debes exportar GOOGLE_API_KEY"

genai.configure(api_key=GENAI_API_KEY)

# modelo Gemini Flash 2.5
MODEL_NAME = "gemini-2.5-flash"

# Mismo modelo de embeddings que usaste para ingesta (textos e imágenes)
EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

# Neo4j driver
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


# -----------------------
# QUERY NEO4J (TEXT + IMG)
# -----------------------

def rag_query(query: str, top_k=4):
    """
    - Calcula embedding del query
    - Busca nodos Fragmento en índice 'text_embeddings'
    - Busca nodos Imagen en índice 'image_embeddings'
    - Devuelve resultados estructurados para el formateo
    """
    query_vec = embed_model.encode(query).tolist()

    text_results = []
    image_results = []

    with driver.session() as session:
        # --- TEXTOS: (:Fragmento)
        cypher_text = """
        CALL db.index.vector.queryNodes('text_embeddings', $k, $vec)
        YIELD node AS frag, score
        MATCH (doc:Documento)-[:CONTIENE]->(frag)
        RETURN
            frag.text AS text,
            score AS score,
            doc.path AS source,
            frag.chunk_index AS chunk_index,
            frag.extension AS extension
        ORDER BY score ASC
        """

        res_text = session.run(cypher_text, k=top_k, vec=query_vec)
        for r in res_text:
            text_results.append({
                "text": r["text"],
                "score": r["score"],
                "meta": {
                    "source": r["source"],
                    "chunk_index": r["chunk_index"],
                    "extension": r["extension"]
                }
            })

        # --- IMÁGENES: (:Imagen)
        cypher_img = """
        CALL db.index.vector.queryNodes('image_embeddings', $k, $vec)
        YIELD node AS img, score
        RETURN
            img.caption AS caption,
            img.path AS path,
            img.source AS source,
            score AS score
        ORDER BY score ASC
        """

        res_img = session.run(cypher_img, k=top_k, vec=query_vec)
        for r in res_img:
            image_results.append({
                "caption": r["caption"],
                "score": r["score"],
                "meta": {
                    "path": r["path"],
                    "source": r["source"]
                }
            })

    return text_results, image_results


# -----------------------
# FORMATEAR CONTEXTO
# -----------------------

def format_context(text_res, img_res):
    chunks = []

    # Textos
    for item in text_res:
        d = item["text"]
        m = item["meta"]
        chunks.append(
            "[TEXT CHUNK]\n"
            f"{d}\n"
            f"META: {m}"
        )

    # Imágenes (caption)
    for item in img_res:
        d = item["caption"]
        m = item["meta"]
        chunks.append(
            "[IMAGE CAPTION]\n"
            f"{d}\n"
            f"META: {m}"
        )

    return "\n\n".join(chunks)


# -----------------------
# GENERAR CON GEMINI
# -----------------------

def generate_answer(query: str, context: str):
    prompt = f"""
Eres un modelo RAG enfocado en psicología y adicción a los videojuegos.

# CONTEXTO:
{context}

# PREGUNTA DEL USUARIO:
{query}

Responde SOLO en base al contexto proporcionado. 
Si el contexto no es suficiente, indícalo explícitamente.
Responde en español, de forma clara y estructurada.
"""

    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(prompt)
    return response.text


# -----------------------
# PIPELINE RAG
# -----------------------

def rag_pipeline(query: str, top_k=4):
    text_res, img_res = rag_query(query, top_k=top_k)
    context = format_context(text_res, img_res)
    answer = generate_answer(query, context)
    return answer, context


# -----------------------
# MAIN (ejemplo)
# -----------------------

if __name__ == "__main__":
    q = "¿Cuáles son los dark patterns en juegos móviles?"
    answer, ctx = rag_pipeline(q, top_k=4)

    print("\n--- CONTEXTO USADO ---\n")
    print(ctx)

    print("\n--- RESPUESTA GEMINI ---\n")
    print(answer)
