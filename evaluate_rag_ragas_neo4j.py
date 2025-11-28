# ======================================================
# evaluate_rag_ragas_neo4j.py
# Evaluación RAG con Ragas usando Neo4j en lugar de Chroma
# ======================================================

import os
import pandas as pd

import google.generativeai as genai

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
)

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# --- Neo4j + Embeddings para RETRIEVAL ---
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

# -----------------------
# CONFIG
# -----------------------

NEO4J_URI = "bolt://3.90.143.84:7687"   # IP de tu EC2, puerto Bolt
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password123"          # o la clave que tengas

GENAI_API_KEY = os.environ.get("GOOGLE_API_KEY")
if not GENAI_API_KEY:
    raise ValueError("Debes exportar GOOGLE_API_KEY")

genai.configure(api_key=GENAI_API_KEY)

MODEL_NAME = "gemini-2.5-flash"

# Neo4j Driver
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# Mismo modelo de embeddings que usaste para ingesta en Neo4j
embed_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

# -----------------------
# RETRIEVAL DESDE NEO4J
# -----------------------

def retrieve(query: str, top_k=4):
    """
    Recupera contexto desde Neo4j:
    - nodos :Fragmento vía índice 'text_embeddings'
    - nodos :Imagen vía índice 'image_embeddings'
    Devuelve una lista de strings (contextos) para RAGAS.
    """
    query_vec = embed_model.encode(query).tolist()

    contexts = []

    with driver.session() as session:
        # --- TEXTOS ---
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
            txt = r["text"]
            meta = {
                "source": r["source"],
                "chunk_index": r["chunk_index"],
                "extension": r["extension"],
                "score": r["score"],
            }
            ctx = f"[TEXT CHUNK]\n{txt}\nMETA: {meta}"
            contexts.append(ctx)

        # --- IMÁGENES (si tienes índice image_embeddings) ---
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

        try:
            res_img = session.run(cypher_img, k=top_k, vec=query_vec)
            for r in res_img:
                caption = r["caption"]
                meta = {
                    "path": r["path"],
                    "source": r["source"],
                    "score": r["score"],
                }
                ctx = f"[IMAGE CAPTION]\n{caption}\nMETA: {meta}"
                contexts.append(ctx)
        except Exception:
            # Si aún no tienes imágenes o índice, simplemente ignoramos esta parte
            pass

    return contexts

# -----------------------
# GENERATION WITH GEMINI
# -----------------------

def generate_answer(query: str, contexts):
    if not contexts:
        return "No se encontró información relevante en el grafo."

    context_str = "\n\n".join(contexts)
    prompt = f"""
Eres un sistema RAG experto en psicología y videojuegos.

Usa EXCLUSIVAMENTE el siguiente contexto para responder:

{context_str}

PREGUNTA DEL USUARIO:
{query}

Si la información no es suficiente, dilo explícitamente.
Responde en español, de forma clara y estructurada.
"""

    model = genai.GenerativeModel(MODEL_NAME)
    resp = model.generate_content(prompt)
    return resp.text

# -----------------------
# QUESTIONS TO EVALUATE
# -----------------------

questions = [
    "Según el caption generado por el sistema, ¿qué elementos visuales aparecen en la imagen X de mi corpus y cómo se describen?",
    "¿El sistema puede identificar correctamente el tipo de escena o gráfico presente en la imagen X (por ejemplo, un diagrama, una tabla, una interfaz de videojuego o una figura experimental)?",
    "¿Qué relación establece el sistema entre la información visual de la imagen X y el contenido del documento al que pertenece?",
    "¿El modelo puede extraer texto presente dentro de la imagen X (si contiene texto), y ese texto aparece correctamente en la representación o chunk?",
    "¿El sistema identifica conceptos visuales relevantes (por ejemplo, controles de videojuegos, estímulos cognitivos, métricas experimentales) que deberían estar presentes en la imagen X?"
]

# -----------------------
# BUILD THE RAGAS DATASET
# -----------------------

data_samples = {
    "question": [],
    "answer": [],
    "contexts": [],
}

for q in questions:
    contexts = retrieve(q)
    answer = generate_answer(q, contexts)

    data_samples["question"].append(q)
    data_samples["answer"].append(answer)
    data_samples["contexts"].append(contexts)

dataset = Dataset.from_dict(data_samples)

# -----------------------
# RAGAS CONFIG (GEMINI LLM + EMBEDDINGS)
# -----------------------

ragas_llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    temperature=0.0,
    google_api_key=GENAI_API_KEY,
    convert_system_message_to_human=True
)

ragas_embeddings = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    google_api_key=GENAI_API_KEY
)

# -----------------------
# RUN RAGAS
# -----------------------

metrics = [
    answer_relevancy,
    faithfulness,
]

print("Iniciando evaluación con Ragas...")

results = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=ragas_llm,
    embeddings=ragas_embeddings
)

print("\n================ RESULTADOS RAGAS ================\n")
print(results)
df_results = results.to_pandas()
print(df_results)
print("\n==================================================\n")
