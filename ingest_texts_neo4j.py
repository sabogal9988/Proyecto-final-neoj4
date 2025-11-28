import os
import uuid
import re
from pathlib import Path
import pdfplumber
from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase

# ------------------ CONFIGURACIÓN ------------------

NEO4J_URI = "bolt://3.90.143.84:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password123"
TEXT_DIR = "documentos"

# Modelo de Embedding (Sigue siendo el mismo, es bueno)
embed_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

# MEJORA 1: Chunking más amplio para no cortar ideas científicas
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Subido de 600 -> 1000
    chunk_overlap=150,    # Subido de 80 -> 150
    separators=["\n\n", ". ", "? ", "! ", " ", ""] # Prioriza cortes por párrafo u oración
)

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# ------------------ LIMPIEZA PROFUNDA (CORE FIX) ------------------

def clean_text(text):
    """
    Limpieza agresiva para solucionar problemas de PDF (palabras pegadas, saltos de línea).
    """
    if not text: return ""

    # 1. Corregir palabras cortadas por guiones al final de línea (ej: "tratamien-\nto")
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)

    # 2. Reemplazar saltos de línea por espacios
    text = text.replace('\n', ' ')

    # 3. [CRÍTICO] Despegar palabras unidas por puntuación (ej: "end.The" -> "end. The")
    # Busca minúscula seguida de punto y luego Mayúscula inmediata
    text = re.sub(r'(?<=[a-z])\.(?=[A-Z])', '. ', text)
    # Busca coma seguida de texto sin espacio
    text = re.sub(r'(?<=[,;])(?=[A-Za-z])', ' ', text)

    # 4. Eliminar caracteres invisibles o no imprimibles (manteniendo tildes y ñ)
    text = re.sub(r'[^\x00-\x7FáéíóúÁÉÍÓÚñÑüÜ]+', ' ', text)

    # 5. Colapsar múltiples espacios en uno solo
    text = re.sub(r'\s+', ' ', text)

    return text.strip()

def is_bibliography_header(line):
    line_lower = line.lower().strip()
    keywords = ["referencias", "references", "bibliografía", "bibliography", "works cited"]
    if len(line_lower) < 40 and any(k == line_lower for k in keywords):
        return True
    return False

# ------------------ LOADERS OPTIMIZADOS ------------------

def load_pdf(path):
    full_text = []
    stop_processing = False

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            if stop_processing: break
            
            # MEJORA: x_tolerance=2 ayuda a identificar mejor los espacios visuales
            raw_text = page.extract_text(x_tolerance=2, y_tolerance=3)
            
            if not raw_text: continue
            
            lines = raw_text.split('\n')
            for line in lines:
                if is_bibliography_header(line):
                    print(f"   ✂ Bibliografía detectada en {Path(path).name}. Cortando lectura.")
                    stop_processing = True
                    break
                full_text.append(line)

    joined_text = "\n".join(full_text)
    return clean_text(joined_text)

def load_txt(path):
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    return clean_text(raw)

def load_docx(path):
    doc = DocxDocument(path)
    raw = "\n".join(p.text for p in doc.paragraphs)
    return clean_text(raw)

def load_html(path):
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    clean = re.sub("<[^<]+?>", " ", raw)
    return clean_text(clean)

LOADERS = {
    ".pdf": load_pdf, ".txt": load_txt, ".docx": load_docx, ".html": load_html, ".htm": load_html
}

# ------------------ GESTIÓN DE BASE DE DATOS ------------------

def clear_database():
    print("⚠ Borrando base de datos actual...")
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    print("✓ Base de datos vacía.")

def setup_indexes():
    """
    Crea índices para Búsqueda Híbrida (Vectorial + Palabras Clave)
    CORREGIDO: Se usan backticks (`) para escapar las claves con puntos.
    """
    print("⚙ Configurando índices...")
    with driver.session() as session:
        
        # 1. Índice Vectorial
        # Fíjate bien en las tildes invertidas ` ` antes y después de vector.dimensions
        session.run("""
        CREATE VECTOR INDEX text_embeddings IF NOT EXISTS
        FOR (n:Fragmento) ON (n.embedding)
        OPTIONS {indexConfig: {
            `vector.dimensions`: 768,
            `vector.similarity_function`: 'cosine'
        }}
        """)
        
        # 2. Índice FullText
        session.run("""
        CREATE FULLTEXT INDEX fulltext_docs IF NOT EXISTS
        FOR (n:Fragmento) ON EACH [n.text]
        """)
        
    print("✓ Índices creados: 'text_embeddings' y 'fulltext_docs'.")
# ------------------ INGESTA ------------------

def ingest_document(path: str):
    ext = Path(path).suffix.lower()
    if ext not in LOADERS:
        print(f"❌ Formato no soportado: {path}")
        return

    print(f"\n📄 Procesando: {path}")
    try:
        loader = LOADERS[ext]
        full_text = loader(path)
    except Exception as e:
        print(f"❌ Error leyendo archivo: {e}")
        return

    if not full_text or len(full_text) < 50:
        print("⚠ Texto insuficiente tras limpieza.")
        return

    # Chunking
    chunks = text_splitter.split_text(full_text)
    print(f"   ↳ Generados {len(chunks)} fragmentos.")

    # Embeddings
    embeddings = embed_model.encode(chunks)

    doc_id = str(uuid.uuid4())
    
    # Escritura en Neo4j
    with driver.session() as session:
        # Crear nodo Documento
        session.run(
            "CREATE (d:Documento {id: $id, path: $path, title: $name})",
            id=doc_id, path=path, name=Path(path).name
        )

        # Crear Fragmentos y Relaciones
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            chunk_id = str(uuid.uuid4())
            session.run(
                """
                MATCH (d:Documento {id: $doc_id})
                CREATE (c:Fragmento {
                    id: $chunk_id,
                    text: $chunk,
                    embedding: $embedding,
                    chunk_index: $index
                })
                CREATE (d)-[:CONTIENE]->(c)
                """,
                doc_id=doc_id,
                chunk_id=chunk_id,
                chunk=chunk,
                embedding=emb.tolist(),
                index=i
            )

    print(f"✔ Guardado en Neo4j.")

def ingest_text_directory(directory: str):
    directory = Path(directory)
    if not directory.exists():
        print(f"❌ Directorio no encontrado: {directory}")
        return

    processed = 0
    for file in directory.rglob("*"):
        if file.suffix.lower() in LOADERS:
            ingest_document(str(file))
            processed += 1

    print(f"\n🌟 Ingesta finalizada. Documentos procesados: {processed}")

# ------------------ PRUEBA DE BÚSQUEDA HÍBRIDA (OPCIONAL) ------------------

def test_retrieval(query_text):
    """
    Función para probar si la búsqueda funciona mejor ahora.
    Usa búsqueda híbrida (Vector + Keyword).
    """
    query_vec = embed_model.encode([query_text])[0].tolist()
    
    cypher_query = """
    CALL {
        // 1. Búsqueda Vectorial
        CALL db.index.vector.queryNodes('text_embeddings', 10, $embedding)
        YIELD node AS doc, score AS vectorScore
        RETURN doc, vectorScore, 0.0 AS keywordScore
    
        UNION
    
        // 2. Búsqueda por Palabras Clave (FullText)
        CALL db.index.fulltext.queryNodes('fulltext_docs', $text)
        YIELD node AS doc, score AS keywordScore
        RETURN doc, 0.0 AS vectorScore, keywordScore
    }
    
    // 3. Combinar resultados (Reciprocal Rank Fusion simplificado o Suma Ponderada)
    WITH doc, max(vectorScore) as vScore, max(keywordScore) as kScore
    // Normalizamos y damos peso (ajustable)
    WITH doc, (vScore * 1.0) + (kScore * 0.05) AS finalScore
    ORDER BY finalScore DESC
    LIMIT 3
    RETURN doc.text as content, finalScore
    """
    
    with driver.session() as session:
        result = session.run(cypher_query, embedding=query_vec, text=query_text)
        print(f"\n--- Resultados para: '{query_text}' ---")
        for record in result:
            print(f"[Score: {record['finalScore']:.4f}] {record['content'][:100]}...")

# ------------------ EJECUCIÓN ------------------

if __name__ == "__main__":
    # 1. Limpiar (Opcional, descomentar si quieres empezar de cero)
    clear_database() 
    
    # 2. Configurar Índices
    setup_indexes()
    
    # 3. Ingestar
    ingest_text_directory(TEXT_DIR)
    
    # 4. Prueba rápida (puedes comentar esto después)
    # test_retrieval("efectos cognitivos de los videojuegos")