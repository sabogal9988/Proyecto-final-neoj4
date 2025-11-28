# file: list_neo4j_collections.py

from neo4j import GraphDatabase

# --- 1. Conexión a Neo4j ---
print("🔌 Conectando a Neo4j...")

NEO4J_URI = "bolt://3.90.143.84:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password123"   # cambia si tienes nueva clave

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

print("✅ Conexión a Neo4j establecida\n")


# --- 2. Listar los tipos de nodos (equivalente a colecciones) ---
print("📚 Listando 'colecciones' (labels) disponibles:\n")

def list_labels():
    with driver.session() as session:
        result = session.run("""
            MATCH (n)
            WITH DISTINCT labels(n) AS etiquetas
            RETURN etiquetas
            ORDER BY etiquetas ASC
        """)
        labels = [r["etiquetas"] for r in result]
        return labels

labels = list_labels()

if not labels:
    print("⚠️ No hay nodos en la base de datos.")
else:
    for lbl in labels:
        print(f" - {lbl}")

print("\n")


# --- 3. Mostrar detalles de cada 'colección' ---
for lbl in labels:
    label = lbl[0] if isinstance(lbl, list) else lbl

    print(f"🔍 Información de la colección: {label}")

    with driver.session() as session:
        # Contar nodos
        count = session.run(
            f"MATCH (n:{label}) RETURN count(n) AS total"
        ).single()["total"]
        print(f"   ✔ Registros: {count}")

        # Mostrar algunos nodos (si existen)
        if count > 0:
            sample = session.run(
                f"MATCH (n:{label}) RETURN n LIMIT 3"
            )
            nodes = [record["n"] for record in sample]
            print(f"   ✔ Ejemplo de nodos:")
            for n in nodes:
                print(f"      → {dict(n)}")

    print("-" * 60)

print("\n🎉 Finalizado.")
