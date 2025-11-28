# file: list_neo4j_labels.py

from neo4j import GraphDatabase

NEO4J_URI = "bolt://3.90.143.84:7687"   # muy importante: puerto 7687 (bolt)
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password123"          # o la que tengas ahora

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

def list_labels_and_counts():
    with driver.session() as session:
        # Probar conexión
        ping = session.run("RETURN 1 AS ok").single()
        print("\nConexión a Neo4j OK, RETURN 1 =", ping["ok"])

        print("\nTIPOS DE NODOS EN NEO4J (como 'colecciones'):")
        result = session.run("""
            MATCH (n)
            WITH labels(n) AS etiquetas
            RETURN etiquetas, count(*) AS total
            ORDER BY total DESC
        """)

        for record in result:
            print(f" - {record['etiquetas']} → {record['total']} nodos")

if __name__ == "__main__":
    list_labels_and_counts()
    driver.close()
