import os
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_openai import OpenAIEmbeddings
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = "support_policy"

try:
    client = QdrantClient(url=QDRANT_URL, port=QDRANT_PORT)
    client.get_collections()
except Exception:
    print("Could not connect to Qdrant server, falling back to in-memory mode.")
    client = QdrantClient(":memory:")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

def initialize_knowledge_base():
    try:
        collections = client.get_collections().collections
    except Exception:
         collections = []
         
    exists = any(c.name == COLLECTION_NAME for c in collections)
    
    if not exists:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE)
        )
        print(f"Created collection: {COLLECTION_NAME}")
    
    count = client.count(collection_name=COLLECTION_NAME)
    if count.count == 0:
        print("Indexing refund policy...")
        _index_policy_document()
    else:
        print("Knowledge base already populated.")

def _index_policy_document():
    policy_path = os.path.join(os.path.dirname(__file__), "..", "policy_docs", "refund_policy.txt")
    if not os.path.exists(policy_path):
        print(f"Policy file not found at {policy_path}")
        return

    with open(policy_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
    
    points = []
    for idx, chunk in enumerate(chunks):
        vector = embeddings.embed_query(chunk)
        points.append(models.PointStruct(
            id=idx,
            vector=vector,
            payload={"text": chunk}
        ))
    
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )
    print(f"Indexed {len(points)} chunks.")

@tool
def retrieve_policy(query: str):
    """Searches the refund policy for relevant information.
    
    Args:
        query (str): The question or topic to search for (e.g., "Can I get a refund for late delivery?").
    """
    vector = embeddings.embed_query(query)
    
    search_result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=3,
        with_payload=True
    ).points
    
    results = "\n\n".join([hit.payload["text"] for hit in search_result])
    return results

try:
    initialize_knowledge_base()
except Exception as e:
    print(f"Warning: Could not initialize Qdrant: {e}")
