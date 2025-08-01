from sentence_transformers import SentenceTransformer
import os
from .config import pc, PINECONE_INDEX
from dotenv import load_dotenv

load_dotenv()

# Use multilingual-e5-large (free, 1024 dimensions) - matches your new index
model = SentenceTransformer('intfloat/multilingual-e5-large')
index = pc.Index(PINECONE_INDEX)

async def embed_and_store_chunks(text, chunk_size=500):
    chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    
    # Get embeddings for all chunks (this is free!)
    embeddings = model.encode(chunks)
    
    to_upsert = [
        (f"chunk-{i}", embedding.tolist(), {"text": chunk}) 
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]
    
    index.upsert(vectors=to_upsert)
    return chunks