from sentence_transformers import SentenceTransformer
from .config import pc, PINECONE_INDEX

# Use the SAME model as in embedder.py - multilingual-e5-large (1024 dimensions)
model = SentenceTransformer('intfloat/multilingual-e5-large')
index = pc.Index(PINECONE_INDEX)

async def retrieve_relevant_chunks(parsed_query, chunks, top_k=5):
    """
    Retrieve relevant chunks from Pinecone based on the parsed query
    """
    # Get the target query from parsed query
    query_text = parsed_query.get('target', '')
    
    # Generate embedding for the query using the SAME model as storage
    query_embed = model.encode(query_text)
    
    # Query Pinecone index
    result = index.query(
        vector=query_embed.tolist(), 
        top_k=top_k, 
        include_metadata=True
    )
    
    # Extract relevant chunks from results
    relevant_chunks = []
    for match in result.matches:
        if match.metadata and 'text' in match.metadata:
            relevant_chunks.append({
                'text': match.metadata['text'],
                'score': match.score
            })
    
    return relevant_chunks