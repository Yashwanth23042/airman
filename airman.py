import os
import json
import boto3
import numpy as np
import faiss
import pdfplumber
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from botocore.exceptions import NoCredentialsError, ClientError
import uvicorn

# --- Config ---
BUCKET_NAME = "effiq-documents"
REGION = "us-east-1"
TEMP_DIR = "./temp_uploads"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Create temp directory if it doesn't exist
os.makedirs(TEMP_DIR, exist_ok=True)

# --- Clients ---
try:
    s3_client = boto3.client("s3", region_name=REGION)
    bedrock = boto3.client(service_name="bedrock-runtime", region_name=REGION)
except NoCredentialsError:
    print("AWS credentials not found. Please configure your AWS credentials.")
    exit(1)

# --- Data Models ---
class QueryRequest(BaseModel):
    query: str
    history: Optional[List[Dict[str, str]]] = []

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]

# --- Global Variables ---
faiss_index = None
chunks_metadata = []  # Store metadata for each chunk

# --- Helper Functions ---
def extract_text_from_pdf(file_path: str) -> List[str]:
    """Extract text from PDF file."""
    texts = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                txt = page.extract_text()
                if txt:
                    texts.append(txt)
    except Exception as e:
        print(f"[error] Failed to extract text from PDF: {e}")
    return texts

def chunk_texts(texts: List[str], filename: str, max_chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    """Split texts into overlapping chunks with metadata."""
    chunks = []
    chunk_id = 0
    
    for text_idx, text in enumerate(texts):
        words = text.split()
        for i in range(0, len(words), max_chunk_size - overlap):
            chunk_text = " ".join(words[i:i + max_chunk_size])
            chunks.append({
                "id": f"{filename}_{chunk_id}",
                "text": chunk_text,
                "source": filename,
                "page": text_idx + 1,
                "start_pos": i,
                "end_pos": min(i + max_chunk_size, len(words))
            })
            chunk_id += 1
    
    return chunks

def get_bedrock_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate embeddings using Amazon Titan model."""
    model_id = "amazon.titan-embed-text-v1"
    embeddings = []
    
    for txt in texts:
        try:
            body = json.dumps({"inputText": txt})
            response = bedrock.invoke_model(
                body=body,
                modelId=model_id,
                accept="application/json",
                contentType="application/json"
            )
            result = json.loads(response["body"].read())
            embeddings.append(result["embedding"])
        except Exception as e:
            print(f"[error] Failed to get embedding for text: {e}")
            # Return a zero embedding as fallback
            embeddings.append([0.0] * 1536)  # Titan embedding dimension
    
    return embeddings

def build_or_update_faiss_index(chunks: List[Dict[str, Any]]) -> bool:
    """Build or update FAISS index with new chunks."""
    global faiss_index, chunks_metadata
    
    if not chunks:
        return False
    
    # Get embeddings for new chunks
    chunk_texts = [chunk["text"] for chunk in chunks]
    new_embeddings = get_bedrock_embeddings(chunk_texts)
    
    # Convert to numpy array
    new_vectors = np.array(new_embeddings).astype("float32")
    
    # Create new index or update existing one
    if faiss_index is None:
        dim = new_vectors.shape[1]
        faiss_index = faiss.IndexFlatL2(dim)
    
    # Add new vectors to index
    faiss_index.add(new_vectors)
    
    # Update metadata
    chunks_metadata.extend(chunks)
    
    return True

def generate_answer(query: str, retrieved_chunks: List[Dict[str, Any]], history: List[Dict[str, str]] = []) -> str:
    """Generate answer using Amazon Nova or Claude."""
    context = "\n\n".join([chunk["text"] for chunk in retrieved_chunks])
    
    # Format history for Nova
    nova_messages = []
    for entry in history:
        if "role" in entry and "content" in entry:
            nova_messages.append({"role": entry["role"], "content": [{"text": entry["content"]}]})
    
    # Add current query with context
    nova_messages.append({
        "role": "user", 
        "content": [{"text": f"Context:\n{context}\n\nQuestion: {query}"}]
    })
    
    nova_body = {
        "system": [{"text": "You are a helpful AI assistant. Use the context to answer clearly and concisely. If the context doesn't contain the answer, say so."}],
        "messages": nova_messages,
        "inferenceConfig": {"maxTokens": 500, "temperature": 0.7, "topP": 0.9}
    }

    try:
        response = bedrock.invoke_model(
            body=json.dumps(nova_body),
            modelId="amazon.nova-pro-v1:0",
            accept="application/json",
            contentType="application/json"
        )
        result = json.loads(response["body"].read())
        return result["output"]["message"]["content"][0]["text"]
    except Exception as e:
        print(f"[error] Nova Pro failed: {e}, falling back to Claude")
        
        # Fallback to Claude
        claude_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "system": "You are a helpful AI assistant. Use the context to answer clearly and concisely. If the context doesn't contain the answer, say so.",
            "messages": [{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
            "max_tokens": 500,
            "temperature": 0.7,
            "top_p": 0.9
        }
        
        try:
            response = bedrock.invoke_model(
                body=json.dumps(claude_body),
                modelId="anthropic.claude-3-sonnet-20240229-v1:0",
                accept="application/json",
                contentType="application/json"
            )
            result = json.loads(response["body"].read())
            return result["content"][0]["text"]
        except Exception as e2:
            print(f"[error] Claude also failed: {e2}")
            return "I'm sorry, I'm having trouble generating a response right now. Please try again later."

# --- FastAPI App ---
app = FastAPI(title="RAG System with Amazon Titan and FAISS")

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a PDF file, process it, and add to the knowledge base."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    # Save file locally
    temp_file_path = os.path.join(TEMP_DIR, file.filename)
    try:
        with open(temp_file_path, "wb") as f:
            f.write(await file.read())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    
    # Upload to S3
    try:
        s3_client.upload_file(temp_file_path, BUCKET_NAME, file.filename)
        print(f"[ok] Uploaded {file.filename} to s3://{BUCKET_NAME}/{file.filename}")
    except ClientError as e:
        raise HTTPException(status_code=500, detail=f"S3 upload failed: {str(e)}")
    
    # Extract text and create chunks
    raw_texts = extract_text_from_pdf(temp_file_path)
    if not raw_texts:
        raise HTTPException(status_code=400, detail="No text could be extracted from the PDF.")
    
    chunks = chunk_texts(raw_texts, file.filename, max_chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    print(f"[ok] Extracted {len(chunks)} chunks from {file.filename}")
    
    # Build or update FAISS index
    success = build_or_update_faiss_index(chunks)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to update vector index.")
    
    # Clean up temporary file
    try:
        os.remove(temp_file_path)
    except Exception as e:
        print(f"[warning] Failed to remove temporary file: {e}")
    
    return {
        "message": f"File '{file.filename}' uploaded and ingested successfully.",
        "chunks": len(chunks),
        "total_chunks": len(chunks_metadata)
    }

@app.post("/query", response_model=QueryResponse)
async def query_agent(request: QueryRequest):
    """Query the knowledge base and generate an answer."""
    if faiss_index is None or not chunks_metadata:
        raise HTTPException(status_code=400, detail="No documents ingested yet.")
    
    # Get embedding for the query
    query_embedding = get_bedrock_embeddings([request.query])
    if not query_embedding or not query_embedding[0]:
        raise HTTPException(status_code=500, detail="Failed to generate query embedding.")
    
    # Search for relevant chunks
    query_vector = np.array(query_embedding).astype("float32")
    D, I = faiss_index.search(query_vector, k=3)
    
    # Get retrieved chunks with metadata
    retrieved_chunks = []
    for idx in I[0]:
        if 0 <= idx < len(chunks_metadata):
            retrieved_chunks.append(chunks_metadata[idx])
    
    if not retrieved_chunks:
        raise HTTPException(status_code=404, detail="No relevant information found.")
    
    # Generate answer
    answer = generate_answer(request.query, retrieved_chunks, request.history)
    
    # Prepare source information
    sources = []
    for chunk in retrieved_chunks:
        sources.append({
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"][:100] + "..." if len(chunk["text"]) > 100 else chunk["text"]
        })
    
    return {"answer": answer, "sources": sources}

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "index_loaded": faiss_index is not None,
        "chunks_count": len(chunks_metadata) if chunks_metadata else 0
    }

# --- Run App ---
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)


