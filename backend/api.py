from fastapi import FastAPI, File, UploadFile, HTTPException, Body
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
import os
import shutil
import tempfile
import time
import traceback
import uuid

from .schema import QuestionRequest, UploadResponse, ChatResponse
from .agent import DocumentQAAgent
from .processors import DocumentProcessor

# Create FastAPI app
app = FastAPI(
    title="Document QA API", 
    description="API for the Document QA application that processes various document types and answers questions"
)

# Configure CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the QA agent
agent = DocumentQAAgent()

# Create upload directory
UPLOAD_DIR = os.path.join(os.getcwd(), "data", "uploaded_docs")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/api/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """Upload a document file for processing"""
    try:
        print(f"Received file: {file.filename}")
        
        # Validate file type
        file_ext = os.path.splitext(file.filename)[1].lower()
        supported_extensions = ['.pdf', '.docx', '.doc', '.xlsx', '.xls', '.txt', '.ppt', '.pptx']
        
        if file_ext not in supported_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type. Supported types: {', '.join(supported_extensions)}"
            )
        
        # Check file size (10MB limit)
        file_size = 0
        chunk_size = 1024 * 1024  # 1MB chunks
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                file_size += len(chunk)
                if file_size > 10 * 1024 * 1024:  # 10MB
                    os.unlink(temp_file.name)
                    raise HTTPException(
                        status_code=400,
                        detail="File size exceeds 10MB limit"
                    )
                temp_file.write(chunk)
            
            temp_file_path = temp_file.name
        
        # Create a unique filename
        unique_filename = f"{os.path.splitext(file.filename)[0]}_{int(time.time())}{file_ext}"
        file_path = os.path.join(UPLOAD_DIR, unique_filename)
        
        # Move the temporary file to the upload directory
        shutil.move(temp_file_path, file_path)
        
        print(f"File saved to: {file_path}")
        print("Processing document...")
        
        try:
            # Extract text directly; no LLM call is needed during upload.
            process_result = DocumentProcessor.process_document({"file_path": file_path})
            if process_result.get("error"):
                raise ValueError(process_result["error"])

            documents = process_result.get("documents", [])
            content = "\n\n".join(
                doc.page_content for doc in documents if doc.page_content.strip()
            )
            if not content.strip():
                raise ValueError("No readable text was extracted from this document.")

            # Create the vector index once, when the document is uploaded.
            doc_id = str(uuid.uuid4())
            index_info = agent.index_documents(
                documents,
                doc_id=doc_id,
                source_name=os.path.basename(file.filename),
            )

            preview = content[:500] + ("..." if len(content) > 500 else "")
            return UploadResponse(
                status="success",
                message="File uploaded, processed, and indexed successfully",
                filename=unique_filename,
                content_preview=preview,
                content=content,
                doc_id=doc_id,
                chunks_created=index_info["chunks_created"],
            )
        except Exception as e:
            if os.path.exists(file_path):
                os.remove(file_path)
            print(f"Error processing/indexing file: {e}")
            print(traceback.format_exc())
            raise HTTPException(status_code=500, detail=f"Error processing or indexing file: {e}")

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in upload endpoint: {str(e)}")
        print("Full traceback:")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: QuestionRequest):
    """Ask a question using semantic retrieval over the uploaded document."""
    try:
        if not request.question or not request.question.strip():
            raise HTTPException(status_code=400, detail="Question is required")

        file_info = request.file_info or {}
        doc_id = file_info.get("doc_id")

        # Compatibility fallback for clients that still send only document text.
        if doc_id:
            answer = agent.run(question=request.question, doc_id=doc_id)
        elif file_info.get("content"):
            answer = agent.run(
                question=request.question,
                pre_processed_content=file_info["content"],
            )
        else:
            raise HTTPException(
                status_code=400,
                detail="No indexed document was found. Please upload the document again.",
            )

        return ChatResponse(status="success", answer=answer)
    except HTTPException:
        raise
    except Exception as e:
        print(f"Unexpected error in chat endpoint: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")


# Main entrypoint for the application
def run_api_server(host="0.0.0.0", port=8000, reload=True):
    """Run the FastAPI server"""
    # Mount the React frontend in production
    app.mount("/", StaticFiles(directory="frontend/build", html=True), name="frontend")
    
    # Start the server
    uvicorn.run("backend.api:app", host=host, port=port, reload=reload) 