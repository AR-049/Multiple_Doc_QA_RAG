import os
import traceback
import uuid
from typing import Optional

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.documents import Document as LangChainDocument
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END

from .processors import DocumentProcessor
from .schema import AgentState

load_dotenv()

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVAL_K = 4


class DocumentQAAgent:
    """Simple RAG agent: chunk -> embed -> FAISS -> retrieve -> Groq answer."""

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vector_stores = {}
        self.graph = self._build_qa_graph()

    def index_documents(self, documents, doc_id: Optional[str] = None,
                        source_name: str = "uploaded document") -> dict:
        """Split extracted text, create embeddings, and store vectors in FAISS."""
        if not documents:
            raise ValueError("No document text was extracted.")

        doc_id = doc_id or str(uuid.uuid4())
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        source_documents = []
        for document in documents:
            text = document.page_content if hasattr(document, "page_content") else str(document)
            if not text or not text.strip():
                continue
            metadata = dict(getattr(document, "metadata", {}) or {})
            metadata["source"] = source_name
            source_documents.append(LangChainDocument(page_content=text, metadata=metadata))

        chunks = splitter.split_documents(source_documents)
        if not chunks:
            raise ValueError("The uploaded document did not contain text that could be indexed.")

        self.vector_stores[doc_id] = FAISS.from_documents(chunks, self.embeddings)
        return {"doc_id": doc_id, "chunks_created": len(chunks)}

    def _build_qa_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("retrieve_documents", self._retrieve_documents)
        workflow.add_node("answer_question", self._answer_question)
        workflow.add_edge("retrieve_documents", "answer_question")
        workflow.add_edge("answer_question", END)
        workflow.set_entry_point("retrieve_documents")
        return workflow.compile()

    def _retrieve_documents(self, state: AgentState) -> AgentState:
        """Retrieve the four most relevant chunks from the document's FAISS index."""
        vector_store = self.vector_stores.get(state.get("doc_id"))
        if vector_store is None:
            return {
                **state,
                "error": "Document index not found. Please upload the document again.",
                "retrieved_documents": [],
            }
        docs = vector_store.similarity_search(state.get("question", ""), k=RETRIEVAL_K)
        return {**state, "retrieved_documents": docs}

    def _answer_question(self, state: AgentState) -> AgentState:
        """Answer using retrieved context only."""
        try:
            if state.get("error"):
                return {**state, "answer": state["error"]}

            docs = state.get("retrieved_documents", [])
            if not docs:
                return {**state, "answer": "I couldn't find relevant information in the uploaded document."}

            if not os.getenv("GROQ_API_KEY"):
                return {**state, "answer": "GROQ_API_KEY is not configured. Add it to the backend .env file."}

            context_parts, sources = [], []
            for doc in docs:
                metadata = doc.metadata or {}
                source = metadata.get("source", "uploaded document")
                page = metadata.get("page")
                label = f"{source}, page {page}" if page else source
                context_parts.append(f"[Source: {label}]\n{doc.page_content}")
                if label not in sources:
                    sources.append(label)

            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a document question-answering assistant.
Use ONLY the retrieved context to answer. If the answer is not present, say you
could not find it in the uploaded document. Do not guess or use outside knowledge.
Cite source labels supplied in the context, for example [Source: policy.pdf, page 2].
Keep the answer clear and concise.

Retrieved context:
{context}"""),
                ("human", "{question}"),
            ])
            llm = ChatGroq(
                model="llama-3.1-8b-instant",
                api_key=os.getenv("GROQ_API_KEY"),
                temperature=0,
            )
            response = (prompt | llm).invoke({
                "context": "\n\n---\n\n".join(context_parts),
                "question": state.get("question", ""),
            })
            answer = response.content
            if sources:
                answer += "\n\n**Retrieved sources:** " + "; ".join(sources)
            return {**state, "answer": answer}

        except Exception as exc:
            print(f"Error generating RAG answer: {exc}")
            print(traceback.format_exc())
            return {**state, "answer": f"An error occurred while generating the answer: {exc}"}

    def run(self, question: str, doc_id: Optional[str] = None,
            file_path: Optional[str] = None,
            pre_processed_content: Optional[str] = None) -> str:
        """Run the LangGraph RAG workflow. Legacy arguments remain supported."""
        try:
            if not doc_id:
                if pre_processed_content:
                    from .schema import Document
                    docs = [Document(page_content=pre_processed_content, metadata={"file_type": "text"})]
                    source_name = "uploaded document"
                elif file_path and os.path.exists(file_path):
                    result = DocumentProcessor.process_document({"file_path": file_path})
                    if result.get("error"):
                        return result["error"]
                    docs = result.get("documents", [])
                    source_name = os.path.basename(file_path)
                else:
                    return "No document provided. Please upload a document first."
                doc_id = self.index_documents(docs, source_name=source_name)["doc_id"]

            result = self.graph.invoke(
                {"question": question, "doc_id": doc_id},
                {"recursion_limit": 20},
            )
            return result.get("answer", "No answer could be generated.")
        except Exception as exc:
            print(f"Error in DocumentQAAgent.run(): {exc}")
            print(traceback.format_exc())
            return f"An error occurred while processing your request: {exc}"
