# backend/rag_pipeline.py
import faiss
import numpy as np
from typing import List, Tuple, Dict
from loaders.pdf_loader import load_all_pdfs
from embeddings.embedder import chunk_text, embed_texts
from llm import ask_llm  # ← Now works perfectly
import time

class RAGSystem:
    def __init__(self):
        self.index = None
        self.chunks: List[str] = []
        self.metadata: List[Tuple[str, int]] = []
        self.dimension = 384

    def build_index(self, pdf_folder: str = "../PDFs"):
        print("Loading PDFs...")
        docs = load_all_pdfs(pdf_folder)
        print(f"Found {len(docs)} pages")

        all_chunks = []
        all_meta = []

        for text, filename, page in docs:
            for chunk in chunk_text(text):
                all_chunks.append(chunk)
                all_meta.append((filename, page))

        if not all_chunks:
            print("No text extracted from PDFs.")
            return

        print(f"Chunked → {len(all_chunks)} chunks")
        embeddings = embed_texts(all_chunks)

        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings.astype('float32'))

        self.chunks = all_chunks
        self.metadata = all_meta
        print(f"RAG + LLM READY! {self.index.ntotal} chunks indexed")

    def ask(self, question: str, k: int = 5) -> Dict:
        if not self.index or self.index.ntotal == 0:
            return {
                "answer": "PDFs are still loading... Please wait 10–20 seconds and ask again.",
                "sources": []
            }

        q_vec = embed_texts([question])
        D, I = self.index.search(q_vec.astype('float32'), k)

        context_parts = []
        sources = []

        for idx in I[0]:
            if idx < len(self.chunks):
                chunk = self.chunks[idx]
                filename, page = self.metadata[idx]
                context_parts.append(chunk)
                sources.append({"file": filename, "page": page, "snippet": chunk[:200] + "..."})
                

        if not context_parts:
            return {"answer": "No relevant information found in the PDFs.", "sources": []}

        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""Answer using ONLY the context below from uploaded PDFs.
        If the answer isn't there, say: "I don't know based on the provided documents."
        Answer in 2-3 lines maximum do not exceed the limit.
        Context:
        {context}

        Question: {question}

        Answer:"""

        answer = ask_llm(prompt, max_tokens=200 , stream = True)

        return {
            "answer": answer,
            "sources": sources
        }

# Global instance
rag = RAGSystem()