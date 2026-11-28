"""
rag_pipeline.py
===============
LangChain RAG pipeline — fully LOCAL, no API key needed:
  1. Loads FAISS vector store built by build_knowledge_base.py
  2. Retrieves top-k relevant chunks for the detected disease
  3. Runs Mistral-7B-Instruct (q4_K_M quantized) via Ollama locally
     RAM usage: ~4 GB — safe for 8 GB machines

Setup (one time):
  1. Download Ollama : https://ollama.com/download
  2. Open terminal   : ollama pull mistral:7b-instruct-q4_K_M
  3. Ollama runs as a background service automatically

Used by app.py — not run directly.
"""

import os
import requests
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.schema import Document

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────
VECTOR_STORE_PATH = "tomato_rag_db"
EMBED_MODEL       = "sentence-transformers/all-MiniLM-L6-v2"

# Ollama model — quantized 4-bit, uses ~4 GB RAM
OLLAMA_MODEL      = "phi3:mini"
OLLAMA_BASE_URL   = "http://localhost:11434"   # default Ollama port

TOP_K             = 5
TEMPERATURE       = 0.2

# ─────────────────────────────────────────────────────────────────
# PROMPT TEMPLATE  
# ─────────────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""[INST] You are an expert plant pathologist and agricultural advisor
specialising in tomato diseases.

Using ONLY the information in the context below, give a clear, structured,
and actionable response. Do NOT invent information not in the context.
If the context lacks enough detail, say so clearly.

=== CONTEXT ===
{context}
===============

{question}

Respond using EXACTLY this structure (keep the emoji headers):

## 🔬 Disease Overview
[1-2 sentences explaining what this disease is]

## 🩺 Symptoms to Look For
[Bullet list of key visual symptoms]

## 🦠 Cause
[Pathogen type and how it spreads]

## 💊 Immediate Treatment
[Step-by-step treatment actions, prioritised by urgency]

## 🛡️ Prevention
[Bullet list of preventive measures]

## ⚠️ Severity
[Low / Medium / High / Very High — with brief justification]

## 📚 Sources Used
[List the source names from the context]
[/INST]""",
)


# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────
def check_ollama_running() -> bool:
    """Return True if Ollama server is reachable."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def check_model_available(model_name: str) -> bool:
    """Return True if the model has been pulled into Ollama."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        if resp.status_code != 200:
            return False
        models = [m["name"] for m in resp.json().get("models", [])]
        # Match loosely — "mistral:7b-instruct-q4_K_M" or "mistral"
        return any(model_name.split(":")[0] in m for m in models)
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────
# RAG PIPELINE CLASS
# ─────────────────────────────────────────────────────────────────
class TomatoRAGPipeline:
    def __init__(self, vector_store_path: str = VECTOR_STORE_PATH):

        # ── 1. Check Ollama is running ────────────────────────────
        if not check_ollama_running():
            raise RuntimeError(
                "Ollama is not running.\n"
                "Start it by opening the Ollama app or running 'ollama serve' in a terminal.\n"
                "Download: https://ollama.com/download"
            )

        # ── 2. Check model has been pulled ────────────────────────
        if not check_model_available(OLLAMA_MODEL):
            raise RuntimeError(
                f"Model '{OLLAMA_MODEL}' not found in Ollama.\n"
                f"Pull it by running in a terminal:\n"
                f"  ollama pull {OLLAMA_MODEL}\n"
                f"(~4 GB download, one time only)"
            )

        # ── 3. Check vector store exists ──────────────────────────
        if not Path(vector_store_path).exists():
            raise FileNotFoundError(
                f"Vector store not found at '{vector_store_path}'.\n"
                f"Run: python build_knowledge_base.py"
            )

        print("Loading embeddings model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        print("Loading FAISS vector store...")
        self.vector_store = FAISS.load_local(
            vector_store_path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

        print(f"Connecting to Ollama ({OLLAMA_MODEL})...")
        self.llm = Ollama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=TEMPERATURE,
            num_predict=1024,       # max tokens to generate
            repeat_penalty=1.1,     # reduce repetition
            top_k=40,
            top_p=0.9,
        )

        self.retriever = self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": TOP_K, "fetch_k": TOP_K * 3},
        )

        self.chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": RAG_PROMPT},
        )

        print(f"✅ RAG pipeline ready  (Mistral-7B via Ollama — fully local)")

    def query(self, disease_name: str, confidence: float) -> dict:
        """
        Run the full RAG pipeline for a detected disease.

        Args:
            disease_name : Human-readable name e.g. "Early Blight"
            confidence   : CNN model confidence (0.0 – 1.0)

        Returns:
            dict with keys: answer, sources, disease, confidence, question
        """
        question = (
            f"My tomato plant has been diagnosed with {disease_name} "
            f"(detection confidence: {confidence*100:.1f}%). "
            f"What are the symptoms, causes, immediate treatment steps, "
            f"and prevention measures I should follow?"
        )

        try:
            result = self.chain.invoke({"query": question})
            answer = result.get("result", "").strip()

            # Extract unique sources
            sources = []
            seen    = set()
            for doc in result.get("source_documents", []):
                src = doc.metadata.get("source", "Unknown")
                url = doc.metadata.get("url", "")
                key = f"{src}_{url}"
                if key not in seen:
                    seen.add(key)
                    sources.append({
                        "source":  src,
                        "url":     url,
                        "disease": doc.metadata.get("disease", disease_name),
                    })

            return {
                "answer":     answer,
                "sources":    sources,
                "disease":    disease_name,
                "confidence": confidence,
                "question":   question,
            }

        except Exception as e:
            return {
                "answer":     f"⚠️ Error generating response: {str(e)}",
                "sources":    [],
                "disease":    disease_name,
                "confidence": confidence,
                "question":   question,
            }

    def retrieve_only(self, disease_name: str) -> list[Document]:
        """Return raw retrieved chunks without LLM (useful for debugging)."""
        return self.retriever.invoke(
            f"tomato {disease_name} symptoms treatment prevention"
        )


# ─────────────────────────────────────────────────────────────────
# Quick test  (python rag_pipeline.py "Early Blight")
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    print("Checking Ollama...")
    if not check_ollama_running():
        print("❌ Ollama not running. Start it first.")
        sys.exit(1)

    pipeline = TomatoRAGPipeline()
    disease  = sys.argv[1] if len(sys.argv) > 1 else "Early Blight"

    print(f"\nQuerying: {disease}\n" + "=" * 55)
    result = pipeline.query(disease, confidence=0.983)
    print(result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  - {s['source']}  {s.get('url', '')}")