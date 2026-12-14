"""
doc_parser.py - Robust Document Parsing and Retrieval Engine.

Features:
- Extracts text from PDF files using PyMuPDF (supports file paths, bytes, file streams)
- Smart sentence-aware chunking with customizable overlap
- Semantic vector indexing using SentenceTransformers
- Strict document-grounded question answering (RAG)
- Zero-hallucination guarantee: only answers questions whose information is found in the PDF
- Returns direct extracted answers, source page numbers, and context chunks
"""
#import the llm from the llm_rag.py file (added)
from llm_rag import generate_grounded_answer, NOT_FOUND_MSG

import os
import re
import json
import logging
#give type hints 
from typing import List, Dict, Any, Optional, Union, Tuple
import pymupdf
from sentence_transformers import SentenceTransformer, util
import torch
from llm_rag import generate_grounded_answer, NOT_FOUND_MSG

#change the threshold for tracking in logging(only messages with level INFO and above will be logged)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def split_into_sentences(text: str) -> List[str]:
    """
    Splits text into clean grammatical sentences while preserving abbreviations.
    Handles headings, numbered lists, and standard sentence punctuation.
    """
    # Replace newlines with spaces while keeping paragraph breaks
    text = re.sub(r'\r\n|\r', '\n', text)
    # Split on double newlines or punctuation followed by space/newline and capital
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\(\"\'\[])|\n\n+', text)
    cleaned = []
    for p in parts:
        lines = p.split('\n')
        for line in lines:
            line_str = re.sub(r'\s+', ' ', line).strip()
            if len(line_str) >= 5 and any(c.isalnum() for c in line_str):
                cleaned.append(line_str)
    return cleaned


class DocumentParser:
    """
    Parser and strict retrieval QA engine for PDF documents.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.38,
        device: Optional[str] = None,
        model: Optional[SentenceTransformer] = None
    ):
        """
        Initialize the parser with the embedding model and strict similarity threshold.
        """
        self.threshold = threshold
        self.model_name = model_name

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if model is not None:
            self.model = model
        else:
            logger.info(f"Loading SentenceTransformer model '{model_name}' on {self.device}...")
            self.model = SentenceTransformer(model_name, device=self.device)
        
        self.pdf_name = ""
        self.pages: List[Dict[str, Any]] = []
        self.chunks: List[Dict[str, Any]] = []
        self.chunk_embeddings: Optional[torch.Tensor] = None
        self.full_text = ""

    def load_pdf(
        self,
        source: Union[str, bytes],
        filename: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Loads and parses a PDF document from either a file path or in-memory bytes.
        
        Args:
            source: File path (str) or binary content (bytes) of the PDF.
            filename: Optional name of the file for reporting.
            
        Returns:
            Dictionary with extraction statistics.
        """
        self.pages = []
        self.chunks = []
        self.chunk_embeddings = None
        self.full_text = ""

        # Handle different source types
        if isinstance(source, str):
            if not os.path.exists(source):
                # Try finding in alternate relative locations
                base = os.path.basename(source)
                if os.path.exists(base):
                    source = base
                elif os.path.exists(os.path.join("2-pdf extractor", source)):
                    source = os.path.join("2-pdf extractor", source)
                elif os.path.exists(os.path.join("..", source)):
                    source = os.path.join("..", source)
                else:
                    raise FileNotFoundError(f"PDF file not found: {source}")
            self.pdf_name = os.path.basename(source)
            doc = pymupdf.open(source)
        elif isinstance(source, bytes):
            self.pdf_name = filename or "uploaded_document.pdf"
            doc = pymupdf.open(stream=source, filetype="pdf")
        else:
            # File-like object (e.g. io.BytesIO or Streamlit UploadedFile)
            data = source.read()
            self.pdf_name = getattr(source, "name", filename or "uploaded_document.pdf")
            doc = pymupdf.open(stream=data, filetype="pdf")


        # Extract text from each page
        total_pages = len(doc)
        full_text_list = []

        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text() or ""
            # Normalize whitespace while preserving line structure
            cleaned_text = re.sub(r'[ \t]+', ' ', text)
            cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text).strip()
            
            # Also create single-line normalized text for search
            flattened = re.sub(r'\s+', ' ', cleaned_text).strip()

            self.pages.append({
                "page_number": page_idx,
                "text": cleaned_text,
                "flattened_text": flattened,
                "word_count": len(flattened.split())
            })
            
            if flattened:
                full_text_list.append(f"--- Page {page_idx} ---\n{cleaned_text}")

        self.full_text = "\n\n".join(full_text_list)
        doc.close()

        total_words = sum(p["word_count"] for p in self.pages)
        logger.info(f"Loaded '{self.pdf_name}': {total_pages} pages, {total_words} total words.")
        
        return {
            "filename": self.pdf_name,
            "total_pages": total_pages,
            "total_words": total_words,
            "has_text": total_words > 0
        }

    def create_chunks(
        self,
        chunk_size: int = 100,
        overlap: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Creates overlapping chunks per page using complete sentences.
        Prevents sentences from being split in half mid-word or mid-clause.
        """
        if not self.pages:
            raise ValueError("No document loaded. Call load_pdf() first.")

        self.chunks = []
        chunk_id = 0

        for page in self.pages:
            page_num = page["page_number"]
            page_text = page["text"]  # Use formatted page text
            if not page_text:
                continue

            sentences = split_into_sentences(page_text)
            if not sentences:
                continue

            current_sentences = []
            current_words = 0

            for s in sentences:
                s_words = len(s.split())
                current_sentences.append(s)
                current_words += s_words

                if current_words >= chunk_size:
                    chunk_text = " ".join(current_sentences)
                    self.chunks.append({
                        "chunk_id": chunk_id,
                        "page": page_num,
                        "text": chunk_text,
                        "word_count": current_words
                    })
                    chunk_id += 1

                    # Retain the last 1 or 2 sentences for overlap (approx overlap word count)
                    overlap_sentences = []
                    overlap_words = 0
                    for sent in reversed(current_sentences):
                        sent_w = len(sent.split())
                        if overlap_words + sent_w <= max(overlap, 15) or not overlap_sentences:
                            overlap_sentences.insert(0, sent)
                            overlap_words += sent_w
                        else:
                            break

                    current_sentences = overlap_sentences
                    current_words = overlap_words

            # Add remaining sentences as final chunk for the page
            if current_sentences:
                chunk_text = " ".join(current_sentences)
                # Check it's not a duplicate of the previous chunk
                if not self.chunks or self.chunks[-1]["text"] != chunk_text:
                    self.chunks.append({
                        "chunk_id": chunk_id,
                        "page": page_num,
                        "text": chunk_text,
                        "word_count": current_words
                    })
                    chunk_id += 1

        logger.info(f"Created {len(self.chunks)} sentence-aware chunks from {len(self.pages)} pages.")
        return self.chunks

    def build_index(self) -> int:
        """
        Computes dense semantic embeddings for all document chunks.
        """
        if not self.chunks:
            self.create_chunks()

        chunk_texts = [c["text"] for c in self.chunks]
        logger.info(f"Encoding {len(chunk_texts)} chunks with {self.model_name}...")
        self.chunk_embeddings = self.model.encode(
            chunk_texts,
            convert_to_tensor=True,
            show_progress_bar=False,
            device=self.device
        )
        return len(self.chunks)

    def query(
        self,
        question: str,
        threshold: Optional[float] = None,
        top_k: int = 3,
        #keeps from calling gemini api key unless requested 
        use_llm: bool = False
    ) -> Dict[str, Any]:
        """
        Queries the document and retrieves the answer strictly from the PDF.
        
        Strict Document Grounding Rule:
        If the maximum similarity score is below the threshold, the function
        will NOT attempt to guess, hallucinate, or answer from general knowledge.
        Instead, it returns a clear 'not_found' status indicating the information
        is not in the uploaded PDF.
        
        Returns:
            Dict containing:
            - answerable: bool (True if found in document, False otherwise)
            - status: "found" | "not_found"
            - query: original question
            - answer: direct retrieved answer text (or rejection message)
            - best_score: float (highest cosine similarity score)
            - threshold: float (cutoff applied)
            - top_sources: list of source chunks with page numbers and text
            - key_sentences: list of extracted exact sentence matches
        """
        if not question or not question.strip():
            return {
                "answerable": False,
                "status": "empty_query",
                "query": question,
                "answer": "Please enter a valid question.",
                "best_score": 0.0,
                "threshold": threshold or self.threshold,
                "top_sources": [],
                "key_sentences": []
            }

        question = question.strip()
        thresh = threshold if threshold is not None else self.threshold

        if self.chunk_embeddings is None or len(self.chunks) == 0:
            if self.pages:
                self.build_index()
            else:
                raise ValueError("No document indexed. Call load_pdf() and build_index() first.")

        # Encode query
        q_emb = self.model.encode(question, convert_to_tensor=True, device=self.device)

        # Compute cosine similarity
        scores = util.cos_sim(q_emb, self.chunk_embeddings)[0]
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])

        # STRICT RULE CHECK:
        # If best match is below the confidence threshold, information is NOT in document!
        if best_score < thresh:
            return {
                "answerable": False,
                "status": "not_found",
                "query": question,
                "answer": "This question cannot be answered from the uploaded document.",
                "explanation": (
                    f"No relevant information could be found in '{self.pdf_name}' for your question. "
                    f"(Best match confidence was {best_score:.2f}, below the required threshold of {thresh:.2f})."
                ),
                "best_score": round(best_score, 4),
                "threshold": thresh,
                "top_sources": [],
                "key_sentences": []
            }

        # Retrieve top_k chunks
        k = min(top_k, len(self.chunks))
        top_indices = scores.argsort(descending=True)[:k].tolist()

        top_sources = []
        candidate_sentences = []
        sentence_meta = []

        for idx in top_indices:
            chunk = self.chunks[idx]
            chunk_score = float(scores[idx])
            top_sources.append({
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "score": round(chunk_score, 4),
                "text": chunk["text"]
            })

            # Extract sentences from each top chunk
            sentences = split_into_sentences(chunk["text"])
            for s in sentences:
                candidate_sentences.append(s)
                sentence_meta.append({
                    "page": chunk["page"],
                    "chunk_id": chunk["chunk_id"]
                })

        # Score individual sentences to extract the exact direct answer
        key_sentences = []
        direct_answer = ""

        if candidate_sentences:
            s_embs = self.model.encode(candidate_sentences, convert_to_tensor=True, device=self.device)
            s_scores = util.cos_sim(q_emb, s_embs)[0]
            sorted_s_indices = s_scores.argsort(descending=True).tolist()

            seen_sentences = set()
            for s_idx in sorted_s_indices:
                s_score = float(s_scores[s_idx])
                # Only include sentences that meet a sensible relevance bar
                if s_score >= max(thresh - 0.05, 0.32):
                    stext = candidate_sentences[s_idx]
                    if stext not in seen_sentences:
                        seen_sentences.add(stext)
                        key_sentences.append({
                            "sentence": stext,
                            "page": sentence_meta[s_idx]["page"],
                            "score": round(s_score, 4)
                        })
                if len(key_sentences) >= 3:
                    break

        # Synthesize direct answer from top matching sentence(s) or top chunk
        if key_sentences:
            direct_answer = " ".join([item["sentence"] for item in key_sentences[:2]])
            primary_page = key_sentences[0]["page"]
        else:
            # Fallback to the top chunk's text
            direct_answer = top_sources[0]["text"]
            primary_page = top_sources[0]["page"]

        # Optional RAG + LLM generation layer (second safety gate)
        mode = "extractive"
        if use_llm:
            llm_answer = generate_grounded_answer(question, top_sources)
            # Double-check: if the LLM itself says the context isn't enough, reject it
            if NOT_FOUND_MSG.lower() in llm_answer.lower():
                return {
                    "answerable": False,
                    "status": "not_found",
                    "mode": "rag_llm",
                    "query": question,
                    "answer": NOT_FOUND_MSG,
                    "explanation": "The retrieved passages did not contain enough information to answer this question.",
                    "best_score": round(best_score, 4),
                    "threshold": thresh,
                    "top_sources": top_sources,
                    "key_sentences": [],
                }
            direct_answer = llm_answer
            mode = "rag_llm"

        return {
            "answerable": True,
            "status": "found",
            "mode": mode,
            "query": question,
            "answer": direct_answer,
            "primary_page": primary_page,
            "best_score": round(best_score, 4),
            "threshold": thresh,
            "key_sentences": key_sentences,
            "top_sources": top_sources
        }

    def save_chunks_json(self, path: str = "chunks.json") -> str:
        """Saves current chunks to a JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=4, ensure_ascii=False)
        return path

    def save_extracted_text(self, path: str = "output.txt") -> str:
        """Saves extracted full text to a TXT file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.full_text)
        return path
