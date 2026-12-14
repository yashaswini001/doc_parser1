import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load .env from the root "DOC parser/" folder
ROOT_ENV = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ROOT_ENV)

NOT_FOUND_MSG = "This question cannot be answered from the uploaded document."

#SYSTEM PROMPT
SYSTEM_INSTRUCTION = f"""You are a strict document question-answering assistant.
Rules:
1. Answer ONLY using the provided PDF excerpts below.
2. Do NOT use outside knowledge or guess anything not directly stated in the excerpts.
3. If the excerpts do not contain enough information to answer the question, reply EXACTLY with:
   {NOT_FOUND_MSG}
4. Always cite the page number(s), e.g., (Page 3).
"""


def generate_grounded_answer(
    question: str,
    sources: list[dict],
    model: str = "gemini-3.5-flash-lite",
) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file.")

    # Format retrieved chunks with page numbers
    context_blocks = [
        f"[Page {s['page']}]\n{s['text']}" for s in sources
    ]
    context_text = "\n\n".join(context_blocks)

    prompt = f"""Document Excerpts:
{context_text}

User Question: {question}

Answer strictly from the excerpts above:"""

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,  # deterministic, reduces hallucination
        ),
    )
    return (response.text or "").strip() or NOT_FOUND_MSG