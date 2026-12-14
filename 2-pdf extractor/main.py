"""
main.py - PDF Document Parser and Grounded Question Answering

Usage:
    Interactive mode:
        python main.py
        (prompts for PDF path, defaults to sample.pdf)

    Direct CLI query:
        python main.py sample.pdf "When was the Constituent Assembly formed?"

Features:
    - Extracts text from any PDF using PyMuPDF
    - Generates output.txt with page-by-page text
    - Generates sentence-aware chunks in chunks.json
    - Dense vector indexing with SentenceTransformers
    - Strict document grounding (Zero Hallucination Guarantee)
"""

import sys
import os
import argparse  #allows you to pass arguments to the script from the command line or the terminal
from doc_parser import DocumentParser

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')


def print_banner():
    print("=" * 68)
    print("        PDF DOCUMENT PARSER & GROUNDED QA SYSTEM")
    print("=" * 68)
    print("  Rule: Only answers questions that can be retrieved from the PDF.")
    print("=" * 68)


def run_pipeline(pdf_path: str, query_text: str = None, threshold: float = 0.38):
    if not os.path.exists(pdf_path):
        # Check if basename exists or parent path exists
        if os.path.exists(os.path.basename(pdf_path)):
            pdf_path = os.path.basename(pdf_path)
        elif os.path.exists(os.path.join("..", pdf_path)):
            pdf_path = os.path.join("..", pdf_path)
        else:
            print(f"Error: File not found at '{pdf_path}'")
            return

#STAGE 1
#pipeline for loading the pdf, extracting text, creating chunks, building index, and answering queries
    print(f"\n[1/4] Loading PDF: {pdf_path}...")
    parser = DocumentParser(threshold=threshold)
    stats = parser.load_pdf(pdf_path)
    print(f"      Pages: {stats['total_pages']} | Words: {stats['total_words']}")

# Check if the PDF has extractable text
    if not stats["has_text"]:
        print("Warning: No extractable text found in this PDF (might be a scanned image).")
        return

#STAGE 2
#save extracted text to a .txt file
    print(f"\n[2/4] Saving extracted full text to 'output.txt'...")
    parser.save_extracted_text("output.txt")
    print("      Saved successfully.")

#STAGE 3
#creating sentence-aware chunks
    print(f"\n[3/4] Creating sentence-aware chunks (chunk_size=100, overlap=20)...")
    chunks = parser.create_chunks(chunk_size=100, overlap=20)
    parser.save_chunks_json("chunks.json")
    print(f"      Created and saved {len(chunks)} chunks to 'chunks.json'.")

#STAGE 4
#building semantic vector index
    print(f"\n[4/4] Building semantic vector index...")
    parser.build_index()
    print("      Semantic index ready!")

    # Helper function to process and display queries
    #nested function
    def answer_question(q: str):
        print("\n" + "-" * 68)
        print(f"Question: \"{q}\"")
        res = parser.query(q)

        if not res["answerable"]:
            print("\n CANNOT ANSWER FROM DOCUMENT:")
            print(f"   {res['answer']}")
            print(f"   Details: {res['explanation']}")
            print("-" * 68)
            return

        print(f"\n ANSWER FOUND at (Page {res.get('primary_page')}, Confidence: {res['best_score']:.2%}):")
        print(f"\nDirect Answer:")
        print(f"   \"{res['answer']}\"")

        if res.get("key_sentences"):
            print("\nKey Extracted Sentences:")
            for item in res["key_sentences"]:
                print(f"   • [Page {item['page']}] \"{item['sentence']}\" (match: {item['score']:.2%})")  #the .2% formats the score as a percentage with two decimal places

#retrieve the top chunks 
        print("\nSource Context Passage:")
        top_chunk = res["top_sources"][0]
        print(f"   [Chunk #{top_chunk['chunk_id']} | Page {top_chunk['page']}]:")
        print(f"   {top_chunk['text']}")
        print("-" * 68)

    # If single query supplied
    if query_text:
        answer_question(query_text)
        return

    # Interactive Loop
    print("\n" + "=" * 68)
    print("  Ready for your questions! Type 'exit' or 'quit' to quit.")
    print("=" * 68)

    while True:
        try:
            q = input("\nAsk something about the document: ").strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit", "q"):
                print("Exiting. Thank you!")
                break
            answer_question(q)
        #handles errors like pressing Ctrl+C or Ctrl+D to exit the program gracefully / or when python cannot catch user input 
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Thank you!")
            break


def main():
    print_banner()

    parser = argparse.ArgumentParser(description="PDF Document Parser with Strict RAG")
    parser.add_argument("pdf", nargs="?", default=None, help="Path to PDF file")
    parser.add_argument("query", nargs="?", default=None, help="Optional question to answer directly")
    parser.add_argument("--threshold", type=float, default=0.38, help="Confidence threshold (default: 0.38)")
    args = parser.parse_args()

    pdf_file = args.pdf

#collect the pdf file, handle interruptions and execute the processing pipeline 
    if not pdf_file:
        default_pdf = "sample.pdf" if os.path.exists("sample.pdf") else "2-pdf extractor/sample.pdf"
        prompt_text = f"Enter PDF file path (press Enter for '{default_pdf}'): "
        try:
            user_input = input(prompt_text).strip()
            pdf_file = user_input if user_input else default_pdf
        except (KeyboardInterrupt, EOFError):
            print("\nAborted.")
            return

    run_pipeline(pdf_file, query_text=args.query, threshold=args.threshold)


if __name__ == "__main__":
    main()
