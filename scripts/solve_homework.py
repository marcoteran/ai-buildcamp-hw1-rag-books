import csv
import json
import os
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from markitdown import MarkItDown
from minsearch import Index
from openai import OpenAI
from pydantic import BaseModel, Field

try:
    from gitsource import chunk_documents
except ImportError as exc:
    raise ImportError(
        "The gitsource package is not installed. Run: uv add gitsource"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
BOOKS_DIR = ROOT / "books"
BOOKS_TEXT_DIR = ROOT / "books_text"

BOOKS_CSV_URL = (
    "https://raw.githubusercontent.com/alexeygrigorev/"
    "ai-engineering-buildcamp-code/main/01-foundation/homework/books.csv"
)

BOOKS_CSV_PATH = DATA_DIR / "books.csv"


Q1_OPTIONS = [12268, 14268, 16268, 18268]
Q2_OPTIONS = [134, 214, 294, 374]
Q3_OPTIONS = [719, 919, 1119, 1319]
Q5_OPTIONS = [4889, 6889, 8889, 10889]
Q6_OPTIONS = [24, 224, 424, 624]


def closest_option(value: int, options: list[int]) -> int:
    """Return the closest multiple-choice option."""
    return min(options, key=lambda option: abs(option - value))


def ensure_directories() -> None:
    """Create all required local directories."""
    DATA_DIR.mkdir(exist_ok=True)
    BOOKS_DIR.mkdir(exist_ok=True)
    BOOKS_TEXT_DIR.mkdir(exist_ok=True)


def download_file(url: str, output_path: Path) -> None:
    """Download a file from URL into output_path."""
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"Already exists: {output_path}")
        return

    print(f"Downloading: {url}")
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    output_path.write_bytes(response.content)
    print(f"Saved: {output_path}")


def download_books_csv() -> None:
    """Download the homework CSV with book links."""
    download_file(BOOKS_CSV_URL, BOOKS_CSV_PATH)


def find_pdf_url(row: dict) -> str:
    """Find the PDF URL in a CSV row without assuming exact column names."""
    for value in row.values():
        if isinstance(value, str) and value.lower().startswith("http"):
            if ".pdf" in value.lower():
                return value
    raise ValueError(f"No PDF URL found in row: {row}")


def safe_filename_from_url(url: str) -> str:
    """Generate a stable local filename from a PDF URL."""
    parsed = urlparse(url)
    name = Path(parsed.path).name

    if not name.lower().endswith(".pdf"):
        name = name + ".pdf"

    name = name.replace("%20", "-")
    name = re.sub(r"[^a-zA-Z0-9_.-]+", "-", name)
    return name


def download_all_pdfs() -> list[Path]:
    """Download all PDFs from books.csv into books/."""
    pdf_paths = []

    with BOOKS_CSV_PATH.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    print(f"CSV rows: {len(rows)}")
    print(f"CSV columns: {reader.fieldnames}")

    for row in rows:
        url = find_pdf_url(row)
        filename = safe_filename_from_url(url)
        output_path = BOOKS_DIR / filename
        download_file(url, output_path)
        pdf_paths.append(output_path)

    return pdf_paths


def convert_pdfs_to_markdown(pdf_paths: list[Path]) -> list[Path]:
    """Convert downloaded PDFs to Markdown using markitdown."""
    converter = MarkItDown()
    md_paths = []

    for pdf_path in pdf_paths:
        md_path = BOOKS_TEXT_DIR / f"{pdf_path.stem}.md"

        if md_path.exists() and md_path.stat().st_size > 0:
            print(f"Markdown already exists: {md_path}")
            md_paths.append(md_path)
            continue

        print(f"Converting to markdown: {pdf_path.name}")
        result = converter.convert(str(pdf_path))
        md_path.write_text(result.text_content, encoding="utf-8")
        print(f"Saved markdown: {md_path}")

        md_paths.append(md_path)

    return md_paths


def is_think_python(path: Path | str) -> bool:
    """Detect whether a path/source corresponds to Think Python."""
    value = str(path).lower()
    normalized = value.replace("-", "").replace("_", "").replace(" ", "")
    return "thinkpython" in normalized


def is_think_dsp(path: Path | str) -> bool:
    value = str(path).lower()
    normalized = value.replace("-", "").replace("_", "").replace(" ", "")
    return "thinkdsp" in normalized


def is_think_java(path: Path | str) -> bool:
    value = str(path).lower()
    normalized = value.replace("-", "").replace("_", "").replace(" ", "")
    return "thinkjava" in normalized


def is_think_complexity(path: Path | str) -> bool:
    value = str(path).lower()
    normalized = value.replace("-", "").replace("_", "").replace(" ", "")
    return "thinkcomplexity" in normalized


def source_to_book_title(source: str) -> str:
    """Map a source filename to one of the homework answer choices."""
    if is_think_python(source):
        return "Think Python"
    if is_think_dsp(source):
        return "Think DSP"
    if is_think_java(source):
        return "Think Java"
    if is_think_complexity(source):
        return "Think Complexity"
    return source


def count_think_python_lines(md_paths: list[Path]) -> int:
    """Count raw Markdown lines for Think Python."""
    think_python_paths = [path for path in md_paths if is_think_python(path.name)]

    if not think_python_paths:
        raise FileNotFoundError(
            "Could not identify the Think Python markdown file. "
            f"Available files: {[path.name for path in md_paths]}"
        )

    think_python_path = think_python_paths[0]
    text = think_python_path.read_text(encoding="utf-8")
    line_count = len(text.splitlines())

    print(f"Think Python markdown file: {think_python_path.name}")
    print(f"Think Python raw line count: {line_count}")

    return line_count


def read_markdown_documents(md_paths: list[Path]) -> list[dict]:
    """
    Read markdown files and prepare documents as required:
    - split into lines
    - remove empty/whitespace-only lines
    - return dicts with source and content
    """
    documents = []

    for md_path in md_paths:
        text = md_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        non_empty_lines = [line.strip() for line in lines if line.strip()]

        documents.append(
            {
                "source": md_path.name,
                "content": non_empty_lines,
            }
        )

        print(
            f"Prepared {md_path.name}: "
            f"{len(lines)} raw lines, {len(non_empty_lines)} non-empty lines"
        )

    return documents


def chunk_all_documents(documents: list[dict]) -> list[dict]:
    """
    Chunk documents using gitsource.chunk_documents with the required settings:
    size=100 and step=50.
    """
    chunks = chunk_documents(documents, size=100, step=50)
    print(f"Total chunks produced: {len(chunks)}")
    return chunks


def count_think_python_chunks(chunks: list[dict]) -> int:
    """Count chunks whose source is Think Python."""
    think_python_chunks = [
        chunk for chunk in chunks
        if is_think_python(chunk.get("source", ""))
    ]

    print(f"Think Python chunks: {len(think_python_chunks)}")
    return len(think_python_chunks)


def prepare_documents_for_index(chunks: list[dict]) -> list[dict]:
    """
    Convert chunk content lists into strings for minsearch indexing.
    """
    documents = []

    for i, chunk in enumerate(chunks):
        content = chunk.get("content", "")

        if isinstance(content, list):
            content = "\n".join(content)

        documents.append(
            {
                "id": i,
                "source": chunk.get("source", ""),
                "content": content,
            }
        )

    return documents


def build_index(documents: list[dict]) -> Index:
    """Build a minsearch index over chunk documents."""
    index = Index(
        text_fields=["content"],
        keyword_fields=["source"],
    )
    index.fit(documents)
    return index


instructions = """
You're a course assistant, your task is to answer the QUESTION from the
course students using the provided CONTEXT
"""

prompt_template = """
<QUESTION>
{question}
</QUESTION>

<CONTEXT>
{context}
</CONTEXT>
""".strip()


def build_prompt(question: str, search_results: list[dict]) -> str:
    context = json.dumps(search_results, indent=2)
    prompt = prompt_template.format(
        question=question,
        context=context,
    ).strip()
    return prompt


def get_usage(response) -> tuple[int, int]:
    """
    Extract input and output token usage from an OpenAI Responses API response.
    """
    usage = response.usage

    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)

    if input_tokens is None:
        input_tokens = usage.get("input_tokens")

    if output_tokens is None:
        output_tokens = usage.get("output_tokens")

    return int(input_tokens), int(output_tokens)


def llm(
    openai_client: OpenAI,
    user_prompt: str,
    instructions: str,
    model: str = "gpt-4o-mini",
) -> tuple[str, int, int]:
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": user_prompt},
    ]

    response = openai_client.responses.create(
        model=model,
        input=messages,
    )

    input_tokens, output_tokens = get_usage(response)

    return response.output_text, input_tokens, output_tokens


def search(index: Index, question: str) -> list[dict]:
    return index.search(question, num_results=5)


def rag(
    openai_client: OpenAI,
    index: Index,
    query: str,
) -> tuple[str, int, int, list[dict]]:
    search_results = search(index, query)
    prompt = build_prompt(query, search_results)
    answer, input_tokens, output_tokens = llm(
        openai_client=openai_client,
        user_prompt=prompt,
        instructions=instructions,
    )
    return answer, input_tokens, output_tokens, search_results


class RAGResponse(BaseModel):
    answer: str = Field(
        description="The main answer to the user's question in markdown"
    )
    found_answer: bool = Field(
        description="True if relevant information was found in the documentation"
    )
    confidence: float = Field(
        description="Confidence score from 0.0 to 1.0"
    )
    confidence_explanation: str = Field(
        description="Explanation about the confidence level"
    )
    answer_type: Literal[
        "how-to",
        "explanation",
        "troubleshooting",
        "comparison",
        "reference",
    ] = Field(description="The category of the answer")
    followup_questions: list[str] = Field(
        description="Suggested follow-up questions"
    )


def llm_structured(
    openai_client: OpenAI,
    user_prompt: str,
    instructions: str,
    model: str = "gpt-4o-mini",
) -> tuple[RAGResponse, int, int]:
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": user_prompt},
    ]

    response = openai_client.responses.parse(
        model=model,
        input=messages,
        text_format=RAGResponse,
    )

    input_tokens, output_tokens = get_usage(response)

    return response.output_parsed, input_tokens, output_tokens


def rag_structured(
    openai_client: OpenAI,
    index: Index,
    query: str,
) -> tuple[RAGResponse, int, int, list[dict]]:
    search_results = search(index, query)
    prompt = build_prompt(query, search_results)
    parsed_answer, input_tokens, output_tokens = llm_structured(
        openai_client=openai_client,
        user_prompt=prompt,
        instructions=instructions,
    )
    return parsed_answer, input_tokens, output_tokens, search_results


def main() -> None:
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY was not found. Create a .env file with OPENAI_API_KEY=..."
        )

    openai_client = OpenAI()

    ensure_directories()

    print("\n=== Step 1: Download CSV ===")
    download_books_csv()

    print("\n=== Step 2: Download PDFs ===")
    pdf_paths = download_all_pdfs()

    print("\n=== Step 3: Convert PDFs to Markdown ===")
    md_paths = convert_pdfs_to_markdown(pdf_paths)

    print("\n=== Q1: Count Think Python lines ===")
    q1_value = count_think_python_lines(md_paths)
    q1_answer = closest_option(q1_value, Q1_OPTIONS)

    print("\n=== Step 4: Prepare documents ===")
    raw_documents = read_markdown_documents(md_paths)

    print("\n=== Step 5: Chunk documents ===")
    chunks = chunk_all_documents(raw_documents)

    print("\n=== Q2: Count Think Python chunks ===")
    q2_value = count_think_python_chunks(chunks)
    q2_answer = closest_option(q2_value, Q2_OPTIONS)

    print("\n=== Step 6: Prepare documents for indexing ===")
    indexed_documents = prepare_documents_for_index(chunks)

    print("\n=== Q3: Count indexed documents ===")
    q3_value = len(indexed_documents)
    q3_answer = closest_option(q3_value, Q3_OPTIONS)
    print(f"Indexed documents: {q3_value}")

    print("\n=== Step 7: Build minsearch index ===")
    index = build_index(indexed_documents)

    print("\n=== Q4: Search top result ===")
    query = "python function definition"
    results = index.search(query, num_results=5)
    top_source = results[0]["source"]
    q4_answer = source_to_book_title(top_source)

    print(f"Top source: {top_source}")
    print(f"Top source mapped to answer choice: {q4_answer}")

    print("\n=== Q5: Full RAG ===")
    rag_answer, q5_input_tokens, q5_output_tokens, _ = rag(
        openai_client=openai_client,
        index=index,
        query=query,
    )

    q5_answer = closest_option(q5_input_tokens, Q5_OPTIONS)

    print("\nRAG answer:")
    print(rag_answer)
    print(f"\nQ5 input tokens: {q5_input_tokens}")
    print(f"Q5 output tokens: {q5_output_tokens}")

    print("\n=== Q6: Structured RAG ===")
    structured_answer, structured_input_tokens, structured_output_tokens, _ = rag_structured(
        openai_client=openai_client,
        index=index,
        query=query,
    )

    q6_more_tokens = structured_input_tokens - q5_input_tokens
    q6_answer = closest_option(q6_more_tokens, Q6_OPTIONS)

    print("\nStructured RAG answer:")
    print(structured_answer.model_dump_json(indent=2))
    print(f"\nStructured input tokens: {structured_input_tokens}")
    print(f"Structured output tokens: {structured_output_tokens}")
    print(f"More input tokens than unstructured: {q6_more_tokens}")

    print("\n==============================")
    print("FINAL HOMEWORK RESULTS")
    print("==============================")
    print(f"Q1 raw value: {q1_value} | closest option: {q1_answer:,}")
    print(f"Q2 raw value: {q2_value} | closest option: {q2_answer}")
    print(f"Q3 raw value: {q3_value} | closest option: {q3_answer}")
    print(f"Q4 answer: {q4_answer}")
    print(f"Q5 raw value: {q5_input_tokens} | closest option: {q5_answer}")
    print(f"Q6 raw value: {q6_more_tokens} | closest option: {q6_answer}")
    print("==============================")


if __name__ == "__main__":
    main()