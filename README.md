# AI Engineering Buildcamp Homework 1: RAG over Books

This repository contains a reproducible solution for Homework 1 of the AI
Engineering Buildcamp: from RAG to Agents, Cohort 3.

## What the notebook does

The notebook downloads the homework `books.csv`, downloads the linked PDFs,
converts the PDFs to Markdown with `markitdown`, chunks the extracted text with
`gitsource`, indexes the chunks with `minsearch`, and answers Questions 1 to 6.

It also runs both unstructured and structured RAG calls with the OpenAI Responses
API using `OPENAI_API_KEY` from `.env`.

## Notebook location

Open and run:

```text
notebooks/01_rag_books_homework.ipynb
```

## Run with uv

From the repository root:

```powershell
uv sync
uv run python -m ipykernel install --user --name ai-buildcamp-hw1-rag-books
uv run jupyter notebook notebooks/01_rag_books_homework.ipynb
```

Run the notebook top to bottom. Generated files are written to:

- `data/books.csv`
- `books/`
- `books_text/`
