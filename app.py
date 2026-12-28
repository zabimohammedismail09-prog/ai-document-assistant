import hashlib
import os
import time

import chromadb
import streamlit as st
from docx import Document
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pypdf import PdfReader

CHAT_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-2"

load_dotenv()
st.set_page_config(page_title="AI Document Assistant", page_icon="📄")
st.title("Chat with your documents")

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("Add GEMINI_API_KEY to your .env file, then restart the app.")
    st.stop()

client = genai.Client(api_key=api_key)


def ask_gemini(prompt):
    """Try the main model, then a lighter backup, pausing between attempts."""
    for model in (CHAT_MODEL, "gemini-3.1-flash-lite"):
        for wait in (2, 5):
            try:
                return client.models.generate_content(model=model, contents=prompt).text
            except errors.ServerError:
                time.sleep(wait)
    return "Gemini is busy right now. Please ask again in a minute."


@st.cache_resource
def get_db():
    return chromadb.EphemeralClient()


def read_sections(file):
    """Return (label, text) pairs: one per PDF page, or one per Word/text file."""
    name = file.name.lower()
    if name.endswith(".pdf"):
        return [(f"{file.name}, page {n}", page.extract_text() or "")
                for n, page in enumerate(PdfReader(file).pages, start=1)]
    if name.endswith(".docx"):
        doc = Document(file)
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            lines += [" | ".join(c.text for c in row.cells) for row in table.rows]
        return [(file.name, "\n".join(lines))]
    return [(file.name, file.getvalue().decode("utf-8", errors="ignore"))]


def read_chunks(files, size=1000, overlap=200):
    """Split every document into overlapping chunks and remember the source."""
    chunks, sources = [], []
    for file in files:
        for label, text in read_sections(file):
            for start in range(0, len(text), size - overlap):
                piece = text[start:start + size].strip()
                if piece:
                    chunks.append(piece)
                    sources.append(label)
    return chunks, sources


def embed(texts):
    """Return one embedding per text, sending 50 texts per request."""
    vectors = []
    for i in range(0, len(texts), 50):
        contents = [
            types.Content(parts=[types.Part.from_text(text=t)])
            for t in texts[i:i + 50]
        ]
        result = client.models.embed_content(model=EMBED_MODEL, contents=contents)
        vectors.extend(e.values for e in result.embeddings)
    return vectors


files = st.file_uploader(
    "Upload documents", type=["pdf", "docx", "txt"], accept_multiple_files=True
)
if not files:
    st.info("Upload one or more documents to start asking questions.")
    st.stop()

digest = hashlib.md5()
for f in sorted(files, key=lambda f: f.name):
    digest.update(f.name.encode() + hashlib.md5(f.getvalue()).digest())
doc_id = "docs_" + digest.hexdigest()
collection = get_db().get_or_create_collection(doc_id)

if collection.count() == 0:
    with st.spinner("Reading your documents..."):
        chunks, sources = read_chunks(files)
        if not chunks:
            st.error("No text found. Scanned files need OCR first.")
            st.stop()
        vectors = embed([f"title: none | text: {c}" for c in chunks])
        collection.add(
            ids=[str(i) for i in range(len(chunks))],
            documents=chunks,
            embeddings=vectors,
            metadatas=[{"source": x} for x in sources],
        )

# Start a fresh chat when the documents change
if st.session_state.get("doc_id") != doc_id:
    st.session_state.doc_id = doc_id
    st.session_state.messages = []

for message in st.session_state.messages:
    st.chat_message(message["role"]).write(message["content"])

question = st.chat_input("Ask something about your documents")
if question:
    st.chat_message("user").write(question)

    query_vector = embed([f"task: search result | query: {question}"])[0]
    found = collection.query(
        query_embeddings=[query_vector],
        n_results=min(6, collection.count()),
    )
    context = "\n\n".join(
        f"[{m['source']}] {d}"
        for d, m in zip(found["documents"][0], found["metadatas"][0])
    )
    history = "\n".join(
        f"{m['role']}: {m['content']}" for m in st.session_state.messages[-6:]
    )
    prompt = f"""Answer using only the document context below, and name the sources.
If the answer is not in the context, say you could not find it in the documents.
Reply in the language of the question.

Chat so far:
{history}

Document context:
{context}

Question: {question}"""

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask_gemini(prompt)
        st.write(answer)
        with st.expander("Sources used"):
            for source in dict.fromkeys(m["source"] for m in found["metadatas"][0]):
                st.write(source)

    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]