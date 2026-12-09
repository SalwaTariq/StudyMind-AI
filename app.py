
"""
StudyMind AI — Your Personal AI Knowledge Assistant
A beginner-friendly, single-file Streamlit app using Gemini and source-grounded retrieval.
"""

import io
import os
import re
import json
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader
from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# ----------------------------- Configuration -----------------------------
APP_NAME = "StudyMind AI"
GEMINI_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
TOP_K = 6
MAX_FILE_MB = 20

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root { --sm-ink:#172033; --sm-muted:#667085; --sm-accent:#6558d3; }
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1250px;}
[data-testid="stSidebar"] {background: #f7f7fc;}
.hero {padding: 1.5rem 1.7rem; border-radius: 18px; background: linear-gradient(120deg,#efedff,#f7f5ff 55%,#eef7ff); border:1px solid #e4e0ff; margin-bottom:1rem;}
.hero h1 {color:#242044; margin:0; font-size:2rem;}
.hero p {color:#5d5b75; margin:.45rem 0 0 0;}
.metric-card {background:#fff; border:1px solid #e8e8f0; padding:1rem; border-radius:14px;}
.source-card {background:#fff; border:1px solid #e8e8f0; padding:.8rem 1rem; border-radius:12px; margin:.35rem 0;}
.small-muted {color:#667085; font-size:.88rem;}
.stButton>button {border-radius:10px;}
div[data-testid="stChatMessage"] {border:1px solid #eeeef5; border-radius:14px; padding:.5rem;}
</style>
""", unsafe_allow_html=True)


# ----------------------------- State helpers -----------------------------
def init_state():
    defaults = {
        "notebooks": {},
        "current_notebook": None,
        "page": "Dashboard",
        "chat_history": {},
        "generated": {},
        "flashcard_index": 0,
        "flashcard_reveal": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if not st.session_state.notebooks:
        create_notebook("My first notebook")


def create_notebook(name):
    notebook_id = hashlib.sha1(f"{name}-{datetime.utcnow().isoformat()}".encode()).hexdigest()[:10]
    st.session_state.notebooks[notebook_id] = {
        "name": name.strip() or "Untitled notebook",
        "sources": {},
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    st.session_state.current_notebook = notebook_id
    st.session_state.chat_history[notebook_id] = []
    st.session_state.generated[notebook_id] = {}
    return notebook_id


def current_notebook():
    notebook_id = st.session_state.current_notebook
    if notebook_id not in st.session_state.notebooks:
        if st.session_state.notebooks:
            notebook_id = next(iter(st.session_state.notebooks))
            st.session_state.current_notebook = notebook_id
        else:
            notebook_id = create_notebook("My first notebook")
    return st.session_state.notebooks[notebook_id]


def current_id():
    return st.session_state.current_notebook


# ----------------------------- API helpers -----------------------------
def get_api_key():
    key = None
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass
    return key or os.getenv("GEMINI_API_KEY")


def get_client():
    key = get_api_key()
    if not key:
        return None
    return genai.Client(api_key=key)


def api_error_message(exc):
    message = str(exc).lower()
    if "429" in message or "resource_exhausted" in message or "quota" in message:
        return "Gemini API quota or rate limit reached. Please wait and try again, or check your Google AI Studio quota."
    if "401" in message or "403" in message or "api key" in message or "permission" in message:
        return "Gemini authentication failed. Check that GEMINI_API_KEY is correct and enabled."
    return f"Gemini request failed: {exc}"


def generate_text(prompt, system_instruction=None, temperature=0.3):
    client = get_client()
    if client is None:
        raise RuntimeError("Gemini API key is missing. Add GEMINI_API_KEY in Streamlit Secrets or as an environment variable.")
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_instruction,
    )
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=config,
    )
    return (response.text or "").strip()


# ----------------------------- Document ingestion -----------------------------
def extract_pdf(data):
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((text, i))
    return pages


def extract_docx(data):
    doc = Document(io.BytesIO(data))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            text += "\n" + " | ".join(cell.text for cell in row.cells)
    return [(text, None)] if text.strip() else []


def extract_source_text(filename, data):
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return extract_pdf(data)
    if ext == "docx":
        return extract_docx(data)
    if ext == "csv":
        frame = pd.read_csv(io.BytesIO(data)).fillna("")
        return [(frame.to_string(index=False), None)]
    if ext in ("txt", "md"):
        return [(data.decode("utf-8", errors="replace"), None)]
    raise ValueError("Unsupported file type.")


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + int(chunk_size * 0.65), end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def embed_texts(texts, task_type):
    client = get_client()
    if client is None:
        raise RuntimeError("Gemini API key is missing.")
    vectors = []
    # Batch to keep requests reasonably small.
    for offset in range(0, len(texts), 64):
        batch = texts[offset:offset + 64]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend([item.values for item in response.embeddings])
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def process_uploaded_file(uploaded_file):
    data = uploaded_file.getvalue()
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the {MAX_FILE_MB} MB per-file limit.")
    pages = extract_source_text(uploaded_file.name, data)
    chunks = []
    for page_text, page_number in pages:
        for chunk in split_text(page_text):
            chunks.append({
                "text": chunk,
                "page": page_number,
                "source": uploaded_file.name,
            })
    if not chunks:
        raise ValueError("No readable text was found. Scanned PDFs may need OCR before uploading.")
    vectors = embed_texts([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    source_id = hashlib.sha256(data).hexdigest()[:12]
    return source_id, {
        "name": uploaded_file.name,
        "chunks": chunks,
        "vectors": vectors,
        "size": len(data),
        "added": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "kind": "file",
    }


def add_youtube_source(url):
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
    if not match:
        raise ValueError("Please enter a valid YouTube video URL.")
    video_id = match.group(1)
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        transcript = YouTubeTranscriptApi().fetch(video_id)
        text = " ".join(
            getattr(item, "text", item.get("text", "") if isinstance(item, dict) else "")
            for item in transcript
        )
    except Exception as exc:
        raise ValueError(f"Could not retrieve a transcript. The video may have captions disabled or unavailable. Details: {exc}")
    chunks = [{"text": c, "page": None, "source": f"YouTube: {video_id}"}
              for c in split_text(text)]
    if not chunks:
        raise ValueError("The transcript was empty.")
    vectors = embed_texts([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    source_id = hashlib.sha256(url.encode()).hexdigest()[:12]
    return source_id, {
        "name": f"YouTube video ({video_id})",
        "chunks": chunks,
        "vectors": vectors,
        "size": len(text.encode("utf-8")),
        "added": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "kind": "youtube",
    }


# ----------------------------- Retrieval and grounded answers -----------------------------
def all_chunks(notebook):
    rows = []
    for source_id, source in notebook["sources"].items():
        for i, chunk in enumerate(source["chunks"]):
            rows.append((source_id, i, chunk, source["vectors"][i]))
    return rows


def retrieve(query, notebook, top_k=TOP_K):
    rows = all_chunks(notebook)
    if not rows:
        return []
    query_vector = embed_texts([query], "RETRIEVAL_QUERY")[0]
    matrix = np.vstack([row[3] for row in rows])
    scores = matrix @ query_vector
    selected = np.argsort(scores)[::-1][:min(top_k, len(rows))]
    results = []
    for index in selected:
        source_id, chunk_index, chunk, _ = rows[int(index)]
        results.append({**chunk, "score": float(scores[index]), "source_id": source_id})
    return results


def format_citation(item):
    page = f", page {item['page']}" if item.get("page") else ""
    return f"[{item['source']}{page}]"


def answer_question(question, notebook, history):
    matches = retrieve(question, notebook)
    if not matches:
        return "Please add at least one source to this notebook before asking questions.", []
    context = "\n\n".join(
        f"SOURCE {i+1} {format_citation(item)}:\n{item['text']}"
        for i, item in enumerate(matches)
    )
    recent_history = history[-8:]
    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in recent_history
    )
    prompt = f"""You are StudyMind AI, a careful research assistant.
Answer the user's question using ONLY the supplied source excerpts and relevant conversation context.
If the excerpts do not contain enough evidence, say: "I couldn't find sufficient information about this in your uploaded sources."
Do not use outside knowledge to fill gaps. Do not invent quotes, filenames, page numbers, or citations.
Cite factual claims with the exact source labels such as [filename.pdf, page 2].
Be clear when sources disagree.

RECENT CONVERSATION:
{history_text}

SOURCE EXCERPTS:
{context}

USER QUESTION:
{question}

Write a useful, structured answer with citations."""
    response = generate_text(prompt, system_instruction="Ground every factual answer in the supplied excerpts.")
    return response, matches


# ----------------------------- Export helpers -----------------------------
def make_pdf(text):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=48, leftMargin=48, topMargin=48, bottomMargin=48)
    styles = getSampleStyleSheet()
    story = []
    for line in text.splitlines():
        safe = (line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        if line.startswith("#"):
            story.append(Paragraph(safe.lstrip("# ").strip(), styles["Heading2"]))
        elif line.strip():
            story.append(Paragraph(safe, styles["BodyText"]))
        else:
            story.append(Spacer(1, 8))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def export_controls(label, content, filename):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button("Download TXT", content, f"{filename}.txt", "text/plain", key=f"{filename}_txt")
    with c2:
        st.download_button("Download Markdown", content, f"{filename}.md", "text/markdown", key=f"{filename}_md")
    with c3:
        st.download_button("Download PDF", make_pdf(content), f"{filename}.pdf", "application/pdf", key=f"{filename}_pdf")


def source_context(notebook, query="Create a comprehensive overview of the uploaded material.", limit=18):
    matches = retrieve(query, notebook, top_k=limit)
    if not matches:
        return ""
    return "\n\n".join(f"{format_citation(m)}\n{m['text']}" for m in matches)


def generate_from_sources(task, notebook, extra=""):
    context = source_context(notebook, task, limit=18)
    if not context:
        raise ValueError("Add at least one source before generating study material.")
    prompt = f"""Use only the following uploaded source excerpts to complete this task:
TASK: {task}
INSTRUCTIONS: {extra}
If the source excerpts do not support a detail, do not invent it. Keep source references where useful.
SOURCE EXCERPTS:
{context}"""
    return generate_text(prompt, temperature=0.4)


def notebook_key():
    return current_id() or "none"


# ----------------------------- Sidebar -----------------------------
init_state()
with st.sidebar:
    st.markdown("## 🧠 StudyMind AI")
    st.caption("Your personal AI knowledge assistant")
    st.markdown("---")
    st.markdown("**Your notebooks**")
    ids = list(st.session_state.notebooks.keys())
    labels = {i: st.session_state.notebooks[i]["name"] for i in ids}
    selected = st.selectbox(
        "Active notebook",
        ids,
        format_func=lambda x: f"📚 {labels[x]}",
        index=ids.index(st.session_state.current_notebook) if st.session_state.current_notebook in ids else 0,
        label_visibility="collapsed",
    )
    st.session_state.current_notebook = selected
    with st.expander("＋ Create a notebook"):
        new_name = st.text_input("Notebook name", key="new_notebook_name")
        if st.button("Create notebook", use_container_width=True):
            if new_name.strip():
                create_notebook(new_name)
                st.rerun()
            else:
                st.warning("Enter a notebook name.")
    with st.expander("Manage notebooks"):
        for nid, nb in list(st.session_state.notebooks.items()):
            left, right = st.columns([4, 1])
            left.write(f"**{nb['name']}**")
            if right.button("🗑️", key=f"delete_{nid}", help="Delete notebook"):
                if len(st.session_state.notebooks) == 1:
                    st.warning("Keep at least one notebook.")
                else:
                    del st.session_state.notebooks[nid]
                    st.session_state.chat_history.pop(nid, None)
                    st.session_state.generated.pop(nid, None)
                    st.session_state.current_notebook = next(iter(st.session_state.notebooks))
                    st.rerun()
    st.markdown("---")
    pages = [
        "Dashboard", "Sources", "AI Chat", "Discover & Research",
        "Summaries", "Study Guides", "Quiz Generator", "Flashcards",
        "FAQ Generator", "Audio Overview", "Settings"
    ]
    st.session_state.page = st.radio("Workspace", pages, label_visibility="collapsed")
    st.markdown("---")
    st.caption("🔐 Your API key stays in Streamlit Secrets.")
    st.caption("Session data is temporary unless exported.")


nb = current_notebook()
page = st.session_state.page

# ----------------------------- Header -----------------------------
st.markdown(f"""
<div class="hero">
  <h1>🧠 StudyMind AI</h1>
  <p>Your personal AI research and learning workspace · Active notebook: <b>{nb['name']}</b></p>
</div>
""", unsafe_allow_html=True)

if not get_api_key():
    st.warning("Gemini API key not found. Add GEMINI_API_KEY in Streamlit Cloud → App settings → Secrets, or set it as an environment variable for local development.")
    st.code('GEMINI_API_KEY = "your_google_ai_studio_key"', language="toml")


# ----------------------------- Dashboard -----------------------------
if page == "Dashboard":
    source_count = len(nb["sources"])
    chunk_count = sum(len(s["chunks"]) for s in nb["sources"].values())
    chat_count = len(st.session_state.chat_history.get(current_id(), []))
    c1, c2, c3 = st.columns(3)
    c1.metric("Sources", source_count)
    c2.metric("Knowledge chunks", chunk_count)
    c3.metric("Chat messages", chat_count)
    st.subheader("Welcome to your knowledge workspace")
    st.write("Upload your study material, then use the AI tools to understand, research, and revise it.")
    a, b = st.columns(2)
    with a:
        st.markdown("### 📂 Add knowledge sources")
        st.write("Upload PDF, Word, text, Markdown, or CSV documents.")
        if st.button("Open Sources", use_container_width=True):
            st.session_state.page = "Sources"
            st.rerun()
    with b:
        st.markdown("### 💬 Ask your documents")
        st.write("Get evidence-based answers with source references.")
        if st.button("Open AI Chat", use_container_width=True):
            st.session_state.page = "AI Chat"
            st.rerun()
    st.markdown("### What you can do")
    features = [
        ("💬 AI Chat", "Ask questions across all sources in this notebook."),
        ("📝 Summaries", "Turn long documents into clear summaries and key points."),
        ("🎯 Quizzes", "Test your understanding with interactive questions."),
        ("🗂️ Flashcards", "Create quick revision cards from your sources."),
        ("🔎 Research", "Find relevant evidence and passages across documents."),
        ("🎧 Audio", "Create a spoken version of an AI-generated overview."),
    ]
    cols = st.columns(3)
    for i, (title, desc) in enumerate(features):
        with cols[i % 3]:
            st.markdown(f'<div class="source-card"><b>{title}</b><br><span class="small-muted">{desc}</span></div>', unsafe_allow_html=True)
    if nb["sources"]:
        st.subheader("Recent sources")
        for source in list(nb["sources"].values())[-5:]:
            st.write(f"📄 **{source['name']}** · {len(source['chunks'])} chunks · {source['added']}")


# ----------------------------- Sources -----------------------------
elif page == "Sources":
    st.subheader("📚 Manage sources")
    st.write("Add documents or a YouTube transcript to the active notebook.")
    uploads = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "docx", "csv", "md"],
        accept_multiple_files=True,
        help=f"Maximum {MAX_FILE_MB} MB per file. Scanned PDFs need OCR before upload.",
        key=f"upload_{current_id()}",
    )
    if uploads:
        for uploaded in uploads:
            fingerprint = hashlib.sha256(uploaded.getvalue()).hexdigest()[:12]
            if fingerprint not in nb["sources"]:
                with st.spinner(f"Processing {uploaded.name}..."):
                    try:
                        sid, source = process_uploaded_file(uploaded)
                        nb["sources"][sid] = source
                        st.success(f"Added {uploaded.name} ({len(source['chunks'])} chunks).")
                    except Exception as exc:
                        st.error(f"{uploaded.name}: {api_error_message(exc) if '429' in str(exc) else exc}")
            else:
                st.info(f"{uploaded.name} is already in this notebook.")
    with st.expander("＋ Add a YouTube video"):
        youtube_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
        if st.button("Add video transcript"):
            if youtube_url.strip():
                with st.spinner("Retrieving transcript and creating embeddings..."):
                    try:
                        sid, source = add_youtube_source(youtube_url.strip())
                        nb["sources"][sid] = source
                        st.success("YouTube transcript added as a source.")
                    except Exception as exc:
                        st.error(str(exc))
            else:
                st.warning("Enter a YouTube URL.")
    st.markdown("---")
    st.subheader(f"Notebook sources ({len(nb['sources'])})")
    if not nb["sources"]:
        st.info("No sources yet. Upload a document to get started.")
    for sid, source in list(nb["sources"].items()):
        with st.container(border=True):
            left, middle, right = st.columns([5, 2, 1])
            left.markdown(f"**📄 {source['name']}**")
            left.caption(f"Added {source['added']} · {len(source['chunks'])} text chunks")
            middle.caption(f"{source['size'] / 1024:.1f} KB")
            if right.button("Remove", key=f"remove_{sid}"):
                del nb["sources"][sid]
                st.rerun()


# ----------------------------- AI Chat -----------------------------
elif page == "AI Chat":
    st.subheader("💬 Chat with your sources")
    st.caption("Answers are grounded in retrieved excerpts from this notebook.")
    history = st.session_state.chat_history.setdefault(current_id(), [])
    top1, top2 = st.columns([4, 1])
    top1.write(f"**{len(nb['sources'])} sources available**")
    if top2.button("Clear chat"):
        history.clear()
        st.rerun()
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask a question about your sources...")
    if question:
        history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching sources and preparing an answer..."):
                try:
                    response, used_sources = answer_question(question, nb, history[:-1])
                    st.markdown(response)
                    if used_sources:
                        with st.expander("Sources considered"):
                            seen = set()
                            for item in used_sources:
                                citation = format_citation(item)
                                if citation not in seen:
                                    st.write(f"- {citation}")
                                    seen.add(citation)
                    history.append({"role": "assistant", "content": response})
                except Exception as exc:
                    st.error(api_error_message(exc))


# ----------------------------- Research -----------------------------
elif page == "Discover & Research":
    st.subheader("🔎 Discover & Research")
    query = st.text_input("What topic or question do you want to investigate?", placeholder="e.g. What are the main causes of climate change?")
    if st.button("Find evidence", type="primary"):
        if not query.strip():
            st.warning("Enter a topic or question.")
        elif not nb["sources"]:
            st.warning("Add sources first.")
        else:
            with st.spinner("Retrieving relevant passages..."):
                try:
                    results = retrieve(query, nb, top_k=10)
                    for i, item in enumerate(results, 1):
                        with st.container(border=True):
                            st.markdown(f"**{i}. {format_citation(item)}** · relevance {item['score']:.2f}")
                            st.write(item["text"])
                except Exception as exc:
                    st.error(api_error_message(exc))


# ----------------------------- Summaries -----------------------------
elif page == "Summaries":
    st.subheader("📝 Smart Summaries")
    length = st.selectbox("Summary style", ["Short overview", "Detailed summary", "Chapter/section-wise summary", "Key points and findings"])
    if st.button("Generate summary", type="primary"):
        with st.spinner("Generating your source-based summary..."):
            try:
                result = generate_from_sources("Summarize the uploaded material.", nb, f"Create a {length.lower()}. Include key concepts, important details, and source citations where possible.")
                st.session_state.generated.setdefault(current_id(), {})["summary"] = result
            except Exception as exc:
                st.error(api_error_message(exc))
    result = st.session_state.generated.setdefault(current_id(), {}).get("summary")
    if result:
        st.markdown(result)
        export_controls("Summary", result, f"studymind_summary_{current_id()}")


# ----------------------------- Study guides -----------------------------
elif page == "Study Guides":
    st.subheader("📘 Study Guide Generator")
    focus = st.text_input("Optional focus area", placeholder="e.g. focus on chapter 3 or exam revision")
    if st.button("Create study guide", type="primary"):
        with st.spinner("Building your study guide..."):
            try:
                result = generate_from_sources("Create a comprehensive study guide.", nb, f"Include learning objectives, main concepts, definitions, key takeaways, revision notes, and important topics. Focus: {focus or 'all uploaded material'}.")
                st.session_state.generated.setdefault(current_id(), {})["guide"] = result
            except Exception as exc:
                st.error(api_error_message(exc))
    result = st.session_state.generated.setdefault(current_id(), {}).get("guide")
    if result:
        st.markdown(result)
        export_controls("Study guide", result, f"studymind_guide_{current_id()}")


# ----------------------------- Quiz -----------------------------
elif page == "Quiz Generator":
    st.subheader("🎯 Quiz Generator")
    c1, c2 = st.columns(2)
    with c1:
        count = st.slider("Number of questions", 3, 15, 5)
    with c2:
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    if st.button("Generate quiz", type="primary"):
        with st.spinner("Creating quiz questions from your sources..."):
            try:
                prompt = f"""Create exactly {count} {difficulty.lower()}-difficulty quiz questions from the provided sources.
Return valid JSON only, as an array of objects. Each object must have:
"type" ("mcq" or "true_false" or "short"),
"question", "options" (array; use [] for short answer),
"answer" (exact option text for MCQ, True/False for true_false, concise answer for short),
"explanation".
Do not include markdown fences. Do not use facts absent from the sources."""
                raw = generate_from_sources("Generate a quiz.", nb, prompt)
                cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
                data = json.loads(cleaned)
                st.session_state.generated.setdefault(current_id(), {})["quiz"] = data
                st.session_state.generated[current_id()]["quiz_answers"] = {}
                st.session_state.generated[current_id()]["quiz_submitted"] = False
            except Exception as exc:
                st.error(f"Could not create a valid quiz. Try again. Details: {exc}")
    quiz = st.session_state.generated.setdefault(current_id(), {}).get("quiz")
    if quiz:
        answers = st.session_state.generated[current_id()].setdefault("quiz_answers", {})
        for i, item in enumerate(quiz):
            st.markdown(f"**Question {i+1}. {item.get('question', '')}**")
            kind = item.get("type", "mcq")
            if kind == "mcq" and item.get("options"):
                answers[str(i)] = st.radio("Choose an answer", item["options"], key=f"quiz_{current_id()}_{i}", label_visibility="collapsed")
            elif kind == "true_false":
                answers[str(i)] = st.radio("Choose an answer", ["True", "False"], key=f"quiz_{current_id()}_{i}", label_visibility="collapsed")
            else:
                answers[str(i)] = st.text_input("Your answer", key=f"quiz_{current_id()}_{i}")
            st.divider()
        if st.button("Submit quiz"):
            st.session_state.generated[current_id()]["quiz_submitted"] = True
            st.rerun()
        if st.session_state.generated[current_id()].get("quiz_submitted"):
            score = 0
            for i, item in enumerate(quiz):
                correct = str(item.get("answer", "")).strip().lower()
                given = str(answers.get(str(i), "")).strip().lower()
                is_correct = given == correct
                score += int(is_correct)
                st.markdown(f"**Question {i+1}: {'✅ Correct' if is_correct else '❌ Incorrect'}**")
                st.write(f"Correct answer: {item.get('answer', '')}")
                st.caption(item.get("explanation", ""))
            st.success(f"Your score: {score}/{len(quiz)} ({score / max(len(quiz), 1) * 100:.0f}%)")


# ----------------------------- Flashcards -----------------------------
elif page == "Flashcards":
    st.subheader("🗂️ Flashcard Generator")
    count = st.slider("Number of flashcards", 5, 20, 10)
    if st.button("Generate flashcards", type="primary"):
        with st.spinner("Creating flashcards..."):
            try:
                prompt = f"""Create exactly {count} concise study flashcards from the sources.
Return valid JSON only: an array of objects with "front" and "back" string fields.
No markdown fences. Keep answers clear and source-grounded."""
                raw = generate_from_sources("Create revision flashcards.", nb, prompt)
                cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
                cards = json.loads(cleaned)
                st.session_state.generated.setdefault(current_id(), {})["cards"] = cards
                st.session_state.flashcard_index = 0
                st.session_state.flashcard_reveal = False
            except Exception as exc:
                st.error(f"Could not create flashcards. Try again. Details: {exc}")
    cards = st.session_state.generated.setdefault(current_id(), {}).get("cards", [])
    if cards:
        index = min(st.session_state.flashcard_index, len(cards)-1)
        card = cards[index]
        st.caption(f"Card {index+1} of {len(cards)}")
        with st.container(border=True):
            st.markdown("### " + ("Answer" if st.session_state.flashcard_reveal else "Question"))
            st.markdown(f"## {card.get('back' if st.session_state.flashcard_reveal else 'front', '')}")
        c1, c2, c3 = st.columns(3)
        if c1.button("← Previous", disabled=index == 0):
            st.session_state.flashcard_index -= 1
            st.session_state.flashcard_reveal = False
            st.rerun()
        if c2.button("Flip card"):
            st.session_state.flashcard_reveal = not st.session_state.flashcard_reveal
            st.rerun()
        if c3.button("Next →", disabled=index >= len(cards)-1):
            st.session_state.flashcard_index += 1
            st.session_state.flashcard_reveal = False
            st.rerun()
        export_text = "\n\n".join(f"Q: {c.get('front','')}\nA: {c.get('back','')}" for c in cards)
        export_controls("Flashcards", export_text, f"studymind_flashcards_{current_id()}")


# ----------------------------- FAQs -----------------------------
elif page == "FAQ Generator":
    st.subheader("❓ Frequently Asked Questions")
    count = st.slider("Number of FAQs", 5, 20, 10)
    if st.button("Generate FAQs", type="primary"):
        with st.spinner("Generating FAQs from your sources..."):
            try:
                result = generate_from_sources("Generate frequently asked questions and answers.", nb, f"Create {count} useful question-and-answer pairs. Group related questions and cite sources where possible.")
                st.session_state.generated.setdefault(current_id(), {})["faq"] = result
            except Exception as exc:
                st.error(api_error_message(exc))
    result = st.session_state.generated.setdefault(current_id(), {}).get("faq")
    if result:
        st.markdown(result)
        export_controls("FAQs", result, f"studymind_faq_{current_id()}")


# ----------------------------- Audio overview -----------------------------
elif page == "Audio Overview":
    st.subheader("🎧 Audio Overview")
    st.write("Generate a spoken overview of your uploaded sources. This uses text-to-speech; it is not a multi-speaker NotebookLM-style podcast.")
    if st.button("Generate audio overview", type="primary"):
        with st.spinner("Writing overview and creating audio..."):
            try:
                overview = generate_from_sources("Create a clear spoken overview of the uploaded sources.", nb, "Write a natural 2–4 minute narration. Avoid markdown tables and include only source-supported information.")
                from gtts import gTTS
                audio_buffer = io.BytesIO()
                gTTS(overview, lang="en").write_to_fp(audio_buffer)
                audio_buffer.seek(0)
                st.session_state.generated.setdefault(current_id(), {})["audio_text"] = overview
                st.session_state.generated[current_id()]["audio_bytes"] = audio_buffer.getvalue()
            except Exception as exc:
                st.error(f"Audio could not be created. Check internet access and try again. Details: {exc}")
    audio = st.session_state.generated.setdefault(current_id(), {}).get("audio_bytes")
    if audio:
        st.markdown("**Your generated overview**")
        st.audio(audio, format="audio/mp3")
        st.download_button("Download audio (MP3)", audio, "studymind_audio_overview.mp3", "audio/mpeg")
        st.markdown(st.session_state.generated[current_id()].get("audio_text", ""))


# ----------------------------- Settings -----------------------------
elif page == "Settings":
    st.subheader("⚙️ Settings")
    st.markdown("### Model configuration")
    st.write(f"**Text model:** `{GEMINI_MODEL}`")
    st.write(f"**Embedding model:** `{EMBEDDING_MODEL}`")
    st.caption("To change models, edit the constants near the top of app.py and redeploy.")
    st.markdown("### API connection")
    if get_api_key():
        st.success("A Gemini API key is configured. The key itself is never displayed.")
        if st.button("Test Gemini connection"):
            try:
                with st.spinner("Testing connection..."):
                    test = generate_text("Reply with exactly: Connection successful.")
                st.success(test or "Gemini responded successfully.")
            except Exception as exc:
                st.error(api_error_message(exc))
    else:
        st.error("No API key detected.")
    st.markdown("### Data and privacy")
    st.info("Notebooks, uploaded files, chat history, and generated content are held in Streamlit session memory. They may disappear when the session ends, the app restarts, or the hosting instance sleeps. Export important results and keep original documents.")
    st.markdown("### Limits")
    st.write(f"- Maximum file size: {MAX_FILE_MB} MB per file.")
    st.write("- Scanned/image-only PDFs are not OCR-processed.")
    st.write("- YouTube transcript access depends on video caption availability and YouTubeTranscriptApi compatibility.")
    st.write("- Audio uses Google Text-to-Speech (gTTS) and requires network access.")
    st.write("- API usage may be subject to Google AI Studio quotas and model availability.")
