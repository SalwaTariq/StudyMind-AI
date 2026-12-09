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
