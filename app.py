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
