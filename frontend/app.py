import streamlit as st
import requests
import os
import tempfile
from datetime import datetime
import json

st.set_page_config(
    page_title="Meeting Notes Extractor",
    page_icon="🎙️",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem !important;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .action-item {
        background-color: #e8f4fd;
        border-left: 4px solid #1f77b4;
        padding: 0.5rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0.25rem;
    }
    .summary-box {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 0.5rem;
        padding: 1rem;
        text-align: center;
        margin: 0.5rem;
    }
    .ai-badge {
        background-color: #ff6b6b;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
        margin-left: 0.5rem;
    }
    .fallback-badge {
        background-color: #6c757d;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
        margin-left: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🎙️ Meeting Notes and Action Item Extractor</h1>', unsafe_allow_html=True)
st.markdown("Upload a meeting audio file to generate structured notes and actionable items using AI-powered analysis.")

# Get backend URL from environment variable or use default
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8007")

# Sidebar for additional features
with st.sidebar:
    st.header("⚙️ Settings")

    # File type filter
    file_types = st.multiselect(
        "Supported file types",
        options=['wav', 'mp3', 'm4a', 'mp4', 'mpeg', 'flac', 'ogg'],
        default=['wav', 'mp3', 'm4a', 'mp4', 'mpeg']
    )

    # Processing options
    st.subheader("Processing Options")
    enable_ai_processing = st.checkbox("Enable AI-enhanced processing", value=True,
                                       help="Uses Ollama LLM for better summaries and action items")
    show_raw_transcript = st.checkbox("Show raw transcript", value=False)
    show_detailed_actions = st.checkbox("Show detailed action items", value=True)

    # Ollama status
    st.subheader("🤖 AI Status")
    try:
        response = requests.get(f"{BACKEND_URL.replace('/process-meeting', '')}/", timeout=2)
        if response.status_code == 200:
            st.success("Backend connected")
        else:
            st.warning("Backend available but may have issues")
    except:
        st.error("Backend not reachable")

    # Tips section
    st.subheader("💡 Tips for Best Results")
    st.info("""
    - Use high-quality audio recordings
    - Ensure speakers are close to the microphone
    - Minimize background noise
    - Use clear, concise language
    - Mention action items explicitly
    - For best AI results, install Ollama and pull a model:
      ```bash
      curl -fsSL https://ollama.ai/install.sh | sh
      ollama pull mistral
      ```
    """)

    # App info
    st.markdown("---")
    st.caption("Built with FastAPI, Whisper, Ollama, and Streamlit")
    st.caption(f"Backend: {BACKEND_URL}")

# Main content area
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📁 Upload Meeting Audio")
    audio_file = st.file_uploader(
        "Choose an audio file",
        type=file_types,
        help="Select a meeting recording to analyze"
    )

    if audio_file is not None:
        # Display audio player
        st.audio(audio_file, format='audio/wav')

        # File info
        file_size = len(audio_file.getvalue()) / (1024 * 1024)  # MB
        st.caption(f"File: {audio_file.name} ({file_size:.2f} MB)")

        # Process button
        if st.button("🚀 Generate Meeting Notes", use_container_width=True, type="primary"):
            with st.spinner('Processing meeting audio... This may take a few moments.'):
                try:
                    files = {"file": (audio_file.name, audio_file, audio_file.type)}
                    params = {"use_ai": str(enable_ai_processing).lower()}
                    response = requests.post(f"{BACKEND_URL}/process-meeting/", files=files, params=params)

                    if response.status_code == 200:
                        data = response.json()

                        # Store results in session state
                        st.session_state.processed_data = data
                        st.session_state.processed_time = datetime.now()
                        st.session_state.file_name = audio_file.name
                        st.session_state.use_ai = enable_ai_processing

                        st.rerun()

                    else:
                        error_detail = response.json().get('detail', 'Unknown error')
                        st.error(f"❌ Error from server: {error_detail}")

                except requests.exceptions.ConnectionError:
                    st.error("🔌 Could not connect to the backend server. Make sure it's running on port 8007.")
                except Exception as e:
                    st.error(f"❌ An unexpected error occurred: {e}")

with col2:
    if 'processed_data' in st.session_state:
        data = st.session_state.processed_data

        # Success message with metrics
        ai_status = "AI Enhanced" if data.get("used_ollama", False) else "Basic Processing"
        badge_class = "ai-badge" if data.get("used_ollama", False) else "fallback-badge"

        st.markdown(f'<div class="success-box">'
                    f'✅ **Processing Complete!** '
                    f'<span class="{badge_class}">{ai_status}</span>'
                    f'<span style="float: right;">Processed: {st.session_state.processed_time.strftime("%H:%M:%S")}</span>'
                    f'</div>', unsafe_allow_html=True)

        # Metrics row
        col_metrics1, col_metrics2, col_metrics3 = st.columns(3)
        with col_metrics1:
            st.markdown(f'<div class="metric-card">'
                        f'<h3>📝</h3>'
                        f'<b>{data.get("transcript_length", 0)}</b>'
                        f'<br>Characters'
                        f'</div>', unsafe_allow_html=True)
        with col_metrics2:
            action_items_count = len(data.get('detailed_actions', []))
            st.markdown(f'<div class="metric-card">'
                        f'<h3>✅</h3>'
                        f'<b>{action_items_count}</b>'
                        f'<br>Action Items'
                        f'</div>', unsafe_allow_html=True)
        with col_metrics3:
            st.markdown(f'<div class="metric-card">'
                        f'<h3>📁</h3>'
                        f'<b>{st.session_state.file_name}</b>'
                        f'<br>File Name'
                        f'</div>', unsafe_allow_html=True)

        # Meeting Summary with expandable section
        st.subheader("📊 Meeting Summary")
        with st.expander("View Full Summary", expanded=True):
            st.markdown(f'<div class="summary-box">{data["notes"]}</div>', unsafe_allow_html=True)

        # Action Items with better formatting
        st.subheader("✅ Action Items")
        detailed_actions = data.get('detailed_actions', [])

        if detailed_actions:
            for i, action in enumerate(detailed_actions, 1):
                action_text = action.get('action', '')
                responsible = action.get('responsible', '')
                deadline = action.get('deadline', '')
                context = action.get('context', '')

                action_display = f"**#{i} {action_text}**"
                if responsible:
                    action_display += f" 👤 *{responsible}*"
                if deadline:
                    action_display += f" ⏰ *{deadline}*"

                st.markdown(f'<div class="action-item">'
                            f'{action_display}'
                            f'</div>', unsafe_allow_html=True)

                if context and show_detailed_actions:
                    st.caption(f"*Context:* {context}")

            # Export options
            col_export1, col_export2 = st.columns(2)
            with col_export1:
                if st.button("📋 Copy Action Items", use_container_width=True):
                    items_text = "\n".join([
                                               f"{i}. {action.get('action', '')} (Responsible: {action.get('responsible', 'N/A')}, Deadline: {action.get('deadline', 'N/A')})"
                                               for i, action in enumerate(detailed_actions, 1)])
                    st.session_state.copied_text = items_text
                    st.success("Copied to clipboard!")
            with col_export2:
                export_text = f"Meeting Notes - {st.session_state.file_name}\n\n"
                export_text += f"Summary:\n{data['notes']}\n\n"
                export_text += "Action Items:\n"
                export_text += "\n".join([
                                             f"{i}. {action.get('action', '')} (Responsible: {action.get('responsible', 'N/A')}, Deadline: {action.get('deadline', 'N/A')})"
                                             for i, action in enumerate(detailed_actions, 1)])

                st.download_button(
                    label="💾 Export as Text",
                    data=export_text,
                    file_name=f"meeting_notes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
        else:
            st.info("No specific action items were identified in this meeting.")

        # Raw transcript (optional)
        if show_raw_transcript and 'transcript' in data:
            st.subheader("📄 Raw Transcript")
            with st.expander("View Raw Transcript"):
                st.text_area("Transcript", data['transcript'], height=200)

        # Process another file button
        if st.button("🔄 Process Another File", use_container_width=True):
            del st.session_state.processed_data
            st.rerun()

    else:
        # Welcome/instructions panel
        st.info("👆 **Get Started**")
        st.markdown("""
        1. **Upload** a meeting audio file using the panel on the left
        2. **Click** the Generate Meeting Notes button
        3. **Review** the extracted notes and action items

        **Supported formats:** WAV, MP3, M4A, MP4, MPEG, FLAC, OGG

        **For best results:** Install Ollama and pull a model:
        ```bash
        curl -fsSL https://ollama.ai/install.sh | sh
        ollama pull mistral
        ```
        """)

        # Features list
        st.subheader("✨ Features")
        st.markdown("""
        - 🎯 Automatic action item detection with AI
        - 📝 Smart meeting summarization with LLMs
        - 👤 Responsible person identification
        - ⏰ Deadline extraction
        - 📊 Processing metrics and analytics
        - 💾 Export capabilities
        - 🎨 Clean, professional interface
        """)

# Footer
st.markdown("---")
footer_col1, footer_col2 = st.columns([3, 1])
with footer_col1:
    st.caption("Meeting Notes Extractor • AI-powered meeting analysis tool")
with footer_col2:
    st.caption(f"v2.0 • {datetime.now().year}")