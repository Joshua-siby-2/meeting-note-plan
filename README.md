# Meeting Notes and Action Item Extractor

This application transcribes meeting audio and uses an LLM to generate structured notes and a list of action items.

## Project Structure

- `backend`: A FastAPI server that handles audio file uploads and processing.
- `frontend`: A Streamlit web application for user interaction.
- `services`: Contains the core logic for interacting with the Whisper and OpenAI APIs.

## How to Run

**IMPORTANT:** You must have an OpenAI API key set as an environment variable named `OPENAI_API_KEY` for this application to work.

1.  **Install Dependencies:**

    ```bash
    # From the project root
    pip install -r backend/requirements.txt
    pip install -r frontend/requirements.txt
    pip install -r services/requirements.txt
    ```

2.  **Run the Backend Server:**

    ```bash
    # From the project root
    uvicorn backend.main:app --reload
    uvicorn backend.main:app --reload --host 0.0.0.0 --port 8007
    ```

3.  **Run the Frontend Application:**

    Open a new terminal.

    ```bash
    # From the project root
    streamlit run frontend/app.py
    ```

4.  **Use the App:**

    Open your web browser to the URL provided by Streamlit, upload your meeting audio file, and click the button to generate notes.
