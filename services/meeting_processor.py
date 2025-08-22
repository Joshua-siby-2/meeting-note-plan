import openai
import os


def process_meeting_audio(audio_file_path):
    try:
        # 1. Transcribe the audio using Whisper
        with open(audio_file_path, "rb") as audio_file:
            transcription_response = openai.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file
            )
        transcript = transcription_response.text

        # 2. Extract notes and action items using a chat model
        prompt = f"""Please analyze the following meeting transcript and provide:
        1. A comprehensive summary of the meeting.
        2. A clear list of action items with assignees and deadlines if mentioned.

        Format your response exactly as follows:

        MEETING SUMMARY:
        [Your summary here]

        ACTION ITEMS:
        - [Action item 1]
        - [Action item 2]
        - [And so on...]

        Transcript:
        {transcript}
        """

        completion_response = openai.chat.completions.create(
            model="gpt-3.5-turbo",  # or "gpt-4" if available
            messages=[
                {"role": "system",
                 "content": "You are a professional meeting assistant that extracts clear summaries and action items from transcripts."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3  # Lower temperature for more deterministic output
        )

        content = completion_response.choices[0].message.content

        # Parse the response
        if "MEETING SUMMARY:" in content and "ACTION ITEMS:" in content:
            parts = content.split("ACTION ITEMS:")
            notes = parts[0].replace("MEETING SUMMARY:", "").strip()
            action_items = parts[1].strip()
        else:
            # Fallback if the format isn't followed exactly
            notes = content
            action_items = "Could not extract action items in expected format."

        return notes, action_items

    except Exception as e:
        raise Exception(f"Error in processing meeting audio: {str(e)}")