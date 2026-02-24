#!/usr/bin/env python3
"""macOS menu bar app: Meeting Recorder & Summariser."""

from __future__ import annotations

import datetime
import os
import subprocess
from pathlib import Path
from typing import Optional

import requests
import rumps


class MeetingApp(rumps.App):
    """Menu bar app that records meetings, transcribes, summarises, and uploads to Google Docs."""

    def __init__(self) -> None:
        super().__init__("Meeting Recorder", title="🎙️")

        # Menu items required by the specification.
        self.menu = ["Start Recording", "Stop Recording", "Open Last Summary"]

        # Resolve all files relative to this script directory.
        self.base_dir = Path(__file__).resolve().parent
        self.audio_file = self.base_dir / "meeting.wav"
        self.transcript_base = self.base_dir / "meeting"
        self.transcript_file = self.base_dir / "meeting.txt"
        self.last_summary_file = self.base_dir / "last_summary_url.txt"
        self.env_file = self.base_dir / ".env"

        # Load optional .env file (without overriding already exported env vars).
        self._load_dotenv_file()

        # Runtime state.
        self.recording_process: Optional[subprocess.Popen[str]] = None
        self.last_summary_url: Optional[str] = self._load_last_summary_url()

        # Configurable dependencies and endpoints.
        self.audio_device = os.getenv("AUDIO_DEVICE", "BlackHole 2ch")
        self.whisper_binary = os.getenv("WHISPER_CPP_BIN", str(self.base_dir / "main"))
        self.whisper_model = os.getenv(
            "WHISPER_MODEL", str(self.base_dir / "models" / "ggml-base.en.bin")
        )

        self.local_ai_base_url = os.getenv("LOCAL_AI_BASE_URL", "http://localhost:11434/v1")
        self.local_ai_model = os.getenv("LOCAL_AI_MODEL", "llama3")
        self.local_ai_timeout_sec = int(os.getenv("LOCAL_AI_TIMEOUT_SEC", "300"))

        self.google_apps_script_url = os.getenv("GOOGLE_APPS_SCRIPT_URL", "")
        self.google_apps_script_secret = os.getenv("GOOGLE_APPS_SCRIPT_SECRET", "")
        self.google_apps_script_timeout_sec = int(os.getenv("GOOGLE_APPS_SCRIPT_TIMEOUT_SEC", "60"))

    def _load_dotenv_file(self) -> None:
        """Load simple KEY=VALUE pairs from .env into process env if missing."""
        if not self.env_file.exists():
            return

        for raw_line in self.env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()

            # Support optional leading "export ".
            if key.startswith("export "):
                key = key[len("export ") :].strip()
            if not key:
                continue

            # Strip matching surrounding quotes.
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]

            os.environ.setdefault(key, value)

    @rumps.clicked("Start Recording")
    def start_recording(self, _: rumps.MenuItem) -> None:
        """Start recording system audio using ffmpeg + BlackHole."""
        if self.recording_process and self.recording_process.poll() is None:
            rumps.notification("Meeting Recorder", "Recording", "Recording is already in progress.")
            return

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "avfoundation",
            "-i",
            f":{self.audio_device}",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(self.audio_file),
        ]

        try:
            self.recording_process = subprocess.Popen(
                ffmpeg_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            rumps.notification("Meeting Recorder", "Recording started", f"Saving to {self.audio_file.name}")
        except Exception as exc:  # pylint: disable=broad-except
            self.recording_process = None
            rumps.notification("Meeting Recorder", "Error", f"Failed to start ffmpeg: {exc}")

    @rumps.clicked("Stop Recording")
    def stop_recording(self, _: rumps.MenuItem) -> None:
        """Stop recording, transcribe, summarize, upload to Google Docs."""
        if not self.recording_process or self.recording_process.poll() is not None:
            rumps.notification("Meeting Recorder", "Not recording", "No active recording process found.")
            return

        try:
            self._stop_ffmpeg_process()
            rumps.notification("Meeting Recorder", "Recording stopped", "Processing audio...")

            transcript = self._transcribe_audio()
            summary = self._summarize_transcript(transcript)
            rumps.notification("Meeting Recorder", "Summary created", "Uploading to Google Docs...")

            doc_title = self._extract_title(summary)
            full_content = self._compose_google_doc_content(summary, transcript)
            doc_url = self._upload_to_google_doc(doc_title, full_content)

            self.last_summary_url = doc_url
            self._save_last_summary_url(doc_url)
            rumps.notification("Meeting Recorder", "Google Doc created", doc_url)
        except Exception as exc:  # pylint: disable=broad-except
            rumps.notification("Meeting Recorder", "Error", str(exc))

    @rumps.clicked("Open Last Summary")
    def open_last_summary(self, _: rumps.MenuItem) -> None:
        """Open the last generated Google Doc URL in the default browser."""
        if not self.last_summary_url:
            self.last_summary_url = self._load_last_summary_url()

        if not self.last_summary_url:
            rumps.notification("Meeting Recorder", "No summary", "No previous summary URL found.")
            return

        try:
            subprocess.Popen(["open", self.last_summary_url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:  # pylint: disable=broad-except
            rumps.notification("Meeting Recorder", "Error", f"Failed to open URL: {exc}")

    def _stop_ffmpeg_process(self) -> None:
        """Gracefully stop ffmpeg recording process."""
        if not self.recording_process:
            return

        self.recording_process.terminate()
        try:
            self.recording_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.recording_process.kill()
            self.recording_process.wait(timeout=5)
        finally:
            self.recording_process = None

    def _transcribe_audio(self) -> str:
        """Run whisper-cpp on recorded audio and return transcript text."""
        if not self.audio_file.exists():
            raise RuntimeError(f"Audio file not found: {self.audio_file}")

        whisper_cmd = [
            self.whisper_binary,
            "-m",
            self.whisper_model,
            "-f",
            str(self.audio_file),
            "-of",
            str(self.transcript_base),
            "-otxt",
        ]

        try:
            result = subprocess.run(
                whisper_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"whisper-cpp binary not found: {self.whisper_binary}") from exc

        if result.returncode != 0:
            stderr = (result.stderr or "").strip()
            raise RuntimeError(f"whisper-cpp failed: {stderr or 'unknown error'}")

        if not self.transcript_file.exists():
            raise RuntimeError(f"Transcript file not generated: {self.transcript_file}")

        transcript = self.transcript_file.read_text(encoding="utf-8").strip()
        if not transcript:
            raise RuntimeError("Transcript is empty.")

        return transcript

    def _summarize_transcript(self, transcript: str) -> str:
        """Call local OpenAI-compatible endpoint and return the structured summary."""
        endpoint = f"{self.local_ai_base_url.rstrip('/')}/chat/completions"

        system_prompt = (
            "You are a meeting analyst. Produce concise but complete structured meeting notes. "
            "Use clear headings and bullet points. Include exactly these sections: "
            "Title, Date, Attendees, Key Decisions, Action Items, Risks/Blockers, "
            "Follow-ups, Commercial Signals, Transcript."
        )

        user_prompt = (
            "Summarize the following meeting transcript into the required structure. "
            "If information is missing, state 'Not specified'.\n\n"
            f"Transcript:\n{transcript}"
        )

        payload = {
            "model": self.local_ai_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
        }

        try:
            response = requests.post(endpoint, json=payload, timeout=self.local_ai_timeout_sec)
        except requests.RequestException as exc:
            raise RuntimeError(f"Local AI endpoint unreachable: {exc}") from exc

        if response.status_code >= 400:
            raise RuntimeError(f"Local AI endpoint error {response.status_code}: {response.text[:300]}")

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Invalid response from local AI endpoint.") from exc

        summary = (content or "").strip()
        if not summary:
            raise RuntimeError("Local AI returned an empty summary.")

        return summary

    def _upload_to_google_doc(self, title: str, content: str) -> str:
        """Upload summary content to Google Apps Script and return created Google Doc URL."""
        if not self.google_apps_script_url:
            raise RuntimeError("GOOGLE_APPS_SCRIPT_URL is not set.")
        if not self.google_apps_script_secret:
            raise RuntimeError("GOOGLE_APPS_SCRIPT_SECRET is not set.")

        payload = {
            "secret": self.google_apps_script_secret,
            "title": title,
            "content": content,
        }

        try:
            response = requests.post(
                self.google_apps_script_url,
                json=payload,
                timeout=self.google_apps_script_timeout_sec,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Google Apps Script call failed: {exc}") from exc

        if response.status_code >= 400:
            raise RuntimeError(f"Google Apps Script error {response.status_code}: {response.text[:300]}")

        doc_url = self._extract_url_from_response(response)
        if not doc_url:
            raise RuntimeError("Google Apps Script response did not include a document URL.")

        return doc_url

    def _extract_url_from_response(self, response: requests.Response) -> Optional[str]:
        """Parse common response shapes and extract URL."""
        try:
            data = response.json()
        except ValueError:
            text = response.text.strip()
            return text if text.startswith("http") else None

        # Accept several common key names for compatibility.
        for key in ("url", "docUrl", "documentUrl", "link"):
            value = data.get(key)
            if isinstance(value, str) and value.startswith("http"):
                return value

        # Sometimes payload may be nested in a data object.
        nested = data.get("data")
        if isinstance(nested, dict):
            for key in ("url", "docUrl", "documentUrl", "link"):
                value = nested.get(key)
                if isinstance(value, str) and value.startswith("http"):
                    return value

        return None

    def _compose_google_doc_content(self, summary: str, transcript: str) -> str:
        """Compose full content sent to Google Apps Script."""
        return f"{summary}\n\n---\n\nRaw Transcript\n\n{transcript}"

    def _extract_title(self, summary: str) -> str:
        """Extract title line from summary; fallback to timestamped default."""
        for line in summary.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("title:"):
                title = stripped.split(":", 1)[1].strip()
                if title:
                    return title

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        return f"Meeting Summary - {timestamp}"

    def _load_last_summary_url(self) -> Optional[str]:
        """Read stored summary URL from disk if present."""
        if not self.last_summary_file.exists():
            return None
        url = self.last_summary_file.read_text(encoding="utf-8").strip()
        return url or None

    def _save_last_summary_url(self, url: str) -> None:
        """Persist summary URL so it can be opened later."""
        self.last_summary_file.write_text(url.strip(), encoding="utf-8")


if __name__ == "__main__":
    # Optional compatibility check for required third-party packages.
    try:
        app = MeetingApp()
        app.run()
    except KeyboardInterrupt:
        pass
