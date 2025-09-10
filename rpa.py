import os
import argparse
import whisper
import smtplib
import csv
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from textwrap import shorten
from dotenv import load_dotenv

# <-- MODIFIED: Import Google's library
import google.generativeai as genai

load_dotenv("secret.env")

# ---------------------------
# Config (can be overridden by args/env)
# ---------------------------
# <-- MODIFIED: Get the Gemini key instead of OpenAI's
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", 587))
EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_PASS = os.getenv("EMAIL_PASS")

# ---------------------------
# Utilities (Whisper and email functions are unchanged)
# ---------------------------
def transcribe_with_whisper(audio_path: str, model_name: str = "base"):
    """
    Transcribe audio using local whisper model.
    Returns: full transcript (string)
    """
    print(f"[transcribe] loading whisper model '{model_name}' (this may take a while)...")
    model = whisper.load_model(model_name)
    print("[transcribe] transcribing...")
    result = model.transcribe(audio_path, verbose=False)
    transcript = result.get("text", "").strip()
    print(f"[transcribe] done — {len(transcript)} characters transcribed.")
    return transcript

def chunk_text(text: str, max_chars: int = 3000):
    """Naive character-based chunking that tries not to split mid-sentence."""
    sentences = text.split(". ")
    chunks = []
    current = ""
    for s in sentences:
        if len(current) + len(s) + 2 <= max_chars:
            current = (current + ". " + s).strip() if current else s
        else:
            chunks.append(current.strip() + ("" if current.endswith(".") else "."))
            current = s
    if current:
        chunks.append(current.strip() + ("" if current.endswith(".") else "."))
    return chunks

# <-- MODIFIED: This is the new function using the Gemini API
def summarize_transcript_gemini(transcript: str, model: str = "gemini-1.5-flash", max_chunk_chars: int = 3000):
    """
    Summarize transcript using the Gemini API. If transcript is long,
    chunk it, summarize each chunk, then produce a final unified summary.
    Returns final_summary (string).
    """
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY not set in environment.")

    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel(model)

    chunks = chunk_text(transcript, max_chars=max_chunk_chars)
    chunk_summaries = []
    print(f"[summarize] transcript split into {len(chunks)} chunk(s).")

    for i, chunk in enumerate(chunks, start=1):
        prompt = (
            "You are an assistant that converts meeting transcripts into actionable minutes.\n\n"
            "Given the transcript below, produce:\n"
            "1) A short title (1 line)\n"
            "2) A concise summary (3-6 bullet points)\n"
            "3) Key decisions (bullet list)\n"
            "4) Action items (who, what, due date if mentioned) as bullet list\n"
            "5) Any follow-up questions or unclear points\n\n"
            "Transcript:\n\n"
            f"{chunk}\n\n"
            "Return JSON-like plain text with headings, but you can use markdown bullets."
        )

        print(f"[summarize] summarizing chunk {i}/{len(chunks)} with Gemini...")
        try:
            resp = gemini_model.generate_content(prompt)
            chunk_summaries.append(resp.text)
        except Exception as e:
            print(f"  [error] Gemini API call for chunk {i} failed: {e}")
            chunk_summaries.append(f"Error summarizing chunk {i}: {e}")

    # If only one chunk, its summary is the final summary
    if len(chunk_summaries) == 1:
        return chunk_summaries[0]
        
    combined_prompt = (
        "You are an assistant consolidating multiple chunk summaries of a meeting.\n\n"
        "Below are the partial summaries extracted from different transcript chunks.\n"
        "Create a single, tidy meeting minutes document with:\n"
        "- Title (one line)\n"
        "- One-paragraph context (1-2 sentences)\n"
        "- 5 concise bullet points summarizing key discussion points\n"
        "- Decisions (bulleted)\n"
        "- Action items with assignees and due dates if available (distinct bullets)\n"
        "- Short list of open/follow-up questions\n\n"
        "Here are the chunk summaries:\n\n"
    )
    for i, s in enumerate(chunk_summaries, start=1):
        combined_prompt += f"--- CHUNK {i} ---\n{s}\n\n"

    print("[summarize] generating final consolidated minutes with Gemini...")
    try:
        final_resp = gemini_model.generate_content(combined_prompt)
        final_summary = final_resp.text.strip()
    except Exception as e:
        print(f"  [error] Final Gemini API call failed: {e}")
        final_summary = f"Error generating final summary: {e}"
        
    return final_summary

def build_email_body(title: str, summary_text: str, transcript: str = None):
    dt = datetime.now().strftime("%Y-%m-%d %H:%M")
    body = f"Meetings Minutes — {title}\nGenerated: {dt}\n\n{summary_text}\n\n"
    if transcript:
        body += "\n--- Full Transcript (attached below) ---\n"
        body += transcript
    return body

def send_email_smtp(from_email: str, to_emails: list, subject: str, body_text: str,
                    smtp_server: str = SMTP_SERVER, smtp_port: int = SMTP_PORT,
                    username: str = EMAIL_USER, password: str = EMAIL_PASS):
    print(f"[email] connecting to SMTP server {smtp_server}:{smtp_port} ...")
    msg = MIMEMultipart()
    msg["From"] = from_email
    msg["To"] = ", ".join(to_emails)
    msg["Subject"] = subject
    msg.attach(MIMEText(body_text, "plain"))

    with smtplib.SMTP(smtp_server, smtp_port) as server:
        server.ehlo()
        if smtp_port == 587:
            server.starttls()
        server.login(username, password)
        server.send_message(msg)
    print(f"[email] message sent to: {msg['To']}")

# ---------------------------
# Main CLI
# ---------------------------
def main():
    parser = argparse.ArgumentParser(description="Automated Meeting Minutes Generator")
    parser.add_argument("--audio", required=True, help="Path to meeting audio file (mp3/wav/m4a)")
    parser.add_argument("--recipients", help="Comma-separated recipient emails")
    parser.add_argument("--recipients_csv", help="Path to a CSV file with recipient emails (must have an 'Email' header)")
    parser.add_argument("--from_email", required=True, help="From email address")
    parser.add_argument("--subject", default="Meeting Minutes", help="Email subject")
    parser.add_argument("--model", default="base", help="Whisper model name (tiny, base, small, medium, large)")
    # <-- MODIFIED: Changed argument to reflect Gemini model
    parser.add_argument("--gemini_model", default="gemini-1.5-flash", help="Gemini model for summarization")
    parser.add_argument("--save_dir", default="minutes_output", help="Directory to save transcripts and summaries")
    parser.add_argument("--no_email", action="store_true", help="If set, don't send email (just save files)")
    args = parser.parse_args()

    if not args.recipients and not args.recipients_csv:
        parser.error("You must provide recipients using either --recipients or --recipients_csv")

    recipients = []
    if args.recipients:
        recipients.extend([r.strip() for r in args.recipients.split(",") if r.strip()])

    if args.recipients_csv:
        try:
            with open(args.recipients_csv, mode='r', newline='', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    email = row.get('Email') or row.get('email')
                    if email:
                        recipients.append(email.strip())
        except FileNotFoundError:
            print(f"[error] CSV file not found: {args.recipients_csv}")
            return
        except Exception as e:
            print(f"[error] Failed to read CSV file: {e}")
            return

    recipients = sorted(list(set(recipients)))
    if not recipients and not args.no_email:
        print("[error] No valid recipient emails were found.")
        return

    os.makedirs(args.save_dir, exist_ok=True)
    transcript = transcribe_with_whisper(args.audio, model_name=args.model)

    base_name = os.path.splitext(os.path.basename(args.audio))[0]
    transcript_path = os.path.join(args.save_dir, f"{base_name}_transcript.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript)
    print(f"[save] transcript saved to {transcript_path}")

    # <-- MODIFIED: Call the new Gemini function
    try:
        summary = summarize_transcript_gemini(transcript, model=args.gemini_model)
    except Exception as e:
        print("[error] summarization failed:", e)
        summary = "Summarization failed: " + str(e)

    summary_path = os.path.join(args.save_dir, f"{base_name}_minutes.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"[save] meeting minutes saved to {summary_path}")

    title_line = summary.splitlines()[0] if summary.strip() else "Meeting Minutes"
    title_line = shorten(title_line, width=80, placeholder="...")

    email_body = build_email_body(title_line, summary, transcript=None)
    email_path = os.path.join(args.save_dir, f"{base_name}_email.txt")
    with open(email_path, "w", encoding="utf-8") as f:
        f.write(email_body)

    if args.no_email:
        print("[info] --no_email set; email not sent. Files saved.")
        print(f"Files in {args.save_dir}: {transcript_path}, {summary_path}, {email_path}")
        return

    if not EMAIL_USER or not EMAIL_PASS:
        print("[warning] EMAIL_USER or EMAIL_PASS not set in environment; cannot send email.")
        return

    try:
        send_email_smtp(
            from_email=args.from_email,
            to_emails=recipients,
            subject=args.subject,
            body_text=email_body,
        )
    except Exception as e:
        print("[error] failed to send email:", e)
        print("Files were saved locally regardless.")

if __name__ == "__main__":
    main()