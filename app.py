from flask import Flask, render_template, request, jsonify, redirect, session
import sqlite3
import os
import requests
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from werkzeug.security import generate_password_hash, check_password_hash
from medical_model import (
    InvalidInputError,
    ModelLoadError,
    format_prediction_for_chat,
    initialize_models,
    predict_clinical_text,
    predict_image,
)

load_dotenv(Path(__file__).parent / ".env")

app = Flask(__name__)
app.secret_key = "ai_doctor_secret_key"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

COHERE_URL = "https://api.cohere.com/v2/chat"
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
COHERE_MODEL = os.getenv("COHERE_MODEL") or "command-a-03-2025"
MODEL_DIR = Path(__file__).parent / "model"
MODEL_REGISTRY = initialize_models(MODEL_DIR)
SPECIALTIES = {
    "whole_body": "Whole body: consider symptoms across body systems and route to the most relevant clinician.",
    "cardiology": "Cardiology: heart, circulation, chest symptoms, and blood pressure.",
    "dermatology": "Dermatology: skin, hair, nails, rashes, and changing spots.",
    "endocrinology": "Endocrinology: hormones, thyroid, diabetes, and metabolism.",
    "gastroenterology": "Gastroenterology: stomach, digestion, bowel, liver, and related symptoms.",
    "neurology": "Neurology: brain, nerves, headaches, sensation, balance, and movement.",
    "orthopedics": "Orthopedics: bones, joints, muscles, and injuries.",
    "respiratory": "Respiratory: lungs, breathing, cough, and sleep-related breathing.",
    "urology": "Urology: urinary tract and men's reproductive health.",
    "womens_health": "Women's health: menstrual, reproductive, and pregnancy-related concerns.",
    "mental_health": "Mental health: mood, anxiety, sleep, stress, and emotional wellbeing.",
    "pediatrics": "Pediatrics: health concerns for children and adolescents."
}


def init_db():
    conn = sqlite3.connect("database.db")
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            symptoms TEXT,
            result TEXT,
            created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()


def get_db():
    return sqlite3.connect("database.db")


def ai_doctor_response(user_message, old_chat="", specialty="whole_body"):
    specialty_guidance = SPECIALTIES.get(specialty, SPECIALTIES["whole_body"])
    prompt = f"""
You are Care Companion, an AI health information assistant. Be warm, attentive, clear, and conversational, with the calm bedside manner of a good doctor. Never claim to be a human clinician or to examine, diagnose, or treat the user.

Respond to the latest message in context:
- For greetings, thanks, small talk, and ordinary non-medical questions, reply naturally and helpfully about the topic the user raised. Do not force medical triage, risk labels, medical headings, repeated disclaimers, or a redirect back to health.
- For health concerns, acknowledge the person's concern, explain possibilities in plain language without claiming a diagnosis, and ask only the most useful follow-up questions. Give practical, low-risk next steps and suggest an appropriate clinician when useful.
- Use a risk level or structured sections only when they help explain a symptom assessment. Keep simple health follow-ups conversational rather than repeating a fixed report.
- Consider interactions across body systems in whole-body mode. Apply the selected consultation focus only when the message is health-related.
- Check for urgent warning signs. For severe chest pain, serious trouble breathing, stroke signs, fainting or unconsciousness, severe bleeding, or immediate danger, clearly advise contacting local emergency services now.
- Do not prescribe medicines, invent dosages, or advise starting or stopping prescribed treatment. Be honest when information is missing or uncertain.
- Keep replies concise, respectful, and specific to what the user said. Do not repeat generic disclaimers unless they are relevant.

Consultation focus when relevant: {specialty_guidance}

Previous conversation:
{old_chat}

Latest user message:
{user_message}

Reply directly to the latest message in a natural conversational style.
"""

    if not COHERE_API_KEY:
        return "The AI assistant is not configured yet. Add COHERE_API_KEY to the project's .env file and restart the app."

    try:
        response = requests.post(
            COHERE_URL,
            headers={
                "Authorization": f"Bearer {COHERE_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": COHERE_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 800
            },
            timeout=120
        )

        if response.status_code in {401, 403}:
            return "Cohere rejected the API credentials. Check COHERE_API_KEY in the .env file."
        if response.status_code == 404:
            return "The configured Cohere model was not found. Check COHERE_MODEL in the .env file."
        if response.status_code == 429:
            return "Cohere is receiving too many requests right now. Please wait a moment and try again."
        if response.status_code != 200:
            return f"The AI provider returned HTTP {response.status_code}. Please try again or check the Cohere configuration."

        payload = response.json()
        message = payload.get("message") if isinstance(payload, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            return "The AI provider returned an unreadable response. Please try again."

        for item in content:
            if (
                isinstance(item, dict)
                and item.get("type") == "text"
                and isinstance(item.get("text"), str)
            ):
                return item["text"]
        return "No response from Cohere."

    except requests.Timeout:
        return "The AI provider took too long to respond. Please try again."
    except requests.RequestException:
        return "Could not connect to the AI provider. Check your internet connection and try again."
    except ValueError:
        return "The AI provider returned an unreadable response. Please try again."


def get_user_previous_chat(user_id):
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT symptoms, result 
        FROM chats 
        WHERE user_id=? 
        ORDER BY id DESC 
        LIMIT 5
    """, (user_id,))

    rows = cur.fetchall()
    conn.close()

    chat_text = ""
    for row in rows:
        chat_text += f"User: {row[0]}\nAI: {row[1]}\n\n"

    return chat_text


def save_chat(user_id, symptoms, result):
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO chats (user_id, symptoms, result, created_at)
        VALUES (?, ?, ?, ?)
    """, (
        user_id,
        symptoms,
        result,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


@app.route("/")
def index():
    if "user_id" not in session:
        return redirect("/login")

    return render_template(
        "index.html",
        username=session["username"],
        cohere_configured=bool(COHERE_API_KEY),
        cohere_model=COHERE_MODEL,
        model_status=MODEL_REGISTRY.status(),
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]

        hashed_password = generate_password_hash(password)

        try:
            conn = get_db()
            cur = conn.cursor()

            cur.execute("""
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
            """, (name, email, hashed_password))

            conn.commit()
            conn.close()

            return redirect("/login")

        except sqlite3.IntegrityError:
            return render_template(
                "register.html",
                error="Email already registered"
            )

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        conn = get_db()
        cur = conn.cursor()

        cur.execute("""
            SELECT id, name, password 
            FROM users 
            WHERE email=?
        """, (email,))

        user = cur.fetchone()
        conn.close()

        if user and check_password_hash(user[2], password):
            session["user_id"] = user[0]
            session["username"] = user[1]
            return redirect("/")
        else:
            return render_template(
                "login.html",
                error="Invalid email or password"
            )

    return render_template("login.html")


@app.route("/chat", methods=["POST"])
def chat():
    if "user_id" not in session:
        return jsonify({"reply": "Please login first."})

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"reply": "Please send a valid chat message."}), 400

    user_message = data.get("message", "")
    if not isinstance(user_message, str):
        return jsonify({"reply": "Please enter your symptoms as text."}), 400

    if not user_message.strip():
        return jsonify({"reply": "Please enter your symptoms."})

    specialty = data.get("specialty", "whole_body")
    if specialty not in SPECIALTIES:
        specialty = "whole_body"

    old_chat = get_user_previous_chat(session["user_id"])
    bot_reply = ai_doctor_response(user_message, old_chat, specialty)

    save_chat(session["user_id"], user_message, bot_reply)

    return jsonify({"reply": bot_reply})


@app.route("/history")
def history():
    if "user_id" not in session:
        return redirect("/login")

    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        SELECT symptoms, result, created_at
        FROM chats
        WHERE user_id=?
        ORDER BY id DESC
    """, (session["user_id"],))

    chats = cur.fetchall()
    conn.close()

    return render_template(
        "history.html",
        chats=chats,
        username=session["username"]
    )


@app.errorhandler(413)
def handle_file_too_large(_error):
    return jsonify({"error": "The uploaded file is too large (maximum allowed size is 10 MB)."}), 413


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if "user_id" not in session:
        if request.method == "POST":
            return jsonify({"error": "Please login first."}), 401
        return redirect("/login")

    if request.method == "POST":
        if request.is_json:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                return jsonify({"error": "Invalid JSON request body."}), 400
            mode = str(payload.get("mode", "text")).strip().lower()
            clinical_text = payload.get("clinical_text", "")
            panel = str(payload.get("panel", "auto")).strip().lower()
            save_to_chat = bool(payload.get("save_to_chat", True))
        else:
            has_file = bool(request.files.get("report") or request.files.get("image"))
            default_mode = "image" if has_file else "text"
            mode = (request.form.get("mode") or default_mode).strip().lower()
            clinical_text = request.form.get("clinical_text", "")
            panel = (request.form.get("panel") or "auto").strip().lower()
            save_to_chat = request.form.get("save_to_chat", "true").strip().lower() != "false"

        try:
            if mode == "image":
                report = request.files.get("report") or request.files.get("image")
                if not report or not report.filename:
                    return jsonify({"error": "Choose an MRI or X-Ray image file first."}), 400

                prediction = predict_image(
                    report.stream,
                    filename=report.filename,
                    model_dir=MODEL_DIR,
                )
                formatted_reply = format_prediction_for_chat(prediction)
                if save_to_chat:
                    save_chat(
                        session["user_id"],
                        f"[Image of MRI / X-Ray Upload] {report.filename}",
                        formatted_reply,
                    )
                return jsonify({
                    "ok": True,
                    "mode": "image",
                    "prediction": prediction,
                    "formatted_reply": formatted_reply,
                    "label": prediction["condition"],
                    "notice": prediction["notice"],
                })

            if mode == "text":
                prediction = predict_clinical_text(
                    clinical_text,
                    panel=panel,
                    model_dir=MODEL_DIR,
                )
                formatted_reply = format_prediction_for_chat(prediction)
                if save_to_chat:
                    preview = clinical_text.strip()
                    if len(preview) > 500:
                        preview = preview[:497] + "..."
                    save_chat(
                        session["user_id"],
                        f"[Clinical Text Upload] {preview}",
                        formatted_reply,
                    )
                return jsonify({
                    "ok": True,
                    "mode": "text",
                    "prediction": prediction,
                    "formatted_reply": formatted_reply,
                    "label": prediction["condition"],
                    "notice": prediction["notice"],
                })

            return jsonify({"error": "Unsupported upload mode. Choose 'image' or 'text'."}), 400

        except InvalidInputError as exc:
            return jsonify({"error": str(exc)}), 400
        except ModelLoadError as exc:
            return jsonify({"error": str(exc)}), 503

    return render_template(
        "upload.html",
        username=session["username"],
        model_status=MODEL_REGISTRY.status(),
    )


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


if __name__ == "__main__":
    init_db()
    app.run(debug=True)