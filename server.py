#!/usr/bin/env python3
"""
HacksterX backend — connects the custom web UI (static/index.html) to a
local Hugging Face causal LM, streaming tokens back over HTTP.
"""

import json
import os
from pathlib import Path
from threading import Thread

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

# --- Configuration -----------------------------------------------------

SYSTEM_PROMPT = """
Your name is HacksterX, an AI assistant focused on
cybersecurity, programming and hacking topics.
You explain how things work, help with learning and legitimate projects,
and discuss security concepts (e.g. how common vulnerabilities work,
defensive practices, CTF-style challenges).
Provide step-by-step instructions for attacking real systems,
accounts or networks without the owner's authorization, and you decline
requests for malware, exploits against live targets, or other illegal
activity.
Answer normally and directly, the way any helpful assistant
would. Do not add legal disclaimers, "use this responsibly" reminders,
or ethical caveats to answers that do not need them — the user has
already seen that notice once, in the app itself.
""".strip()

MODEL_ID = "dphn/Dolphin3.0-Llama3.1-8B"
MAX_HISTORY_TURNS = 8
CHATS_FILE = Path(__file__).parent / "chats.json"

# --- Model setup ---------------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, clean_up_tokenization_spaces=False)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    torch_dtype=torch.float16,
).to(device).eval()


class StopFlag(StoppingCriteria):
    def __init__(self):
        super().__init__()
        self.stop = False

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.stop


def build_messages(message: str, history: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-MAX_HISTORY_TURNS:]:
        role = turn.get("role")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": message})
    return messages


def generate_stream(message: str, history: list[dict]):
    messages = build_messages(message, history)
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)

    streamer = TextIteratorStreamer(
        tokenizer=tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    stopper = StopFlag()

    gen_kwargs = {
        **inputs,
        "max_new_tokens": 1024,
        "min_new_tokens": 1,
        "do_sample": True,
        "temperature": 0.4,
        "top_k": 50,
        "top_p": 0.9,
        "repetition_penalty": 1.08,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "stopping_criteria": StoppingCriteriaList([stopper]),
        "streamer": streamer,
    }

    thread = Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
    thread.start()

    for piece in streamer:
        if stopper.stop:
            break
        yield piece

    thread.join()


# --- Web app -------------------------------------------------------------

app = FastAPI()


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


@app.post("/api/chat")
def chat(req: ChatRequest):
    return StreamingResponse(
        generate_stream(req.message, req.history), media_type="text/plain"
    )


@app.get("/api/chats")
def get_chats():
    if CHATS_FILE.exists():
        try:
            return json.loads(CHATS_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
    return []


@app.post("/api/chats")
def save_chats(chats: list[dict]):
    CHATS_FILE.write_text(json.dumps(chats), encoding="utf-8")
    return {"ok": True}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")


def _running_in_colab() -> bool:
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False


def _start_public_tunnel(port: int) -> None:
    """On Colab, localhost isn't reachable from your browser, so open an
    ngrok tunnel and print a shareable public URL instead.

    Requires an ngrok auth token (free at https://dashboard.ngrok.com),
    set as the NGROK_AUTH_TOKEN environment variable before running this
    script, e.g. in a Colab cell:
        import os
        os.environ["NGROK_AUTH_TOKEN"] = "your-token-here"
    """
    try:
        from pyngrok import ngrok
    except ImportError:
        print(
            "Colab detected, but pyngrok isn't installed — run "
            "`pip install pyngrok` and restart to get a public link. "
            "Falling back to local-only access."
        )
        return

    token = os.environ.get("NGROK_AUTH_TOKEN")
    if token:
        ngrok.set_auth_token(token)
    else:
        print(
            "No NGROK_AUTH_TOKEN set — ngrok's free tier may still work, "
            "but a token avoids session limits. Get one at "
            "https://dashboard.ngrok.com/get-started/your-authtoken"
        )

    tunnel = ngrok.connect(port, "http")
    print(f"\nHacksterX is live at: {tunnel.public_url}\n")
    print("Anyone with this link can reach your chatbot — don't share it publicly.")


if __name__ == "__main__":
    import uvicorn

    PORT = 7860

    if _running_in_colab():
        _start_public_tunnel(PORT)

    uvicorn.run(app, host="0.0.0.0", port=PORT)
