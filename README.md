# HacksterX

An AI chat assistant for cybersecurity, performing attacks and hacking topics. It runs Dolphin3.0-Llama3.1-8B as the base model on your own GPU. Purpose of
this project is to Spread educational content about cyber attacks,How they actually work.

## Features

- Replies stream in as they are generated
- Multiple chats, saved to the server and the browser
- Markdown formatting and code blocks with a copy button
- Regenerate and copy replies
- Layout that works on phones
- 4-bit quantization to reduce GPU memory use
- Ask anything, Answers Anything

## ⚠️ Limitations

HacksterX is currently an early release, so please keep the following in mind:

- **Sample model only:** The model included in this repository is a sample model, meant to demonstrate how HacksterX works. Its answers may be incomplete, inaccurate, or inconsistent.
- **Fine-tuning coming soon:** The model will be fine-tuned very soon to improve the quality and reliability of its responses.
- **Content-specific training coming soon:** It will also be made content-specific very soon, so it can give more focused and relevant answers, especially on coding and cybersecurity topics.

Please verify important information independently, especially anything related to security, before relying on it.

Stay tuned for updates, and feel free to open an issue or contribute. 🚀

## Project structure

```
HacksterX/
├── server.py          # FastAPI backend and model loading
├── static/
│   └── index.html     # Web interface
└── README.md
└──HacksterX.bat
```

## Requirements

- Python 3.10 or newer
- An NVIDIA GPU with CUDA (a Google Colab T4 is a suitable option)
- Internet access and enough disk space for the first model download (several GB)

### Hardware to run locally

The model loads in 4-bit, so it needs much less memory than the full 8B weights.

| Component | Minimum | Notes |
|---|---|---|
| GPU | NVIDIA, 6 GB VRAM | 4-bit quantization keeps the 8B model's weights to roughly 5–6 GB |
| GPU (recommended) | 8–12 GB VRAM | Leaves headroom for longer conversations and faster replies |
| CPU RAM | 16 GB | Used while the model loads and for everyday system overhead |
| Disk | ~20 GB free | Model download, Python packages and model cache |
| OS | Linux, Windows (WSL2) or macOS | `bitsandbytes` 4-bit quantization needs an NVIDIA CUDA GPU, so macOS and CPU-only machines can't use it |

There's no CUDA GPU in the loop, so the model can't run as written on a Mac or CPU-only PC. A cloud GPU (Colab, Runpod, etc.) is the simplest fallback.

## Running locally

### Quick start (Windows)

Download or clone this repo, then double-click **`HacksterX.bat`** in the project folder.

It creates a virtual environment, installs the required packages, starts the server and opens `http://localhost:7860` in your browser. The first run takes a while, since the model and packages both need to download — and the page may need a manual refresh once the model finishes loading, as the browser opens before that completes.

This needs an NVIDIA GPU with CUDA, Python installed and on your `PATH`, and the files kept in the project folder (not moved elsewhere).

### Alternative method (manual setup)

```bash
git clone https://github.com/YOUR-USERNAME/HacksterX.git
cd HacksterX

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install torch transformers accelerate bitsandbytes fastapi uvicorn pydantic
python server.py
```

Then open <http://localhost:7860>. The first start takes a while because the model has to download and load.

Run the command from the project folder, so that the server can find `static/`.

## Running in Google Colab

Running locally needs an NVIDIA GPU, so Colab is the easiest option if your own machine doesn't have one.

1. Go to [colab.research.google.com](https://colab.research.google.com) and create a new notebook.
2. Set a GPU runtime: **Runtime → Change runtime type → T4 GPU** (or better).
3. Upload the project files. In a cell, run:
   ```python
   from google.colab import files
   files.upload()   # select server.py, and index.html inside a static/ folder
   ```
   Or clone the repo instead:
   ```python
   !git clone https://github.com/YOUR-USERNAME/HacksterX.git
   %cd HacksterX
   ```
4. Install the dependencies:
   ```python
   !pip install -q torch transformers accelerate bitsandbytes fastapi uvicorn pydantic pyngrok
   ```
5. Colab blocks direct access to `localhost`, so expose the server with a tunnel. [ngrok](https://ngrok.com) is a simple option (free account, needs an auth token):
   ```python
   from pyngrok import ngrok
   ngrok.set_auth_token("YOUR_NGROK_TOKEN")
   public_url = ngrok.connect(7860)
   print(public_url)
   ```
6. Start the server in the background, then open the printed `public_url` link:
   ```python
   !nohup python server.py &
   ```

Keep the Colab tab open — the session, and the server, stop once it disconnects or sits idle too long. A tunnel link is reachable by anyone who has it, so don't leave it running longer than you need, and don't share it publicly.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/chat` | Send `{"message": "...", "history": []}` and receive a text stream |
| `GET` | `/api/chats` | Read saved chats |
| `POST` | `/api/chats` | Replace saved chats |


## Responsible use

HacksterX is for education and legal work only. Do not use it to access systems or accounts without permission, create malware, commit fraud or harass anyone. Users are responsible for how they use it.

The model can be wrong, so check important information.

## Credits

Built with Llama. The base model is [Dolphin3.0-Llama3.1-8B](https://huggingface.co/dphn/Dolphin3.0-Llama3.1-8B), and its use is subject to the model's license terms, including the Llama 3.1 Community License.
