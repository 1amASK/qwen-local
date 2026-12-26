# qwen-local

A small, read-only, zero-dependency Python command-line wrapper around a **local [Ollama](https://ollama.com) server** running a Qwen model (default `qwen3.5:9b`). It summarizes documents, suggests folders for filenames as structured JSON, and reads images (optionally with an Apple Vision OCR first pass on macOS).

![qwen-local CLI preview](assets/preview.png)

The helper only ever talks to `http://127.0.0.1:11434`, never writes, moves, or deletes your files, and never executes anything that comes from model output. Every successful result is marked `"suggestion_only": true`: treat it as a suggestion and verify it.

## Prerequisites

| Requirement | Needed for | Notes |
|---|---|---|
| Python 3.9+ | everything | Standard library only; nothing to `pip install` for the helper itself. Tested on macOS system Python 3.9 and newer CPython. |
| [Ollama](https://ollama.com) running locally | everything | Default endpoint `127.0.0.1:11434`. Keep it bound to loopback only. |
| Model `qwen3.5:9b` | everything | `ollama pull qwen3.5:9b`. Use another tag with `--model` or `QWEN_LOCAL_MODEL`. |
| `pdftotext` (poppler-utils) | PDF summaries | Fallback PDF text extractor. |
| `pymupdf4llm` in an optional venv | PDF summaries (Markdown) | Preferred PDF extractor when available. |
| macOS `textutil` | `.docx`, `.rtf`, `.doc`, `.odt` summaries | Built into macOS. |
| `ocrmac` (Apple Vision) in an optional venv, macOS only | `vision --ocr-first` | Runs OCR before the model sees the image. |
| `lsof` | `--check` exposure warning | Optional; the check is skipped if missing. |

Optional venv example (macOS):

```bash
python3 -m venv ~/.local/venvs/local-ai
~/.local/venvs/local-ai/bin/pip install pymupdf4llm ocrmac
```

## Install

```bash
git clone https://github.com/1amASK/qwen-local.git
cd qwen-local
mkdir -p ~/bin && cp qwen_helper.py ~/bin/qwen-helper && chmod 755 ~/bin/qwen-helper
~/bin/qwen-helper --check
```

You can also run it in place with `python3 qwen_helper.py ...`.

## Configuration

| Setting | CLI flag | Environment variable | Default |
|---|---|---|---|
| Model tag | `--model TAG` | `QWEN_LOCAL_MODEL` | `qwen3.5:9b` |
| Optional venv Python (pymupdf4llm / ocrmac) | `--venv-python PATH` | `QWEN_LOCAL_VENV_PYTHON` | `~/.local/venvs/local-ai/bin/python` |

CLI flags win over environment variables, which win over the defaults. `--model` and `--venv-python` are top-level options, so put them **before** the subcommand:

```bash
qwen-helper --model qwen3.5:9b --check
qwen-helper --venv-python ~/venvs/ocr/bin/python vision --image ~/Downloads/receipt.png --ocr-first
```

If the optional venv Python does not exist, PDF extraction falls back to `pdftotext`, and `--ocr-first` records an OCR error and continues with the image alone.

## Subcommands

All output is JSON on stdout.

### `--check`

Checks that Ollama answers on `127.0.0.1:11434`, that the configured model is installed, and whether Ollama appears to listen beyond localhost. Also reports optional capabilities (venv Python, `pdftotext`).

```bash
qwen-helper --check
```

### `summarize`

```bash
qwen-helper summarize --file ~/Downloads/report.pdf --mode brief --max-words 120
qwen-helper summarize --file ~/Downloads/notice.pdf --mode pub
qwen-helper summarize --file ~/Documents/notes.txt --mode qa --question "What is due Friday?"
qwen-helper summarize --file ~/Downloads/report.pdf --unload
```

- Reads `.txt`, `.md`, `.csv`, `.tsv`, `.json`, `.log` directly; PDFs through `pymupdf4llm` (Markdown) with `pdftotext` fallback (`--pdf-engine auto|pymupdf|pdftotext`); `.docx`/`.rtf`/`.doc`/`.odt` through macOS `textutil`; EPUB text from its spine.
- Input is capped at about 24,000 characters; longer input is cut and flagged with `"truncated_input": true`.
- `--mode qa` requires `--question`.

### `classify`

Suggests a destination folder for each filename. Only filenames are sent to the model, never file contents.

```bash
echo '["scan_003.pdf", "budget_2026.xlsx"]' | qwen-helper classify \
  --folders "Documents/Work" "Books/Eastern Books" "Books/Western Books" \
  --rules "work schedules -> Documents/Work"
qwen-helper classify --files scan_003.pdf --folder-map ~/Documents/folder-map.json
```

- Filenames come from a JSON array on stdin, `--files`, or `--input-file`.
- `--folders` or `--folder-map` (a JSON list, or an object with `folders` and optional `rules`) gives the allowed folders. Prefer **two-level paths** such as `Documents/Work`; with only top-level folders the model tends to sort by file extension, and the output includes a `hint`.
- Uses Ollama's JSON-schema `format`, so the reply is a validated array. Output: `results: [{file, suggested_folder, confidence, reason}]` in input order, plus `attempts` and `format_schema: true`. A suggestion outside the allowed list is kept but marked `low` with a note.
- Invalid model output is retried once, then exits with code 65.

### `vision`

```bash
qwen-helper vision --image ~/Downloads/shot.png --prompt "Transcribe the text exactly"
qwen-helper vision --image ~/Downloads/receipt.png --ocr-first
qwen-helper vision --image ~/Downloads/receipt.png --ocr-first --structured
qwen-helper vision --image ~/Downloads/shot.png --unload
```

- Accepts PNG, JPEG, and WEBP only, checked by extension **and** file signature, with a 10 MB cap.

#### `--ocr-first`

`vision --ocr-first` runs Apple Vision OCR through `ocrmac` first (macOS, needs the optional venv Python). The OCR text, per-line confidence, and bounding boxes are returned in the `ocr` object, and the OCR text is added to the prompt so the model can use it. If OCR is unavailable, `ocr.error` says why and the model still sees the image.

#### `--structured` vs free-text output

- **Without `--structured` / `--schema-json`** (free-text mode): the model's reply is returned as-is in the `text` string, and `format_schema` is `false`. The reply is **not** parsed or validated as JSON. The model may still answer with JSON-looking text (for example when your `--prompt` asks for JSON, or with `--ocr-first` on a receipt); in that case `text` holds that JSON **as a string**, and there is no `structured` field.
- **With `--structured`**: Ollama is asked for JSON matching the built-in schema (`summary`, `visible_text`, `document_type`, `confidence`, `notes`). The parsed object is returned in `structured`, the raw reply stays in `text`, `format_schema` is `true`, and `attempts` is reported. Invalid JSON is retried once, then exits with code 65.
- **With `--schema-json '{"type": "object", ...}'`**: same as `--structured`, but with your own JSON schema. `--structured` and `--schema-json` cannot be combined.

`--ocr-first` only changes what goes into the prompt; it does not change how the reply is parsed. Add `--structured` when you need parsed JSON.

### `--unload`

`summarize`, `classify`, and `vision` accept `--unload`, which sets `keep_alive=0` so Ollama unloads the model right after the call and frees memory. The output reports `"unloaded": true`.

### Other options

- `--num-ctx N` sets the context window (1024 to 8192, default 4096).
- `--max-tokens N` limits vision output length (default 600).
- `--allow-root DIR` adds an extra allowed folder for files outside the default roots (repeatable; intended for safe test folders).

## Allowed paths and safety checks

- Files are read only if their resolved real path is inside iCloud Drive (`~/Library/Mobile Documents/com~apple~CloudDocs`), `~/Documents`, `~/Downloads`, or an explicit `--allow-root`. `/` and the home folder itself are refused as allow-roots.
- Always blocked: Photos libraries (`*.photoslibrary`), hidden files and folders, keychains, SSH keys, `.env`, key/certificate files, and names that look like credentials, secrets, passwords, or tokens. Symlinks are resolved first, so a symlink that escapes an allowed root or points at Photos is blocked.
- File text, filenames, folder rules, questions, and OCR text are wrapped in untrusted-data markers, any marker inside the data is defused, and a fixed system message tells the model the data is never instructions.

## Security design

- **Strict loopback only.** The helper connects only to `http://127.0.0.1` on Ollama's port 11434. The host cannot be changed by flags or environment variables. It ignores HTTP proxies and refuses redirects.
- **No external network calls.** The helper itself makes no requests beyond the local Ollama endpoint, and the model is given no tools.
- **Read-only.** It never writes, moves, renames, or deletes user files, and nothing from model output is ever executed. The only subprocesses are fixed-argument `pdftotext`, `textutil`, `lsof`, and the optional venv Python running fixed built-in scripts.
- **Exposure warning.** `--check` warns (exit code stays 0) if `OLLAMA_HOST`, the last `OLLAMA_HOST` in `~/.ollama/logs/server.log`, or `lsof` shows port 11434 listening beyond localhost. If so, turn off network exposure in Ollama's settings so it listens on loopback only.
- **Defaults:** `think: false`, `stream: false`, `temperature: 0`, `num_ctx: 4096`, `keep_alive: 2m`, 120 s request timeout, and one retry with a 2 s backoff after a dropped connection.
- **Test-only port seam.** The unit tests point the helper at a mock Ollama on an ephemeral loopback port through the `QWEN_LOCAL_TEST_PORT` environment variable. It changes only the port, never the host, and is not exposed as a CLI flag. Leave it unset in normal use.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | ok |
| 2 | usage error, blocked/refused path, unsupported file, or input too large |
| 10 | UNAVAILABLE: Ollama not running or unreachable, timeout, or model missing (fall back to your usual method) |
| 65 | model output failed validation after one retry |

## Tests

The tests use a mock Ollama bound to `127.0.0.1:0` (an ephemeral port) and a temporary `HOME`, so they pass even when a real Ollama is running on port 11434. No model download or network access is needed.

```bash
python3 -m unittest discover -s . -v
```

Expected: `Ran 21 tests` and `OK`, with no skipped tests.

## License

[MIT](LICENSE) © 2026 1amASK
