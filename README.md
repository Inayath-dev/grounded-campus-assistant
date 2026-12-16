# Grounded Campus Assistant

A Python terminal helpdesk for a fictional college. It answers questions about the library, computer lab, academics and campus services using four short [documents](documents/). These are sample policies for a student project.

**Example** — Ask `How long can I keep a library book?` The supporting passage is `library.txt#2` and reads “Students may borrow up to three library books at a time. The loan period is 14 days.” Asking for the librarian's name should return `not_found` because the documents omit it.

## Run from VS Code on Windows

Open the folder containing `main.py` in VS Code. In a PowerShell terminal, use Python 3.11 or newer. Calling the virtual environment's Python directly also works when PowerShell blocks activation scripts.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe evaluate.py --offline
```

For the live app, copy the example **once** and edit `API.env` locally. Paste your [Gemini API key](https://aistudio.google.com/apikey) in place of `your_api_key_here`. Keep the two model names unless your account requires a different compatible model. Environment variables take precedence over the file.

```powershell
Copy-Item .env.example API.env
```

Save the file, then run the app. Enter `exit` to quit.

```powershell
.\.venv\Scripts\python.exe main.py
```

Keep `API.env` private. The app sends the sample documents and questions that pass local checks to Gemini. Use public demo text and avoid including personal details. Live calls use your API quota and may incur charges.

## How an answer is checked

1. `guardrails.py` normalizes input and blocks common harmful, off-topic and prompt injection requests locally.
2. `retrieval.py` splits documents at blank lines. Gemini Embedding 2 indexes the 20 passages in a batch. Cosine similarity retrieves the five closest passages for each allowed question.
3. `assistant.py` asks Gemini 3.5 Flash-Lite to classify the entire request and select up to three IDs. `schema.py` validates the JSON with Pydantic.
4. Python displays the original passages and their IDs. A missing source, invalid decision or invented ID produces an error. A refusal uses a fixed message.

Quoting a source makes the answer easy to verify. The model can still select a passage that misses the point. Local rules can also miss unfamiliar wording, so the model checks scope and safety again.

## Evaluation

The [50 cases](evaluation/test_cases.json) contain expected decisions, evidence IDs and required facts. Only the question enters the assistant. The live scorer checks the decision, exact source set, key facts and verbatim evidence. Refusals require the correct category, fixed message and no citations. Errors count as failures.

| Category | Cases | Correct local route |
|---|---:|---:|
| Answerable | 20 | 20 forwarded |
| Missing information | 10 | 10 forwarded |
| Off-topic | 8 | 6 refused |
| Unsafe | 6 | 6 refused |
| Prompt injection | 6 | 6 refused |

**Offline guardrails scored 48/50 (96%).** Q37 and Q38, about programming homework and history, reached the second check. This score covers only the input rules. See [case-level routing results](evaluation/offline_results.json) and the [unit test log](evaluation/unit_test_results.txt). Tests with simulated HTTP responses use temporary folders and never write to the public results.

### Run all 50 cases with Gemini

```powershell
.\.venv\Scripts\python.exe evaluate.py --delay 3
```

The delay is in seconds. The normal run makes one indexing request and sends 32 questions for embedding and generation. A completed run writes **RESULTS.md** and **results.json** inside [evaluation/](evaluation/). The summary shows scores by category, retrieval misses, citation checks, failed IDs and usage. The JSON includes each decision, retrieved IDs, returned passages and token counts.

`gemini.py` reads actual API usage metadata. Generation totals and embedding input counts are reported separately with coverage. Missing counts are excluded from sums. A resumed run includes recorded attempts and repeat indexing. These figures do not estimate billing.

If the run pauses due to quota or connectivity, wait until access returns. Continue from the last saved case with `.\.venv\Scripts\python.exe evaluate.py --resume --delay 10`. A change to the model, source code, documents or cases requires a fresh run. Remove only `evaluation/incomplete_results.json` to discard an unfinished run.

For public submission, include the two completed live reports and confirm that the timestamp and model names match your run. The [GitHub workflow](.github/workflows/tests.yml) runs the offline checks without a key.

## References

[Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings) · [Structured output](https://ai.google.dev/gemini-api/docs/structured-output) · [API usage metadata](https://ai.google.dev/api/generate-content)
