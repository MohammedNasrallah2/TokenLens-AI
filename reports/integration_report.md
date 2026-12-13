# Phase 07 · Mistral integration

## Forecast and compatibility

The forecast service verifies the frozen Phase 06B XGBoost + TF-IDF artifact,
feature contract, and Phase 06D calibration digest. Mistral 7B Instruct v0.3
had **113.16 tokens MAE** in development. Live error and interval coverage
remain unvalidated. The app exposes separate 80% and 90% exploratory ranges
for a mean output length and one completion.

The source checkpoint is `mistralai/Mistral-7B-Instruct-v0.3` at commit
`c170c708c41dac9275d15a8fff4eca08d52bab71`. Only two small pinned tokenizer
files were acquired. The single-user-turn template renders
`<s>[INST] {prompt}[/INST]`. Encoding the rendered text without inserting
additional special tokens matched **7,738 of 7,738** stored Mistral input
counts in the cached CASTILLO training projection. The predictor extracts
lexical features from the original prompt and uses the rendered count.
The observed Mistral settings were temperature **1.0**, top-k **50**, and
top-p **1.0**. The application uses this combination and limits formatted
inputs to the observed maximum of **2,502 tokens**.
[Official Mistral model card](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)
· [CASTILLO methods](https://arxiv.org/html/2505.16881v1#S3.SS3)

The local provider sends the same token IDs used for prediction, after
checking them against the server tokenizer. It pins the server's reported
absolute GGUF path, checks the GGUF file hash, and logs the runtime build and
quantization declared by the operator. The GGUF's source revision must be
verified by the operator. Tokenizer agreement and a file digest do not
independently establish the GGUF's derivation.
[llama.cpp server API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## Runtime and hardware

- Intel Core i5-10210U, 8 logical processors.
- 7.84 GiB total RAM and 1.63 GiB available at inspection time.
- Intel UHD Graphics in the Windows display registry. No NVIDIA utility or
  dedicated GPU was detected through the available checks.
- Ollama, llama.cpp CLI/server, and LM Studio CLI were absent from PATH.
  The usual local ports 8080, 11434, and 1234 refused connections in the check.

A CPU llama.cpp server with an exact Mistral v0.3 **Q4_K_M GGUF**, one slot,
and modest context is the practical first option once sufficient memory is
available. This is a hardware-based recommendation. Throughput has not been
benchmarked. The available RAM at inspection is insufficient for a comfortable
local 7B run. Quantization, llama.cpp sampling and token counter semantics,
and the application's 256-token default cap can all differ from CASTILLO's
Transformers runs. The app records the stop reason and highlights cap hits.
[llama.cpp CPU and quantization support](https://github.com/ggml-org/llama.cpp)

## Measurement and verification

The offline smoke forecast produced **456.61 expected output tokens** from
**25 input tokens**. Its 90% expected-length range was **132.71–780.51** and
its 90% individual-response range was **0–1,024.35**. SQLite stored the
forecast. The local provider was unavailable, so there are no real generation
measurements. Transport and SQLite generation paths are covered by fixtures.
All 36 automated tests passed, including the Streamlit forecast and provider
unavailable flow.

On an explicit generation request, the app records the server's evaluated
input count, the number of returned completion token IDs, client-observed
completion latency, stop reason, and local
provider provenance. Each error compares the forecast against one sampled
completion. Percentage error is absolute error divided by actual output
tokens, multiplied by 100. It is undefined at zero output. The database
retains prompt digests and measurements. Prompt and response text stay out of
that database.

## Independent evaluation preparation

The 12 authored draft prompts passed the Phase 06D historical overlap screen
against the cached official training projection, project development data,
and previously evaluated test sample. The screen checks IDs and exact text
with surrounding whitespace trimmed. The draft is a starting set for a pilot.
A larger independent evaluation requires a representative prompt set, review
for near-duplicates, an exact verified deployment, a frozen repeated-response
plan, and approved collection. No live responses or large weights were acquired.
[Draft prompt JSONL](../data/processed/mistral_live_draft.jsonl)
