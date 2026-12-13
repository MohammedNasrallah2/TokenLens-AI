# TokenLens AI

TokenLens AI forecasts expected LLM output tokens before generation. Use
Forecast offline, optionally generate with Cloudflare Workers Free, and
review measured usage, the separate live pilot, and saved model comparisons
in Analytics.

![TokenLens AI landing page with the orbital logo and Get Started button](assets/landing-preview.png)

## Features

- **Offline forecasts** for pinned Llama 3.3 and Mistral tokenizer profiles.
- **Exploratory intervals** for expected output length and individual completions.
- **Optional Cloudflare generation** with Workers Free confirmation and explicit prompt approval.
- **Analytics** with separate app history, saved pilot diagnostics, and offline model comparisons.

## Architecture

```text
Streamlit Forecast → pinned tokenizer + deterministic prompt features
                   → frozen XGBoost + TF-IDF pipeline → exploratory intervals
                   → optional provider → actual usage + finish evidence → SQLite
Streamlit Analytics ← SQLite history + local pilot aggregate + offline evaluation CSVs
```

The forecast combines a fixed model identity and decoding settings with an
input count from the pinned chat template, prompt text, and deterministic
prompt features. The training target is mean output length across completions.

## Performance and limitations

| Evaluation | Scope | MAE | RMSE | Additional results |
| --- | --- | ---: | ---: | --- |
| Phase 06B CASTILLO development validation | 1,999 validation rows. Frozen model fitted on 83,190 records. | 156.29 tokens | 244.95 tokens | R² 0.4147 |
| Cloudflare FP8 live pilot diagnostics | 10 completions from 5 prompts, all below the cap with unconfirmed finishes. | 242.56 tokens | 283.18 tokens | Median absolute error 251.57 tokens |

The 80% and 90% exploratory intervals covered 8/10 and 10/10 live outputs.
Every pilot completion reported one extra input token and had an unconfirmed
finish. Zero responses qualified for natural-length evaluation. The Phase
06B validation partition informed selection. The live pilot is descriptive,
and independent accuracy and interval coverage remain unvalidated.
[Live diagnostic report](reports/live_diagnostic_report.md)

## Run locally

The release setup was verified on Windows with CPython 3.14.3. Use that
runtime for the frozen predictor because loading the serialized pipeline
depends on compatible library versions. From a fresh checkout, create a
virtual environment and install the pinned app dependencies.

```sh
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in macOS or Linux shells.

```sh
python -m pip install -r requirements-app.txt
```

Use **Get Started** to open Forecast. Use **Home** and **Analytics Dashboard**
to navigate. A source-only checkout includes evaluation summaries and code.
Follow the artifact setup below before making a forecast. Research scripts
and the artifact-dependent test suite use the additional dependencies in
`requirements.txt`. The ten-response live aggregate is optional and is read
locally from `data/processed/cloudflare_phase09_results.json`.
Use [the environment variable reference](.env.example) when configuring
Cloudflare. TokenLens reads the process environment directly. It does not
automatically load `.env` files. Keep real values in your local shell or
deployment secret manager.

### Provision the exact frozen artifacts

1. Obtain `xgboost_tfidf.joblib` from the project maintainer through an
   authenticated, access-controlled artifact share, or copy it from your
   existing trusted TokenLens workspace. Ask for the Phase 06B artifact whose
   SHA-256 is
   `950dac6bcbcc7faeef7c43def91c54875f06f5ff0678a7469c465595dbe016a2`.
   There is currently no public download for this file. The maintainer's
   private review bundle contains the exact model, a size and checksum
   manifest, and the third-party notices. It contains no tokenizers or
   provider credentials. Redistribution clearance is pending. Treat joblib
   artifacts as executable and authenticate the supplier as well as checking
   the digest in the trusted source checkout.
2. From the checkout root in PowerShell, copy that file and verify it
   against the staged metadata. Replace the first path with your trusted
   artifact location. If supplied a ZIP, obtain its expected SHA-256 through
   a trusted channel, verify it with `Get-FileHash -Algorithm SHA256`, and
   extract it into a new directory before running these commands.

```powershell
$artifact = 'C:\trusted-artifacts\xgboost_tfidf.joblib'
$target = 'models/optimized/xgboost_tfidf.joblib'
$expected = (Get-Content models/optimized/metadata.json -Raw | ConvertFrom-Json).models.xgboost_tfidf.sha256
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $artifact).Hash -ine $expected) {
    throw 'Frozen model checksum mismatch.'
}
Copy-Item -LiteralPath $artifact -Destination $target
```

3. Obtain the tokenizer files using one or both commands below after
   reviewing the [third-party terms](THIRD_PARTY_NOTICES.md). They fetch only
   `tokenizer.json` and `tokenizer_config.json` from exact upstream revisions.
   For offline provisioning, copy just those two files from the trusted
   workspace into the specified directory instead. The predictor checks
   both file hashes before loading.

```powershell
# Llama 3.3, data/processed/llama33_tokenizer
python -c "from src.predictor import prepare_tokenizer; prepare_tokenizer(llama=True)"
# Mistral v0.3, data/processed/mistral_v03_tokenizer
python -c "from src.predictor import prepare_tokenizer; prepare_tokenizer()"
```

4. Verify a Llama forecast without credentials, then start Streamlit.
   For Mistral, call `get_predictor()` with no model argument.

```powershell
python -c "from src.predictor import get_predictor, LLAMA_LABEL; f=get_predictor(LLAMA_LABEL).forecast('Explain why the sky is blue.'); print(f.input_tokens, round(f.expected, 2))"
python -m streamlit run app.py
```

The forecast check verifies the digests and calibration pairing before
running the frozen pipeline. An offline deployment can install dependencies
from a trusted wheelhouse for the same Python and platform using
`python -m pip install --no-index --find-links PATH -r requirements-app.txt`.

## Collect and inspect CASTILLO

With the same virtual environment activated and dependencies installed, run:

```sh
python scripts/download_dataset.py --preview
python scripts/download_dataset.py
python scripts/inspect_dataset.py
```

The downloader uses public, revision-pinned, column-projected Parquet reads
from the [CASTILLO dataset](https://huggingface.co/datasets/danfperam/castillo)
under CC BY 4.0. It saves a seeded, stratified 10,000-row sample of the
sanitized training split to `data/raw/castillo_sanitized_train_10000.parquet`.
Inspection reads that file locally and regenerates
[`reports/dataset_report.md`](reports/dataset_report.md). Data files are ignored
by Git.

## Validate and split the training sample

```sh
python scripts/preprocess_data.py
```

The script uses the existing local Parquet and writes the validated records and
seeded train/validation assignments to `data/processed/`. See the
[preprocessing report](reports/preprocessing_report.md) for the feature
allowlist, target, validation checks, and partition sizes. The official
upstream test split is reserved for final evaluation.

## Explore training data and build features

```sh
python scripts/explore_data.py
python scripts/build_features.py
python -m unittest discover -s tests -v
```

The [EDA report](reports/eda_report.md) links to eight training-only figures.
The feature script writes `train_features.parquet` and
`validation_features.parquet` into `data/processed/`. For each row, use
the nested `features` field as model inputs and top-level `output_mean`
as the target. See the [feature report](reports/feature_report.md) for
extraction rules and the live-request interface.

## Train and compare token regressors

With the feature files present and dependencies installed, run:

```sh
python scripts/train_models.py
python -m unittest discover -s tests -v
```

The [training report](reports/training_report.md) links to the validation
metrics and five figures. The script saves six fitted pipelines to
`models/` and records feature types, supported model identifiers, selected
hyperparameters, and dependency versions in `models/metadata.json`.
Load a trusted local pipeline with `joblib.load` and pass a pandas DataFrame
built from the shared `src.features.extract_features` function. Use one of
the model identifiers recorded in the metadata. The validation comparison
only supports a provisional model choice. The official test split stays
reserved for final evaluation.

## Evaluate the frozen model

```sh
python scripts/evaluate_models.py
python -m unittest discover -s tests -v
```

Evaluation reuses the local test sample if present and checks its provenance.
Use `--verify-sampling` to replay the pinned Hugging Face download and compare
the seed-42 result with the saved sample. The script verifies the frozen
Random Forest artifact and removes prompt overlap before scoring all six
existing pipelines. See the [evaluation report](reports/evaluation_report.md)
for test metrics, error analysis, and integration limits.

## Optimize using expanded development data

```sh
python scripts/optimize_models.py
python scripts/optimize_models.py --lightweight
python scripts/optimize_models.py --holdout
python -m unittest discover -s tests -v
```

The first command caches the pinned sanitized training projection, compares
four feature and model combinations, and freezes the development selection
in `models/optimized/metadata.json`. The optional lightweight command adds
one regularized candidate capped at 20,000 rows while retaining those fits.
The holdout command screens previously unused official test prompts only
after development selection. The
[optimization report](reports/optimization_report.md) records the learning
curves, computational cost, and whether a fresh holdout was sufficient.

## Compare advanced text representations

With the cached Phase 06B training projection and dependencies available,
download the pinned public encoder once, then run the experiments locally.

```sh
python -c "from src.semantic_features import prepare_encoder; prepare_encoder()"
python scripts/advanced_optimization.py
python -m unittest discover -s tests -v
```

MiniLM vectors are cached by revision and exact prompt text. Completed
training checkpoints can be reused. The
[advanced optimization report](reports/advanced_optimization_report.md)
compares the new candidates on development validation. It uses no test rows.

## Analyze reliability and prepare independent evaluation

Run `python scripts/analyze_reliability.py` to reproduce the per-LLM and
exploratory interval results in the [reliability report](reports/reliability_report.md).
The script uses the frozen Phase 06B artifact and the existing development rows.

For a future independent run, prepare a JSON contract with `model` (the exact
CASTILLO model label), `checkpoint`, `model_revision`, `tokenizer`,
`tokenizer_revision`, `runtime`, `runtime_version`, `prompt_format`,
`prompt_provenance`, `seed_base`, and `repeat_count` (at least two). Include a
`generation` object with `temp`, `top_k`, `top_p`, `max_new_tokens`, and
`stop_sequences`. Freeze any additional settings that affect generation.
Verify the checkpoint, tokenizer, rendering, and settings against the original
deployment conventions. The projected dataset alone cannot establish this
compatibility.

Provide JSONL with one new `prompt_id`, original `prompt_text`, exact
`formatted_prompt`, and actual tokenizer `input_tokens` per line. The predictor
uses the original prompt text and the measured runtime input token count.
The rendered text is the request to execute. Record the applicable tokenizer
counting rules, including special tokens and chat-template overhead. Keep the
reported count in the same convention for every repetition.

```sh
python scripts/collect_live_evaluation.py prepare --contract contract.json --prompts prompts.jsonl --plan plan.json
```

Supply every earlier independent plan with repeatable `--prior-plan` arguments.
Archive the resulting plan and SHA-256 in a timestamped location before
generation. The script checks historical IDs and original/rendered text with
surrounding whitespace trimmed. Check prompt provenance for semantic
duplicates separately. The script performs no model inference with the LLM,
downloads no weights, and sends no requests.

Only after separate collection approval, an authorized runner can execute the
frozen plan and export one response per prompt and repeat as JSONL. Each line
must record `prompt_id`, one-based `repeat`, `seed` (`seed_base + repeat - 1`),
`plan_sha256` (top-level `sha256`), `contract_sha256`, `formatted_prompt_sha256`,
actual `input_tokens` and `output_tokens`, and `response_text`. Copy digests
from the frozen plan. The runner is responsible for attesting to the actual
runtime, tokenizer, settings, counts, and request bytes. These local digests
check record consistency and do not independently attest runtime execution.
Do not replace failed prompts or change repetitions after examining responses.

```sh
python scripts/collect_live_evaluation.py score --plan plan.json --responses responses.jsonl --results results.json
```

Scoring requires the complete frozen set and reports mean-target and
individual-completion metrics separately. Keep future prompt and response
files in a local data directory excluded from version control.

## Forecast and generate with local Mistral v0.3

The Forecast page uses the frozen model and exploratory Phase 06D intervals.
If needed, fetch only the small pinned tokenizer files and run the offline smoke check.

```sh
python scripts/smoke_test_integration.py --prepare-tokenizer
python scripts/smoke_test_integration.py
```

Generation needs an existing native `llama-server` and a GGUF whose conversion
from the pinned official checkpoint you have verified. With sufficient RAM,
launch the server with the absolute GGUF path, loopback binding, one slot,
and context large enough for the request. A CPU setup can start with the
following command after replacing the path.

```powershell
llama-server -m 'C:\models\your-verified-mistral-v03.gguf' --host 127.0.0.1 --port 8080 --ctx-size 4096 --parallel 1 --n-gpu-layers 0 --threads 4
```

Set `TOKENLENS_LLAMA_CONFIG` to the path of a local JSON manifest containing
`source_model` (`mistralai/Mistral-7B-Instruct-v0.3`), `source_revision`
(`c170c708c41dac9275d15a8fff4eca08d52bab71`), `gguf` (absolute path),
`gguf_sha256`, `quantization`, and `base_url` (`http://127.0.0.1:8080`).
If server authentication is enabled, set `TOKENLENS_LLAMA_API_KEY` in the
process environment. Avoid committing provider manifests and credentials.

Select **Mistral 7B Instruct v0.3**, click **Predict**, and approve local
generation before clicking **Generate Response**. Forecasts and
measurements are stored in `data/processed/tokenlens.sqlite3`. Once the
verified provider is running, `python scripts/smoke_test_integration.py --generate`
explicitly requests a local completion with a 16-token cap.

For an independent pilot, the author-created draft prompt JSONL can be
recreated with `python scripts/smoke_test_integration.py --draft-prompts PATH`.
Review and expand the prompt set before using the Phase 06D freeze-and-score
workflow. See the [integration report](reports/integration_report.md) for
compatibility evidence and runtime limitations.

## Optional Featherless cloud generation

Check that your [Featherless plan](https://featherless.ai/docs/billing) gives
API access to `mistralai/Mistral-7B-Instruct-v0.3`. Create a key in your
Featherless account and enter it in your app's PowerShell 7 session using
masked input. Keep the key out of files, source control, shell history, and
chat. In a hosted environment, inject it with the platform's secret manager.

```powershell
$env:FEATHERLESS_API_KEY = Read-Host 'Featherless API key' -MaskInput
.\.venv\Scripts\python.exe scripts/smoke_test_integration.py --check-cloud
```

`--check-cloud` checks exact-model access and pricing with a metadata GET
when Featherless is selected or the provider variable is unset. It sends no
prompt. With `TOKENLENS_GENERATION_PROVIDER=featherless`, the Forecast page
shows a Featherless usage estimate and keeps generation disabled. The adapter
remains available for integrations that explicitly authorize paid usage.
See the [cloud integration report](reports/cloud_integration_report.md).

## Optional Cloudflare Workers Free generation

1. Sign in to Cloudflare and select the account you want to use. In
   **Compute (Workers) → Workers & Pages**, confirm the account is on
   **Workers Free**. Keep it on Free. The allocation is 10,000 Neurons
   per day, shared across the account's Workers AI usage. If setup asks
   you to upgrade, use offline forecasting instead.
   [Workers AI pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/)
2. Open **Workers AI → Use REST API**. Under **Get Account ID**,
   copy the **Account ID** shown for the selected account.
3. On the same page, select **Create a Workers AI API Token**. Review the
   prefilled **Workers AI Read** and **Workers AI Edit** account permissions
   and scope the token to that Free account. Select **Create API Token**,
   then **Copy API Token**.
   [Workers AI REST setup](https://developers.cloudflare.com/workers-ai/get-started/rest-api/)
4. From the project root in PowerShell 7, prepare the pinned tokenizer once.
   The download contains two tokenizer files and no model weights.

```powershell
.\.venv\Scripts\python.exe -c "from src.predictor import prepare_tokenizer; prepare_tokenizer(llama=True)"
$env:TOKENLENS_GENERATION_PROVIDER = 'cloudflare'
```

5. For live generation only, enter the account ID and token in the same
   shell. Set the confirmation flag after checking that the account is on
   Workers Free. The flag records your confirmation. It cannot verify the
   account's billing tier through the inference token.

```powershell
$env:CLOUDFLARE_ACCOUNT_ID = Read-Host 'Cloudflare Account ID'
$env:CLOUDFLARE_API_TOKEN = Read-Host 'Cloudflare Workers AI API token' -MaskInput
$env:TOKENLENS_CLOUDFLARE_FREE_PLAN = '1'
```

Run `.\.venv\Scripts\python.exe scripts/smoke_test_integration.py --check-cloud`
with `TOKENLENS_GENERATION_PROVIDER=cloudflare` to check the account-scoped
model catalog. This uses a read-only request without sending a prompt.
It verifies catalog access and model listing. Live inference access and
the billing tier require separate verification.

6. Run the app from that shell. **Predict** runs locally even if
   you skip step 5. To generate, review the forecast and output cap, check
   the Cloudflare consent box, and click **Generate Response**.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Keep the token in the process environment or a deployed secret manager.
Close the shell to clear its environment. Unset
`TOKENLENS_CLOUDFLARE_FREE_PLAN` and restart to disable Cloudflare generation
while keeping offline Llama forecasts. Select Mistral in the Model selector
for offline Mistral forecasts. See the [Phase 07D report](reports/cloudflare_integration_report.md)
for tokenization evidence and limits on live comparability.

## Analytics Dashboard

Open **Analytics Dashboard** from Forecast. Total requests count saved
forecasts. Measured tokens sum actual input and output tokens across saved
generations. Average absolute error uses measurements whose input token counts
are comparable and whose natural finish was confirmed. The history includes
confirmed limits, likely cap hits, and unconfirmed stops for review and displays
up to 100 completions. Capped-response MAE is labeled separately.

The six-model comparison uses the saved Phase 06 CASTILLO test results.
The active XGBoost + TF-IDF pipeline's Phase 06B development metrics are
shown separately because they use a different evaluation partition. Live
accuracy and the coverage of exploratory intervals remain unvalidated.

## Phase 09 live evaluation

The five-prompt English pilot freezes the predictor, calibration, prompts,
settings, two repeat seeds per prompt, and scoring criteria before collection.
The outputs contain no provider credentials or response text.

```powershell
$plan = 'data/processed/cloudflare_phase09_plan.json'
$measurements = 'data/processed/cloudflare_phase09_measurements.jsonl'
$results = 'data/processed/cloudflare_phase09_results.json'
.\.venv\Scripts\python.exe scripts/evaluate_cloudflare_live.py prepare --plan $plan
```

The plan is already prepared in this workspace. Reuse it or choose a new path
when preparing a copy. Supply `--prior-plan PATH` for any additional historical
prompt plans at both preparation and collection. Check Workers Free and the
account’s remaining daily allocation. Collect only after authorizing the ten
requests, with the Cloudflare environment variables from the setup above.

```powershell
$remainingNeurons = [int](Read-Host 'Remaining Neurons confirmed in the Cloudflare dashboard')
.\.venv\Scripts\python.exe scripts/evaluate_cloudflare_live.py collect --plan $plan --measurements $measurements --remaining-neurons $remainingNeurons --approve-live
.\.venv\Scripts\python.exe scripts/evaluate_cloudflare_live.py score --plan $plan --measurements $measurements --results $results
```

Collection requires at least 8,500 remaining Neurons as a conservative ceiling,
makes sequential requests, and stops on the first provider error. A partial
file is kept for review. Scoring requires every frozen measurement. Confirmed
natural finishes with matching input counts determine the primary metrics.
The report separates cap hits, unknown stops, and tokenizer mismatches.
See the [Phase 09 report](reports/phase09_report.md).

## Private deployment

1. Use a clean checkout and install `requirements.txt` in a virtual
   environment. Provision standalone tokenizer files, the frozen joblib
   artifact and its metadata, the interval calibration JSON, and the two
   aggregate evaluation CSVs used by Analytics. Use trusted copies of the
   joblib artifact and metadata. Keep raw datasets, evaluation prompts and
   measurements, prior SQLite files, and credentials out of the deployment
   bundle. The UI can initialize a new SQLite database.
2. Run a single app instance as an unprivileged account, with a private
   writable volume for `data/processed/`. Bind Streamlit to loopback behind
   an HTTPS reverse proxy on the same host. Require authentication for all
   app routes and the WebSocket upgrade. Keep Streamlit CORS and XSRF
   protection enabled and avoid request-body logging.
   [Streamlit configuration](https://docs.streamlit.io/develop/api-reference/configuration/config.toml)
3. Inject Cloudflare credentials in the server process from a secret manager.
   Scope the token to the Workers Free account, and leave the Free-plan flag
   unset until the operator has confirmed the tier. Keep the app private.
   Request history is shared across sessions in the same app instance.
4. Smoke-test offline forecasting, Analytics with a fresh database, login
   enforcement, and the read-only Cloudflare catalog check before allowing
   generation. Use a private backup and retention policy for the SQLite file,
   which holds prompt hashes, usage, and prediction measurements.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.headless true
```

## Reliability limits and future calibration

- Local tokenizer counts are the forecasting input. Provider usage and the
  signed difference are recorded separately. The native Cloudflare response
  may omit a usable finish reason. A reported length limit confirms truncation.
  An exact cap hit without a usable finish reason is marked likely truncated.
  Below-cap output without recognized finish evidence stays unconfirmed.
- The pilot’s repeated prompts, broad exploratory intervals, and lack of
  eligible natural finishes limit what its metrics establish. Arabic
  prediction accuracy and live coverage have not been independently validated.
  Keep the dashboard’s pilot aggregate distinct from SQLite app activity.
- Before a larger calibration study, freeze the provider deployment and
  tokenizer protocol, establish token-count parity and finish-status
  observability, and freeze eligibility criteria. Screen new prompts against
  all prior datasets and app/pilot inventories. Sample distinct English
  prompt groups across brevity, fixed-length, and open-ended tasks and
  include different input lengths. Plan initially for at least 100 eligible
  prompt groups per partition and at least two fixed repeats per group.
  Set the final size from the desired coverage precision and anticipated
  eligibility rate. If approved, collect sequentially within the daily
  free allocation, spreading collection across days as needed.
- Split the new prompt groups into calibration and untouched assessment
  partitions before looking at outputs. Keep all repeats together. Use
  calibration residuals for expected-length and individual-completion
  intervals separately, and predefine any subgroup fallback. Report
  assessment coverage with prompt-group uncertainty, interval width, MAE,
  and eligibility counts. Keep capped and unknown outcomes separate.
  Retain exploratory status if too few records qualify. The current ten
  responses are excluded from fitting and independent assessment.

## Publishing to GitHub

Publish source, aggregate reports, and model metadata. Exclude credentials,
provider manifests, raw and processed data, prompt and response logs, SQLite
files and sidecars, tokenizer caches, and fitted artifacts. Use environment
variables or the deployment secret manager for credentials. Before pushing,
inspect `git status --short`, `git diff --cached --name-only`, and the staged
diff. Git ignore rules do not remove already tracked files or secrets from
history. Review repository history before publishing an existing checkout.

The original TokenLens AI source code is licensed under the [MIT License](LICENSE).
The project source and separately supplied model assets have distinct
release decisions. The frozen regressor was trained on the CASTILLO
compilation, whose attribution is preserved in the
[third-party notices](THIRD_PARTY_NOTICES.md). Before redistributing the
fitted file, confirm authority to distribute the project artifact and any
applicable upstream terms for its training inputs and generated outputs.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Artifact-dependent tests require the preserved local datasets, models, and
tokenizers. The test suite uses mocked provider requests.
