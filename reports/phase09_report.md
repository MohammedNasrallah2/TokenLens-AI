# Phase 09 — UI verification and live evaluation preparation

## Stored Cloudflare usage

Analytics was opened against the existing database in Streamlit AppTest. It
showed six saved forecasts, two measured completions and 987 actual input and
output tokens combined. The history chart and rows loaded successfully.

| Output cap | Forecast input | Provider input | Forecast output | Actual output | Absolute error | Latency | Stop evidence |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 256 | 50 | 51 | 430.2 | 256 | 174.2 | 4.86 s | Likely cap hit. Provider finish reason unavailable. |
| 1,024 | 50 | 51 | 430.2 | 629 | 198.8 | 10.61 s | Below cap. Natural finish unconfirmed. |

Both records had a +1 input-token difference. The likely-cap-hit rate was
1/2 and the unconfirmed below-cap stop rate was 1/2. Confirmed truncation
could not be established from the historical finish information. Capped-response
MAE against the observed output was 174.2 tokens. The 629-token completion had
31.6% absolute percentage error. Neither completion qualified for natural-length
MAE, RMSE, median absolute error or interval coverage. They are operational
observations, not independent evaluation results.

## Input-token investigation

The raw prompt includes one explicit Llama BOS token and the pinned template.
Local encoding uses `add_special_tokens=False` and has exact count parity on
7,738 CASTILLO Llama rows from the prior compatibility check. A Phase 09
local control using the same template counted 47 tokens with special-token
insertion disabled and 48 with it enabled. The longer sequence began with two
BOS IDs. An extra BOS or another provider accounting difference is plausible.
Cloudflare documents raw mode as bypassing its chat template and the
synchronous response exposes aggregate usage. The token IDs and insertion
behavior for these two requests are unavailable. Local counts and trained
features were kept as-is.
[Cloudflare native model schema](https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/)

The adapter now honors recognized native finish reasons if present. A reported
length limit is confirmed. An exact cap hit without a finish reason is marked
likely capped. A response below the cap without finish evidence is unconfirmed.
SQLite stores these classifications in the existing stop field and Analytics
reads legacy Cloudflare cap hits as inferred. Usage remains provider-reported.

## Independent pilot and deployment

Five new authored English prompts passed overlap screening and were frozen
with two seeds each, fixed decoding, a 1,024-token output cap, cached forecasts,
and both exploratory intervals. Screening checks all locally available training,
validation and previously evaluated test inventories, the saved Mistral draft,
SQLite prompt hashes, and any supplied prior plans. The pilot requires explicit
approval, an operator-confirmed Workers Free account and remaining quota,
and stops on the first provider error without retrying.
[Workers AI pricing and free allocation](https://developers.cloudflare.com/workers-ai/platform/pricing/)

The scorer separates mean-of-repeats from individual completion metrics,
reports MAE, RMSE, median absolute error, empirical 80% and 90% interval
coverage, and includes separate cap, mismatch and unconfirmed-stop diagnostics.
A strict mean-of-repeats score requires all repeats per included prompt to have
matching input counts and confirmed natural stops. If Cloudflare continues to
omit finish data or reports differing input usage, the primary cohort may be
empty. No independent requests were executed in this phase, so no independent
metrics are available.

The app is ready for a private staging deployment with a scoped secret, an
authenticated HTTPS proxy, and a fresh private SQLite volume. Public multi-user
access would require access isolation for analytics and proper quota controls.
No deployment was performed.
[Deployment instructions](../README.md#private-deployment)

All 56 automated tests and Python compilation passed. Tests cover page
navigation, Markdown safety, finish classification, aggregation, evaluation
cohorts, and approval and quota gates. Cloudflare inference was mocked in the
automated suite.
