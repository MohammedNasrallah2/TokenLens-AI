# Third-party notices

## CASTILLO data and derived results

TokenLens AI uses [CASTILLO](https://huggingface.co/datasets/danfperam/castillo)
by Daniel Perez-Ramirez, Dejan Kostic, and Magnus Boman under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Collection
pins the [sanitized data revision](https://huggingface.co/datasets/danfperam/castillo/tree/92db54f9a0227857b233f903929179e2f40b453e).
TokenLens AI projected and sampled the source, validated the resulting
records, established prompt-disjoint partitions, extracted features, and
computed its own evaluation results and figures. The public source tree
contains derived statistics and figures. Dataset copies, per-record
predictions, and live evaluation records are excluded. Keep this credit,
the source and license links, and the description of changes with derived
materials. The dataset report records collection details.

## Separately obtained artifacts

- **Llama 3.3 tokenizer.** Setup uses two files from the pinned
  [Unsloth mirror](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/tree/99cd0d2c829e92a67c844f9144c2509632e5c87f).
  Review Meta's [Llama 3.3 Community License and acceptable-use terms](https://www.llama.com/llama3_3/license/)
  before obtaining or transferring the files. The mirror does not replace
  the upstream terms. Keep any required notices with separately supplied
  artifacts.
- **Mistral tokenizer.** The pinned
  [Mistral-7B-Instruct-v0.3 repository](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/tree/c170c708c41dac9275d15a8fff4eca08d52bab71)
  publishes its own license and notices under Apache 2.0. Preserve applicable
  notices if redistributing files from that repository.
- **MiniLM.** Historical semantic-feature experiments reference
  [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
  under Apache 2.0. The app's frozen predictor does not need this artifact.

Tokenizer files, third-party weights, and installed dependency packages
are not included. Dependencies are installed separately and retain their
upstream licenses. Provider access is subject to the relevant service's
terms. This notice does not grant a license for TokenLens AI source code.
