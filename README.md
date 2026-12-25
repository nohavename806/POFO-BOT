# POFO BOT v0.0.3

Experimental causal Transformer language model by POFO, trained from scratch without an external AI API. This is a research/demo project, not a reliable general-purpose assistant.

## Architecture

- Byte-level BPE tokenizer (up to 4096 tokens).
- 9 Transformer layers, 384 hidden dimensions, 6 attention heads.
- 256-token context, tied input/output embeddings.
- 17,642,112 trainable parameters.
- Response-only next-token training on dialogue examples.

## Run locally

```sh
pip install -r requirements.txt
python prepare.py
python train.py
python main.py
```

Type `/exit` to quit or `/reset` to clear chat history. Training creates `pofo.pt` (inference weights), `tokenizer.json` and `checkpoint.pt` (weights, optimizer state and step).

## Continue training in GitHub Actions

1. Open **Actions** and run **Train POFO BOT v0.0.3** for initial training.
2. Find the numeric run ID in the URL of a successful run.
3. Open **Continue POFO BOT v0.0.3**, select **Run workflow**, and enter that ID and the number of additional steps (default: 3000).
4. Check the training and validation loss in the job logs. Download the new `POFO-BOT-v0.0.3` checkpoint artifact for the next run, or `POFO-BOT-model` for inference.

Keep the original tokenizer with its checkpoint. Do not retrain the tokenizer while resuming existing model weights. Expand `dataset.txt` with clean, diverse dialogue examples to improve coverage, and compare held-out validation loss after each training run.
