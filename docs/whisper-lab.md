[← Bloviate](../README.md) · [Run an eval on your own recordings](../eval/README.md)

# Teaching Whisper to understand my whisper

The first problem with cloning my whisper was that my clone was speaking.

The [acoustic checks](../eval/validate_acoustics.py) found a pitch of roughly 247–410 Hz in the synthetic voice, with 40–68% of frames voiced. That’s a pretty big advantage when the thing you’re trying to transcribe is someone blowing air into a microphone.

So I tested both the original synthesis and an unvoiced version. Here’s what happened with my voice, vocabulary and simulated office. If you want to know how this works at your desk, [record a few clips](../eval/README.md#record-clips) with the mic you actually use.

## What made it into the model

1. **671 utterances.** [Build](../eval/build_whisper_dataset.py) and [expand](../eval/expand_whisper_dataset_v2.py) pair spoken prompts with written targets. The experiment used 621 training items and 50 held-out items drawn from dictionary sentences, dictation history, Obsidian prose and command-line syntax. I wanted “git checkout dash b feat slash whisper eval” to come out as `git checkout -b feat/whisper-eval`.
2. **1,242 training clips.** [Synthesis and augmentation](../eval/synthesize_and_augment.py) used a Gradium clone of my close-mic whisper. Variants included quiet audio, simulated office babble at 10–18 dB signal-to-noise ratio, automatic gain, optional spectral gating and unvoiced audio. A 20th-order linear predictive coding (LPC) vocoder replaced the periodic excitation with noise while retaining the vocal tract’s filtering effect.
3. **5.57 million trainable parameters**, about 0.69% of the model. [The MLX trainer](../eval/train_whisper_lora_mlx.py) added LoRA adapters to the top 12 encoder blocks and all four decoder blocks of `mlx-community/whisper-large-v3-turbo`. I used rank 16, alpha 32 and SpecAugment frequency masking. Cross-attention query and key weights stayed frozen to preserve alignment. The trainer merges the adapters into a local MLX checkpoint.

## The numbers

Word error rate (WER) is lower when transcription is better. **0.140 means 14.0% WER.** These are recorded experiment results on synthetic audio. The personalized checkpoint isn’t bundled with Bloviate.

### Through Bloviate’s transcriber

Compare all four providers on the same 16 clips. Only the local models ran on the full 50. The OpenAI-compatible endpoint in this experiment served Microsoft’s model via OpenRouter.

| Bloviate `Transcriber` Path | 16-Clip Clean WER | 16-Clip 14 dB Noisy WER | Full 50-Clip Clean WER | Full 50-Clip 14 dB Noisy WER | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `whisper` (Stock `whisper-large-v3-turbo`) | 0.100 | 0.090 | 0.109 | 0.140 | 0.42s |
| **`whisper` (Fine-Tuned `whisper-v3-turbo-callum-mlx`)** | **0.041** | **0.058** | **0.052** | **0.071** | **0.26s** |
| `openai` (`microsoft/mai-transcribe-1.5` via OpenRouter) | 0.047 | 0.060 | — | — | 2.03s |
| `deepgram` (`nova-3` prerecorded + 100 keyterms) | 0.057 | 0.121 | — | — | 0.81s |

### Raw model, 50 clips, before dictionary corrections

| Model | Clean | Office No-Gate (14 dB) | Office Gate (14 dB) | Office Hard Noise (10 dB) | Unvoiced LPC (Clean) | Unvoiced LPC (14 dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `whisper-large-v3-turbo` (Stock MLX) | 0.114 | 0.153 | 0.144 | 0.280 | 0.134 | 0.169 |
| `whisper-v3-turbo-callum` (Round 1 LoRA) | 0.090 | 0.101 | 0.107 | 0.222 | 0.095 | 0.117 |
| **`whisper-v3-turbo-callum` (Round 2 LoRA)** | **0.056** | **0.068** | **0.079** | **0.157** | **0.059** | **0.085** |
| **Relative WER change (round 2 vs. stock)** | **-51%** | **-56%** | **-45%** | **-44%** | **-56%** | **-50%** |

### Raw model by category, 14 dB office noise without gating

| Category | Stock WER | Round 1 FT WER | **Round 2 FT WER** | Improvement |
| :--- | :---: | :---: | :---: | :--- |
| **`dictionary_carrier`** (Proper nouns, teammates, tools) | 0.072 | 0.023 | **0.013** | **-82% WER** (23/25 clips 0.00 WER without regexes) |
| **`history_dictation`** (Sentences from dictation history) | 0.089 | 0.048 | **0.042** | **-53% WER** |
| **`obsidian_prose`** (Technical work notes & acronyms) | 0.259 | 0.211 | **0.144** | **-44% WER** |
| **`syntax_dictation`** (Spoken CLI/git commands) | 0.499 | 0.408 | **0.261** | **-48% WER** |

### Round 3 and the dangers of asking me to keep it brief

Clips over 30 seconds accounted for about 68% of my recorded audio time. The training clips lasted 3–11 seconds. I tried 600 packed windows of 2–6 clips each, up to 29 seconds, with timestamp targets half the time.

[The long-form test](../eval/eval_longform.py) joined held-out clips into three roughly 50-second passages. That’s about 400 words total, so treat these as directional results.

| WER | Round 2 | Round 3 |
| :--- | :---: | :---: |
| long-form, clean | 0.110 | 0.082 |
| long-form, LPC-unvoiced | 0.135 | 0.096 |
| long-form, 14 dB office | 0.166 | 0.149 |
| per-clip, clean (50 clips) | 0.050 | 0.059 |

Long passages improved. Short clips regressed. The checkpoint selection metric also applied noise twice. The trainer now starts from clean audio for that metric and leaves packing off by default. To try the revised experiment, add `--packed-windows 600 --timestamp-prob 0.5`. Splitting at silences didn’t help on natural passages.

## Check the microphone first

On my close-talking condenser with a Scarlett 4i4, the raw whisper level (RMS) was about 0.035 against 0.0012 ambient. On AirPods I got 0.0011 against a room floor of 0.0033. A quiet voiced murmur worked better there. Check the `[DictationSummary]` line before spending an afternoon training a model on silence.

## Trying it yourself

These are personal research scripts. From the [source install](../README.md#install), check the dictionary, history and vault paths in both corpus scripts and adapt the example terms to your own vocabulary.

```sh
venv/bin/python eval/build_whisper_dataset.py
venv/bin/python eval/expand_whisper_dataset_v2.py
```

**Stop and read `eval/finetune_data/corpus.json`.** The next step sends text from the corpus to Gradium and can incur charges. Remove anything you don’t want to share, set your own `VOICE_ID` in [the synthesis script](../eval/synthesize_and_augment.py) and supply `GRADIUM_API_KEY` through your environment. Keep the generated data out of Git.

```sh
venv/bin/python eval/synthesize_and_augment.py
venv/bin/python eval/train_whisper_lora_mlx.py --epochs 2 --batch-size 4 --rank 16 --alpha 32 --top-encoder-layers 12
```

In `~/Library/Application Support/Bloviate/config.yaml`, set `transcription.mlx_model` to the exported directory printed by the trainer and put `whisper` first in `transcription.final_pass_provider_priority`. Restart Bloviate and [compare the same recordings](../eval/README.md) with both models.

## Training data capture

You can collect your own accepted dictations and corrections for a future dataset. This is off by default. To opt in, edit the existing section in `config.yaml`.

```yaml
training_capture:
  enabled: true
  max_hours: 20
  correction_hotkey: "<ctrl>+<option>+<cmd>"
  correction_window_min: 30
```

Bloviate saves 16-bit WAVs under `~/Library/Application Support/Bloviate/training_capture/audio/YYYY-MM-DD/`. The adjacent `training_capture/captures.jsonl` index records the device, duration, RMS, provider, transcripts, target app, outcome and IDs. Bloviate prunes the oldest audio when it exceeds the time budget. [Transcription and cleanup settings](../README.md#what-leaves-my-mac) still apply.

To label a correction, edit the pasted text, select the whole corrected passage and press **Control Option ⌘**. Bloviate copies the selection, restores the clipboard and looks for the closest recent capture. The selection must be at least 60% as long as the original and score at least 0.5 similarity. A match goes into `corrections.jsonl`. An exact match confirms a good transcript. If there’s no match the status bar tells you.

Set `enabled: false` to stop capture, or clear `correction_hotkey` to disable just the shortcut.
