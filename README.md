# ![Bloviate](docs/assets/bloviate.svg)

**I built a dictation app called Bloviate. It called itself “Glove Eight.”**

So now it has a dictionary.

Typing hurts, so I dictate most of what I write. I also work in an open office. I’d like to whisper a 900-word prompt to my computer without the guy next to me getting a writing credit.

Bloviate is **push-to-talk dictation for macOS**. Hold <kbd>⌘ Command</kbd> + <kbd>⌥ Option</kbd>, talk, let go. Your words land at the cursor. Enroll your voice and Bloviate checks who’s talking before it pastes.

[Install](#install) · [Whisper mode](#whisper-mode) · [iPhone](#iphone) · [What leaves my Mac?](#what-leaves-my-mac) · [The Whisper experiment](docs/whisper-lab.md)

## A perfectly reasonable smoke test

Open a blank note. Try each of these on its own.

| You say | Your Mac |
| --- | --- |
| “Big dog, do not show the cows the roadmap.” | Types the sentence. |
| “Screen left half.” | Moves the window to the left half of the screen. |
| “Show the cows.” | Sends four ASCII cows across the Bloviate window for 3.6 seconds. |

Commands only fire when they’re the **entire dictation**. The roadmap remains confidential.

## Install

This is a macOS beta. Start with Homebrew and install from source. The current packaged build is missing `training_capture`.

```sh
brew install portaudio python@3.12
git clone https://github.com/callumreid/Bloviate.git
cd Bloviate
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -e .
bloviate --voice-mode talk
```

1. Follow the **Settings** checklist. Give your terminal Microphone, Accessibility and Input Monitoring access. Allow Automation for System Events when prompted.
2. No API keys? Bloviate falls back to local Whisper, which downloads a model on first use. Already have provider keys? [Check where your audio goes](#what-leaves-my-mac).
3. Click into a text field and [try the smoke test](#a-perfectly-reasonable-smoke-test). **Talk** skips voice verification. For longer rants, tap **⌘ Option Shift** once to start and again to stop.

<details>
<summary>See the dashboard, install a launcher or troubleshoot</summary>

In a new terminal, return to the checkout and run `source venv/bin/activate`. Keep the checkout in place.

- `bloviate --install-launcher` creates `~/Applications/Bloviate.app`. Give Bloviate the same permissions if you launch it directly. The wrapper isn’t notarized.
- `bloviate --doctor` checks the setup. `bloviate --list-devices` lists mics. `bloviate --show-paths` finds your config and data.
- **Settings → Insights** shows paste reliability, speaking pace, app usage and streaks. The terminal’s `[DictationSummary]` line includes mic level, voice score, provider, latency and outcome.
- To update a clean checkout on `main`, run `git pull --ff-only` and `python -m pip install -e .` again.
- To run the tests, use `python -m unittest discover -s tests` in the activated environment. [Beta limitations and release plans](PRODUCTION_READINESS.md).

![Bloviate’s usage dashboard above a dictated note in Obsidian](docs/assets/demo-bloviate.jpg)

</details>

## Whisper mode

Quit Bloviate, get close to the mic you’ll actually use, and record the eight prompts at your usual dictation volume.

```sh
bloviate --enroll
bloviate --voice-mode whisper
```

Bloviate follows your Mac’s default input, learns the noise level and keeps a voice profile per mic. SpeechBrain compares each dictation with your profile. A mismatch stops the paste. If it *was* you, use **Paste Last Rejected Dictation** in the menu bar to rescue the transcript.

A true whisper barely registered on my AirPods. A quiet murmur worked better. For actual whispering I use a close mic.

## Glove Eight, we need to talk

I have never once meant “cube cuddle.” I have, regrettably, meant `kubectl` many times.

Edit your dictionary in Settings or in `~/Library/Application Support/Bloviate/personal_dictionary.yaml`. Preferred terms give the model hints. Corrections fix the mistakes you’ve seen enough of.

```yaml
preferred_terms: [Bloviate, kubectl, PyTorch]
corrections:
  - phrase: Bloviate
    variations: ["glove eight"]
    match: whole_word
  - phrase: kubectl
    variations: ["cube cuddle", "cube control"]
    match: whole_word
```

<details>
<summary>Dictionary shortcuts, per-app cleanup and voice commands</summary>

```sh
bloviate --add-term Bloviate --add-term kubectl
bloviate --show-personal-dictionary
bloviate --suggest-terms-from-vault "/path/to/your/vault"
```

The vault command suggests terms for review. It doesn’t add them. Bloviate also imports legacy dictionary files and `learned_terms.txt` on launch.

**Verbatim** is the default. **Tidy** fixes repeats, spacing and punctuation. **Clean prose** also drops fillers. **Coding** skips sentence casing and final punctuation. **Message** can use OpenAI for a shorter rewrite.

Give each app its own mode by editing the existing `post_processing` section of `config.yaml`. For example, `app_modes: {iTerm2: coding, Slack: message}`. To cycle modes with three quick Command taps, enable `ptt.mode_cycle_enabled`.

Hold **Control ⌘** for command mode or tap **Control ⌘ Shift** to toggle it. You can also say these commands on their own during regular dictation.

- `window top right quarter`, `screen left half`, `window larger`, `window full screen`
- `desktop left`, `run command desktop right`
- `open Slack`, `open the app iTerm`, `launch Chrome`

See the [window and desktop vocabulary](src/command_vocabulary.py) for the full list.

</details>

## What leaves my Mac?

**Voice verification controls pasting.** By default the mic keeps a rolling buffer so each dictation can include about 0.4 seconds before the keypress. Deepgram can stream that audio before the voice check finishes. Even a rejected clip can be transcribed and saved in history.

- **Local dictation** uses MLX Whisper on Apple silicon when available, with openai-whisper as a fallback.
- **Cloud dictation** uses Deepgram for live text if configured. The [defaults](src/bloviate_resources/default_config.yaml) try OpenAI, Deepgram, then local Whisper for final text, skipping providers without keys. Add your own keys in **Settings → Models & Providers** (Keychain when available) or use `OPENAI_API_KEY` and `DEEPGRAM_API_KEY`.
- **History** saves text and metadata in `history.sqlite` by default. You can search, export, delete or disable it in Settings. Saving desktop audio for [training](docs/whisper-lab.md#training-data-capture) is opt-in. OpenAI cleanup and optional AI achievement tagging can send text to OpenAI.

<details>
<summary>Keep desktop speech and transcript processing local</summary>

Quit Bloviate. Update these fields in the existing sections of `~/Library/Application Support/Bloviate/config.yaml`, then relaunch. The models still need an initial download.

```yaml
transcription:
  provider: whisper
  final_pass_provider_priority: [whisper]
deepgram:
  streaming: false
post_processing:
  openai_enabled: false
achievements:
  ai_analysis_enabled: false
```

</details>

## iPhone

- **[Dictate into text fields](docs/iphone.md#dictate-into-iphone-text-fields)** with Diction’s self-hosted keyboard over Tailscale. The Mac must be awake and signed in. The text goes back to your cursor.
- **[Send a thought to Obsidian](docs/iphone.md#iphone-action-button-notes)** with the Action Button. The recording waits in iCloud Drive until the Mac can add it to the right daily note. This one expects my vault layout.

## I may have gotten a little carried away

I cloned my whisper, added office noise and fine-tuned Whisper on Apple silicon. On 50 held-out synthetic clips with office noise, the word error rate in Bloviate fell **from 14.0% to 7.1%**. Then I tried to make it better at long rants and made it worse at short ones.

[Read the experiment and the tradeoffs](docs/whisper-lab.md) or [measure it on your own voice](eval/README.md).

There are [534 achievements](src/achievement_catalog.py) in this dictation app. When you unlock 500, you get **This Was Probably Too Robust**.

<details>
<summary>Show the cows</summary>

```text
(__)     (__)     (__)     (__)
(oo)     (oo)     (oo)     (oo)
/--\     /--\     /--\     /--\
```

**Runway Livestock Logistics** is a real achievement. Try `activate terminal cow` next.

Bloviate draws the badges locally and caches them in `achievements/badges` under its data folder. You can reset achievements separately from history.

Five clicks on the Bloviate title unlock the hidden themes. Option-click it to open Bloviate Labs. You can also say `bloviate surprise me`, `activate lounge mode`, `activate after dark` or `activate studio radio`.

</details>

---

[MIT](LICENSE) · [Report a bug](https://github.com/callumreid/Bloviate/issues) · [Default settings](src/bloviate_resources/default_config.yaml)
