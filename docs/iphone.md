[← Bloviate](../README.md)

# Bloviate on iPhone

Both setups use [the source checkout on your Mac](../README.md#install). Run the commands from its root and keep the checkout and `venv` in place. The login agents use that Python environment, the Mac’s dictionary and its [transcription and cleanup settings](../README.md#what-leaves-my-mac).

| I want to… | Use | Can my Mac be asleep? |
| --- | --- | --- |
| Reply to a text | [Diction keyboard](#dictate-into-iphone-text-fields) | No. The Mac has to answer now. |
| Remember the thing I just thought of on a walk | [Bloviate Note](#iphone-action-button-notes) | Yes. iCloud holds the recording. |

## Dictate into iPhone text fields

[Diction](https://apps.apple.com/us/app/diction-speech-to-text/id6759807364) sends a recording to your Mac when you finish speaking, then inserts the returned text at the cursor. Keyboard requests create no Obsidian notes, Bloviate history entries or training recordings.

1. Sign in to Tailscale on both devices as the same user. On the Mac, run `venv/bin/python mobile/install_keyboard.py`. It installs a login agent and prints a private HTTPS URL. To use a separate config and dictionary, add `--bloviate-home "/path/to/directory"` pointing to a directory with a `config.yaml`.
2. On the phone, open that URL with `/v1/models` appended in Safari. Look for `bloviate`. If your tailnet restricts ports, the phone needs to reach TCP 8443 on the Mac.
3. In Diction, choose **Self-Hosted → Enter Manually**. Paste the original base URL into **Gateway URL**. Leave **API Key** empty. Tailscale authenticates the user. Leave optional Diction Cloud writing tools off to use only Bloviate’s processing.
4. In iOS **Settings → General → Keyboard → Keyboards → Add New Keyboard**, add **Diction**. Tap its entry, enable **Allow Full Access** for the server connection and grant Diction microphone access during setup.
5. Start an unsent draft in Messages. Hold the globe, select **Diction**, tap the mic and speak. Stop to insert the text. Secure and phone-pad fields use the system keyboard. Apps can also disable third-party keyboards.

**Did the Mac hear me?** Open the private URL with `/health` appended and compare `completed_dictations` before and after dictating. The counter resets on restart and contains no speech or text. If Diction falls back to the phone, check the Self-Hosted connection and select **Bloviate** if a model picker appears.

<details>
<summary>Receiver details and removal</summary>

Tailscale Serve proxies tailnet HTTPS on port 8443 to `127.0.0.1:8765`. The receiver accepts a multipart `file` at `/v1/audio/transcriptions`. Keep recordings under 10 minutes and requests under 25 MiB. WebM needs a working `ffmpeg` on the Mac.

To remove the receiver, unload its launch agent and remove `~/Library/LaunchAgents/com.bloviate.iphone-keyboard.plist`. Turn off the port only if it still belongs to Bloviate.

```sh
launchctl bootout "gui/$(id -u)/com.bloviate.iphone-keyboard"
tailscale serve --https=8443 off
```

</details>

## iPhone Action Button notes

**Bloviate Note** records a thought and queues it in **iCloud Drive → Shortcuts → Bloviate Inbox**. When the Mac is awake, signed in and synced, the importer adds a timestamped bullet under **Notes & Thoughts** for the recording date in Pacific time.

This is wired to my Obsidian layout. The vault needs a `daily note template.md` at its root and daily notes like `2026/December/December  01  2026.md`, with two spaces on either side of the day. See [how the importer creates a note](../src/mobile_notes.py) before pointing it at a different layout.

1. Enable iCloud Drive for Shortcuts and Shortcuts sync on both devices.
2. On the Mac, run `venv/bin/python mobile/install.py --vault "/path/to/your/vault"`. Add **Bloviate Note** when Shortcuts opens.
3. On the iPhone, choose **Settings → Action Button → Shortcut → Bloviate Note**. Hold the button to start recording. Tap **Stop** and wait for the queue confirmation.

The login agent checks the inbox every 30 seconds. History, stats, achievements and training capture follow your Bloviate settings. The importer removes the queued recording after delivery and retries temporary failures. If a note doesn’t appear, check **Bloviate Inbox → Needs attention** for clips with no detectable speech and `~/Library/Application Support/Bloviate/mobile/worker.log` for errors.
