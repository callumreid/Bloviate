"""Build the native iPhone recorder with the system Shortcuts signing tool."""
import plistlib
import subprocess
import tempfile
import uuid
from pathlib import Path


def workflow():
    def action(identifier, **parameters):
        return {
            "WFWorkflowActionIdentifier": "is.workflow.actions." + identifier,
            "WFWorkflowActionParameters": parameters,
        }

    def reference(kind, **fields):
        return {"WFSerializationType": "WFTextTokenAttachment", "Value": {"Type": kind, **fields}}

    audio_id = str(uuid.uuid4()).upper()
    return {
        "WFWorkflowClientVersion": "4000",
        "WFWorkflowMinimumClientVersion": 900,
        "WFWorkflowIcon": {"WFWorkflowIconStartColor": 463140863, "WFWorkflowIconGlyphNumber": 61440},
        "WFWorkflowTypes": [],
        "WFWorkflowInputContentItemClasses": [],
        "WFWorkflowActions": [
            action("recordaudio", UUID=audio_id, WFRecordingStart="Immediately",
                   WFRecordingEnd="On Tap", WFRecordingCompression="Normal"),
            action("documentpicker.save", WFAskWhereToSave=False, WFSaveFileOverwrite=False,
                   WFFileStorageService="iCloud Drive", WFFileDestinationPath="Bloviate Inbox/",
                   WFInput=reference("ActionOutput", OutputUUID=audio_id, OutputName="Recorded Audio")),
            action("notification", WFNotificationActionTitle="Bloviate",
                   WFNotificationActionBody="Recording queued for your daily note.",
                   WFNotificationActionSound=False),
        ],
    }


def sign_recorder(output):
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "Bloviate Note.shortcut"
        source.write_bytes(plistlib.dumps(workflow(), fmt=plistlib.FMT_BINARY))
        subprocess.run(["shortcuts", "sign", "--input", source, "--output", output], check=True)
