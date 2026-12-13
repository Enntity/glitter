# SPDX-License-Identifier: Apache-2.0
"""python3 tests/test_overlay_pack.py"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import overlay_pack  # noqa: E402


class OverlayPack(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.published = self.root / "voice-nvfp4"
        self.published.mkdir()
        (self.published / "sparkle.json").write_text(json.dumps({
            "schema": "glitter.sparkle.v1", "name": "voice-nvfp4", "arch": "voice", "version": "1.0.0",
            "weights": "voice.glit", "assets": {"tokenizer": "tokenizer.json"}, "options": {"max_seq_len": 2048},
            "license": {"name": "Test License", "file": "LICENSE.md"}, "files": {"voice.glit": {"bytes": 7, "sha256": "x"}},
        }))  # fmt: skip

    def test_the_avatars_files_are_added_and_the_models_files_stay_in_the_published_pack(self):
        out = overlay_pack.overlay(
            self.published,
            self.root / "mine.sparkle",
            assets={"voice_ref.nova": "/assets/banks/nova_voice_ref.json", "voice_ref.nova:warm": "refs/warm.json"},
            options={"entity": "nova"},
        )
        made = json.loads((self.root / "mine.sparkle" / "sparkle.json").read_text())
        self.assertEqual(out, (self.root / "mine.sparkle" / "sparkle.json").resolve())
        self.assertEqual(made["weights"], "../voice-nvfp4/voice.glit")
        self.assertEqual(made["assets"]["tokenizer"], "../voice-nvfp4/tokenizer.json")
        self.assertEqual(made["assets"]["voice_ref.nova"], "/assets/banks/nova_voice_ref.json")
        self.assertEqual(made["assets"]["voice_ref.nova:warm"], "refs/warm.json")  # beside the new manifest
        self.assertEqual(made["options"], {"max_seq_len": 2048, "entity": "nova"})
        # it is not itself a published pack: nothing to verify, no license of its own to carry
        self.assertNotIn("files", made)
        self.assertNotIn("license", made)
        # the published pack is untouched, so it still verifies
        self.assertIn("files", json.loads((self.published / "sparkle.json").read_text()))

    def test_an_old_private_manifest_supplies_only_what_the_published_pack_lacks(self):
        old = self.root / "old.sparkle"
        old.mkdir()
        (old / "sparkle.json").write_text(json.dumps({
            "name": "voice-nvfp4", "arch": "voice", "weights": "../voice/voice.glit",
            "assets": {"tokenizer": "/somewhere/else/tokenizer.json", "bank.nova": "nova.bank", "voice_refs": "/assets/refs.json"},
            "options": {"entity": "nova", "max_seq_len": 512},
        }))  # fmt: skip
        overlay_pack.overlay(self.published, self.root / "mine.sparkle", like=old)
        made = json.loads((self.root / "mine.sparkle" / "sparkle.json").read_text())
        self.assertEqual(made["assets"]["tokenizer"], "../voice-nvfp4/tokenizer.json")
        self.assertEqual(made["assets"]["bank.nova"], "../old.sparkle/nova.bank")  # still where it was
        self.assertEqual(made["assets"]["voice_refs"], "/assets/refs.json")
        self.assertEqual(made["options"], {"max_seq_len": 2048, "entity": "nova"})  # the model's own settings win

    def test_an_old_manifest_kept_somewhere_else_is_still_pointed_at_correctly(self):
        old = self.root / "archive" / "2025" / "old.sparkle"
        old.mkdir(parents=True)
        # "defaults" is the older word for "options"; the engine reads either.
        (old / "sparkle.json").write_text(json.dumps({"assets": {"bank.nova": "nova.bank"}, "defaults": {"entity": "nova"}}))
        overlay_pack.overlay(self.published, self.root / "mine.sparkle", like=old)
        made = json.loads((self.root / "mine.sparkle" / "sparkle.json").read_text())
        self.assertEqual(made["assets"]["bank.nova"], "../archive/2025/old.sparkle/nova.bank")
        self.assertEqual(made["options"], {"max_seq_len": 2048, "entity": "nova"})

    def test_it_will_not_overwrite_a_published_pack(self):
        with self.assertRaises(SystemExit):
            overlay_pack.overlay(self.published, self.published, assets={"voice_ref.nova": "x.json"})


if __name__ == "__main__":
    unittest.main()
