# SPDX-License-Identifier: Apache-2.0
"""python3 tests/test_seal_pack.py

Set GLITTER_BIN to a built `glitter` to also check that a sealed pack verifies and installs.
"""

import hashlib
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import seal_pack  # noqa: E402


def write_pack(root: Path, **overrides) -> Path:
    pack = root / "voice-test"
    (pack / "engines").mkdir(parents=True)
    (pack / "model.glit").write_bytes(b"weights")
    (pack / "engines" / "decoder.plan").write_bytes(b"plan")
    (pack / "LICENSE.md").write_text("terms")
    (pack / ".DS_Store").write_text("not part of the pack")
    manifest = {
        "schema": "glitter.sparkle.v1",
        "name": "voice-test",
        "arch": "dummy",
        "version": "1.0.0",
        "weights": "model.glit",
        "assets": {"decoder_plan": "engines/decoder.plan"},
        "license": {"name": "Test License", "file": "LICENSE.md"},
        **overrides,
    }
    (pack / "sparkle.json").write_text(json.dumps(manifest))
    return pack


class SealPack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_lists_every_file_with_its_size_and_checksum(self):
        pack = write_pack(self.root)
        seal_pack.seal(pack)
        manifest = json.loads((pack / "sparkle.json").read_text())
        self.assertEqual(sorted(manifest["files"]), ["LICENSE.md", "engines/decoder.plan", "model.glit"])
        self.assertEqual(
            manifest["files"]["model.glit"],
            {"bytes": 7, "sha256": hashlib.sha256(b"weights").hexdigest()},
        )
        self.assertEqual(manifest["weights"], "model.glit")  # the rest of the manifest is kept
        seal_pack.seal(pack)  # sealing again changes nothing
        self.assertEqual(json.loads((pack / "sparkle.json").read_text()), manifest)

    def test_refuses_a_pack_that_points_outside_itself(self):
        for i, overrides in enumerate((
            {"weights": "../shared/model.glit"},
            {"assets": {"decoder_plan": "/assets/trt_engines/decoder.plan"}},
            {"assets": {"decoder_plan": "engines/missing.plan"}},
        )):
            with self.subTest(overrides=overrides), self.assertRaises(seal_pack.SealError):
                seal_pack.seal(write_pack(self.root / str(i), **overrides))

    def test_refuses_a_pack_without_a_version_or_a_license(self):
        for i, overrides in enumerate(({"version": ""}, {"license": {"name": "Test License"}}, {"license": {"file": "NOPE"}})):
            with self.subTest(overrides=overrides), self.assertRaises(seal_pack.SealError):
                seal_pack.seal(write_pack(self.root / str(i), **overrides))

    def test_refuses_an_empty_file(self):
        pack = write_pack(self.root)
        (pack / "notes.txt").touch()
        with self.assertRaisesRegex(seal_pack.SealError, "notes.txt"):
            seal_pack.seal(pack)

    def test_seals_a_pack_wherever_its_folder_is(self):
        pack = write_pack(self.root / ".cache" / "packs")  # only dot-files inside the pack are left out
        self.assertEqual(sorted(seal_pack.seal(pack)["files"]), ["LICENSE.md", "engines/decoder.plan", "model.glit"])

    def test_refuses_what_an_install_would_refuse_or_should_never_carry(self):
        (self.root / "elsewhere.bin").write_bytes(b"not in the pack")
        for i, (name, make) in enumerate((
            ("link.bin", lambda p: p.symlink_to(self.root / "elsewhere.bin")),  # a file from outside the folder
            ("voice ref.json", lambda p: p.write_text("{}")),  # a name the installer does not take
            ("model.glit.part", lambda p: p.write_bytes(b"half")),  # a download that never finished
        )):
            pack = write_pack(self.root / str(i))
            make(pack / name)
            with self.subTest(name=name), self.assertRaisesRegex(seal_pack.SealError, name):
                seal_pack.seal(pack)

    @unittest.skipUnless(os.environ.get("GLITTER_BIN"), "set GLITTER_BIN to a built glitter")
    def test_a_sealed_pack_verifies_and_installs(self):
        glitter = os.environ["GLITTER_BIN"]
        pack = write_pack(self.root)
        seal_pack.seal(pack)
        subprocess.run([glitter, "verify", str(pack)], check=True, capture_output=True)
        subprocess.run([glitter, "install", str(pack), "--dir", str(self.root / "packs")], check=True, capture_output=True)
        self.assertEqual((self.root / "packs/voice-test/model.glit").read_bytes(), b"weights")
        (pack / "model.glit").write_bytes(b"changed")
        self.assertNotEqual(subprocess.run([glitter, "verify", str(pack)], capture_output=True).returncode, 0)

    @unittest.skipUnless(os.environ.get("GLITTER_BIN"), "set GLITTER_BIN to a built glitter")
    def test_a_file_smaller_than_the_hosts_redirect_notice_still_installs(self):
        # Hugging Face answers every file with a redirect whose own body is about 300 bytes. A pack's
        # smallest files (a NOTICE, a config) are smaller than that.
        pack = write_pack(self.root)
        seal_pack.seal(pack)

        class Host(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=str(pack.parent), **kw)

            def do_GET(self):
                if self.path.startswith("/real/"):
                    self.path = self.path[len("/real") :]
                    return super().do_GET()
                self.send_response(307)
                self.send_header("Location", "/real" + self.path)
                self.send_header("Content-Length", "400")
                self.end_headers()
                self.wfile.write(b"x" * 400)

            def log_message(self, *a):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Host)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/voice-test/"
        done = subprocess.run([os.environ["GLITTER_BIN"], "install", url, "--dir", str(self.root / "packs")], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual((self.root / "packs/voice-test/model.glit").read_bytes(), b"weights")

    @unittest.skipUnless(os.environ.get("GLITTER_BIN"), "set GLITTER_BIN to a built glitter")
    def test_one_command_installs_several_packs(self):
        first, second = write_pack(self.root / "a"), write_pack(self.root / "b", name="video-test")
        second = second.rename(second.parent / "video-test")
        seal_pack.seal(first), seal_pack.seal(second)
        subprocess.run([os.environ["GLITTER_BIN"], "install", str(first), str(second), "--dir", str(self.root / "packs")], check=True, capture_output=True)
        self.assertEqual(sorted(p.name for p in (self.root / "packs").glob("*-test")), ["video-test", "voice-test"])

    @unittest.skipUnless(os.environ.get("GLITTER_BIN"), "set GLITTER_BIN to a built glitter")
    def test_a_part_fetched_file_is_fetched_whole_from_a_host_that_cannot_resume(self):
        pack = write_pack(self.root)
        (pack / "model.glit").write_bytes(b"w" * 200_000)
        seal_pack.seal(pack)

        class Host(http.server.SimpleHTTPRequestHandler):  # like `python3 -m http.server`: no byte ranges
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=str(pack.parent), **kw)

            def log_message(self, *a):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Host)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        dest = self.root / "packs/voice-test"
        dest.mkdir(parents=True)
        (dest / "model.glit.part").write_bytes(b"w" * 50_000)
        url = f"http://127.0.0.1:{server.server_address[1]}/voice-test/"
        done = subprocess.run([os.environ["GLITTER_BIN"], "install", url, "--dir", str(self.root / "packs")], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual((dest / "model.glit").read_bytes(), b"w" * 200_000)


if __name__ == "__main__":
    unittest.main()
