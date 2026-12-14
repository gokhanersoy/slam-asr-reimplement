import json
import os
import tempfile
import unittest

import numpy as np
import soundfile as sf

from scripts.prepare_metu import decode_metu_turkish, prepare_metu_manifests, split_speakers


class TestPrepareMetu(unittest.TestCase):
    def test_decode_metu_turkish(self):
        raw = "Cok gUzel bIr gUn yaGmur yaGarken SemsIye aldIm"
        expected = "çok güzel bir gün yağmur yağarken şemsiye aldım"
        # Note: standard lowercase ASCII letters stay intact; uppercase C,G,I,O,S,U map to Turkish chars
        self.assertEqual(
            decode_metu_turkish("Cok gUzel bir gUn yaGmur yaGarken Semsiye aldIm"),
            "çok güzel bir gün yağmur yağarken şemsiye aldım",
        )
        self.assertEqual(decode_metu_turkish("OGrEtmen  Okulda"), "öğrEtmen Okulda".replace("O", "ö"))

    def test_speaker_disjoint_split(self):
        speakers = [f"s{1000 + i}" for i in range(20)]
        tr, va, te = split_speakers(speakers, train_ratio=0.80, val_ratio=0.10, seed=42)
        self.assertEqual(len(tr), 16)
        self.assertEqual(len(va), 2)
        self.assertEqual(len(te), 2)
        self.assertTrue(set(tr).isdisjoint(va))
        self.assertTrue(set(tr).isdisjoint(te))
        self.assertTrue(set(va).isdisjoint(te))
        self.assertEqual(set(tr) | set(va) | set(te), set(speakers))

    def test_prepare_metu_manifests_excludes_corrupted_speakers(self):
        with tempfile.TemporaryDirectory() as tmp:
            speech_root = os.path.join(tmp, "speech-text")
            out_dir = os.path.join(tmp, "manifests")
            sr = 16000
            audio = np.zeros(sr, dtype=np.float32)

            speakers = [f"s{1001 + i}" for i in range(10)] + ["s1054", "s1074"]
            for spk in speakers:
                sdir = os.path.join(speech_root, spk)
                os.makedirs(sdir, exist_ok=True)
                for u in range(2):
                    stem = f"{spk}-00{u}"
                    sf.write(os.path.join(sdir, f"{stem}.wav"), audio, sr)
                    with open(os.path.join(sdir, f"{stem}.txt"), "w", encoding="utf-8") as f:
                        f.write("Cok gUzel bir gUn")

            summary = prepare_metu_manifests(
                speech_root=speech_root,
                output_dir=out_dir,
                train_ratio=0.80,
                val_ratio=0.10,
                seed=42,
                exclude_speakers={"s1054", "s1074"},
            )
            self.assertEqual(summary["num_speakers"]["active"], 10)
            self.assertEqual(summary["excluded_speakers"], ["s1054", "s1074"])
            self.assertEqual(sum(summary["num_utterances"].values()), 20)

            all_speakers_in_manifests = set()
            for split_name in ("train", "val", "test"):
                mpath = os.path.join(out_dir, f"{split_name}.jsonl")
                self.assertTrue(os.path.exists(mpath))
                with open(mpath, encoding="utf-8") as mf:
                    for line in mf:
                        row = json.loads(line)
                        self.assertEqual(row["text"], "çok güzel bir gün")
                        self.assertNotIn(row["speaker"], {"s1054", "s1074"})
                        all_speakers_in_manifests.add(row["speaker"])
            self.assertEqual(len(all_speakers_in_manifests), 10)


if __name__ == "__main__":
    unittest.main()
