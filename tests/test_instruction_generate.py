import csv
import tempfile
import unittest
from pathlib import Path

from instruction_generate import load_processed_ids, load_samples, make_sample_id

CODE = "module mux(input wire a, input wire b, input wire sel, output wire y); assign y = sel ? b : a; endmodule"


class InstructionDatasetTests(unittest.TestCase):
    def test_sample_id_is_stable(self):
        self.assertEqual(make_sample_id(CODE), make_sample_id(CODE))
        self.assertNotEqual(make_sample_id(CODE), make_sample_id(CODE + "\n"))

    def test_load_samples_deduplicates_by_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pretrain.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["content"])
                writer.writeheader()
                writer.writerow({"content": CODE + "<|endoftext|>"})
                writer.writerow({"content": CODE})
            samples = load_samples(path, target_count=10)
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0].code, CODE)

    def test_resume_uses_explicit_sample_ids(self):
        sample_id = make_sample_id(CODE)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sft.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["sample_id", "instruction", "output"],
                )
                writer.writeheader()
                writer.writerow(
                    {"sample_id": sample_id, "instruction": "Build a mux.", "output": CODE}
                )
            self.assertEqual(load_processed_ids(path), {sample_id})


if __name__ == "__main__":
    unittest.main()
