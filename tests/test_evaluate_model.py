import unittest

from evaluate_model import extract_verilog
from sft_train import format_prompt


class EvaluationHelpersTests(unittest.TestCase):
    def test_extracts_fenced_verilog(self):
        response = "Here is the module:\n```verilog\nmodule x; endmodule\n```"
        self.assertEqual(extract_verilog(response), "module x; endmodule")

    def test_preserves_plain_code(self):
        self.assertEqual(extract_verilog("module x; endmodule"), "module x; endmodule")

    def test_prompt_matches_training_and_inference(self):
        self.assertEqual(
            format_prompt(" Build a counter. "),
            "<instruction>: Build a counter.\n<output>:",
        )


if __name__ == "__main__":
    unittest.main()
