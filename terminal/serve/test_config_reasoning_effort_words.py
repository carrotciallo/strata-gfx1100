"""The run config's `reasoning_effort`: the words the server accepts at start.

0.2.28 thinking-off report: the check let `"reasoning_effort": "off"` through, clean_shared_defaults then refused it and the server stopped at start with
"config reasoning_effort: none, low, medium, high or xhigh".  Off is `none` in the server's words."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serve.server_parts.http_api import clean_shared_defaults  # noqa: E402

class ConfigReasoningEffort(unittest.TestCase):

    def test_off_is_none_for_every_family(self):
        for kwargs in ({}, {"hy4": True}, {"qwen4": True}, {"ling32": True}):
            for word in ("off", "OFF", " off ", "false", "disabled", False, "none"):
                self.assertEqual(clean_shared_defaults({"reasoning_effort": word}, **kwargs), {"reasoning_effort": "none"}, (word, kwargs))

    def test_qwen4_max_is_xhigh_like_a_request_and_other_words_stay_strict(self):
        self.assertEqual(clean_shared_defaults({"reasoning_effort": "max"}, qwen4=True), {"reasoning_effort": "xhigh"})
        self.assertEqual(clean_shared_defaults({"reasoning_effort": "xhigh"}, qwen4=True), {"reasoning_effort": "xhigh"})
        self.assertEqual(clean_shared_defaults({"reasoning_effort": "max"}, ling32=True), {"reasoning_effort": "max"})
        for kwargs in ({}, {"qwen4": True}, {"hy4": True}, {"ling32": True}):
            with self.assertRaises(ValueError):
                clean_shared_defaults({"reasoning_effort": "bogus"}, **kwargs)
        for kwargs in ({}, {"qwen4": True}):                      # max is still not a word of the other families
            if not kwargs.get("qwen4"):
                with self.assertRaises(ValueError):
                    clean_shared_defaults({"reasoning_effort": "max"}, **kwargs)

    def test_a_config_with_reasoning_effort_off_gets_thinking_off(self):
        # the run D line of the 0.2.28 check: the config's own word reaches the server's default for requests that name none
        from serve import qwen4_dialect
        level = clean_shared_defaults({"reasoning_effort": "off"}, qwen4=True)["reasoning_effort"]
        self.assertEqual(qwen4_dialect.effort_kwargs(level), {"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
