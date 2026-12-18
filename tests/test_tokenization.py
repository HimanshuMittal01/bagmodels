import unittest
import warnings

from bagmodels.tokenization import tokenize_default


class TestTokenizeDefault(unittest.TestCase):
    def test_single_document_returns_flat_list(self):
        self.assertEqual(tokenize_default("Hello World"), ["hello", "world"])

    def test_list_of_documents_returns_list_of_lists(self):
        self.assertEqual(tokenize_default(["One two", "THREE"]), [["one", "two"], ["three"]])

    def test_any_run_of_whitespace_is_one_separator(self):
        self.assertEqual(tokenize_default("  a \t b\n\nc  "), ["a", "b", "c"])

    def test_module_compiles_without_warnings(self):
        # An invalid "\s" escape here used to raise SyntaxWarning on Python 3.12+
        import bagmodels.tokenization as module

        with open(module.__file__) as source, warnings.catch_warnings():
            warnings.simplefilter("error")
            compile(source.read(), module.__file__, "exec")


if __name__ == "__main__":
    unittest.main()
