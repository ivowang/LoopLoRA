import unittest
import torch

from . import examples


class Tokenizer:
    """Minimal reversible vocabulary. Both BOS and EOS use token zero."""

    bos_token_id = eos_token_id = pad_token_id = 0
    vocabulary = ["", "P", "0", "1", " ", "\n", "True", "False", "-"]

    def encode(self, text, add_special_tokens=False):
        units = [text] if text in self.vocabulary else list(text)
        return [self.vocabulary.index(unit) for unit in units]

    def decode(self, ids, **kwargs):
        return "".join(self.vocabulary[i] for i in ids)


class ExampleTests(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()

    def one(self, task, answer, prompt="P"):
        return examples.prepare(self.tok, task, {"prompt": prompt, "target": answer})

    def test_disallows_other_tasks_before_reading_anything(self):
        with self.assertRaisesRegex(ValueError, "task"):
            examples.dev(None, "unregistered")
        with self.assertRaisesRegex(ValueError, "task"):
            self.one("unregistered", "0")

    def test_batch_shift_and_right_padding_are_row_specific(self):
        task = "binary_alternation"
        rows = [self.one(task, "-1", "PP"), self.one(task, "0")]
        b = examples.batch(rows, "cpu")
        self.assertEqual(b.ids.tolist(), [[0, 1, 1, 8, 3, 0], [0, 1, 2, 0, 0, 0]])
        self.assertEqual(b.attention.tolist(), [[1] * 6, [1, 1, 1, 1, 0, 0]])
        self.assertEqual(b.row.tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(b.pos.tolist(), [2, 3, 4, 1, 2])
        self.assertEqual(b.gold.tolist(), [8, 3, 0, 2, 0])
        self.assertEqual(b.counts["n_answer"].tolist(), [2, 1])

    def test_refuses_truncated_prompts_or_noncanonical_targets(self):
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.one("binary_alternation", "0", "P" * 2048)
        with self.assertRaisesRegex(ValueError, "matrix"):
            self.one("rotate_matrix", "1 0\n1 P")
        with self.assertRaisesRegex(ValueError, "choice"):
            self.one("isomorphic_strings", "0")
        with self.assertRaisesRegex(ValueError, "target"):
            self.one("binary_matrix", "")

    def test_matrix_split_sums_correct_tokens_and_excludes_eos(self):
        rows = [self.one("binary_matrix", "1 0\n0 1"), self.one("binary_matrix", "1 1\n1 1", "PP")]
        b = examples.batch(rows, "cpu")
        self.assertEqual(set(b.counts), {"n_answer", "n_digit", "n_syntax"})
        self.assertEqual(b.counts["n_digit"].tolist(), [4, 4])
        self.assertEqual(b.counts["n_syntax"].tolist(), [3, 3])
        logits = torch.zeros((16, 9))
        logits[torch.arange(16), b.gold] = torch.arange(16).float() / 4 - 2
        ref = torch.log_softmax(logits, dim=1)[torch.arange(16), b.gold].double().view(2, 8)
        metrics = examples.score(b, logits)
        for name, positions in [("target_logp", range(8)), ("answer_logp", range(7)),
                                ("digit_logp", [0, 2, 4, 6]), ("syntax_logp", [1, 3, 5]),
                                ("eos_logp", [7])]:
            torch.testing.assert_close(metrics[name], ref[:, positions].mean(1))

    def test_choice_margin_is_signed_and_ties_are_distinct(self):
        rows = [self.one("isomorphic_strings", x) for x in ("True", "False", "False")]
        b = examples.batch(rows, "cpu")
        logits = torch.zeros((6, 9))
        logits[:, 6] = torch.tensor([1, -10, 2, -10, 0, -10])
        metrics = examples.score(b, logits)
        self.assertEqual(metrics["margin"].tolist(), [1, -2, 0])
        self.assertEqual(metrics["choice_correct"].tolist(), [1, 0, 0])
        self.assertEqual(metrics["choice_tie"].tolist(), [0, 0, 1])
        self.assertTrue((metrics["answer_logp"] < 0).all())

    def test_ragged_matrix_logp_matches_an_independent_per_question_loop(self):
        rows = [self.one("rotate_matrix", "1 0\n0 1", "PP"),
                self.one("rotate_matrix", "1 0 1\n0 1 0\n1 1 0", "P")]
        b = examples.batch(rows, "cpu")
        full = torch.randn((*b.ids.shape, 9), generator=torch.Generator().manual_seed(31))
        metrics = examples.score(b, full[b.row, b.pos])
        for i, item in enumerate(rows):
            target = item.encoded.target_ids
            start = len(item.encoded.ids) - len(target) - 1
            ref = torch.tensor([full[i, start+j].log_softmax(0)[t] for j, t in enumerate(target)],
                               dtype=torch.float64)
            digit = torch.tensor(item.digits)
            for key, group in (("target", ref), ("eos", ref[-1:]), ("answer", ref[:-1]),
                               ("digit", ref[:-1][digit]), ("syntax", ref[:-1][~digit])):
                torch.testing.assert_close(metrics[key + "_logp"][i], group.mean())

    def test_scoring_requires_all_target_positions(self):
        b = examples.batch([self.one("binary_alternation", "0")], "cpu")
        with self.assertRaisesRegex(ValueError, "logits"):
            examples.score(b, torch.zeros((3, 9)))


if __name__ == "__main__":
    unittest.main()
