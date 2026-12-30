"""Exercise the Modal function locally with simulated GPU libraries."""

from unittest import TestCase
from unittest.mock import MagicMock, patch

from tinymopd.records import CHECKPOINTS, digest
from tinymopd.worker import generate_answers


class WorkerTests(TestCase):
    """Test the exact worker entry point without downloading weights."""

    def test_checkpoint_arguments(self) -> None:
        """Check pinned revisions, individual prompts and padded decoder output."""
        library = MagicMock()
        tokenizer = library.AutoTokenizer.from_pretrained.return_value
        tokenizer.apply_chat_template.return_value = "rendered"
        inputs = tokenizer.return_value.to.return_value
        inputs.__getitem__.return_value.shape = (2, 7)
        inputs.__getitem__.return_value.sum.return_value.tolist.return_value = [7, 5]
        tokenizer.decode.side_effect = ["3", "27"]
        network = library.AutoModelForImageTextToText.from_pretrained.return_value.to.return_value.eval()
        network.generation_config.eos_token_id = [9]
        generated = network.generate.return_value
        generated.__getitem__.return_value.tolist.return_value = [[3, 9, 0], [2, 7, 1]]
        checkpoint = CHECKPOINTS[1]
        with patch.dict("sys.modules", {"transformers": library, "torch": MagicMock()}):
            answers = generate_answers.local(checkpoint, ["first", "second"])
        for loader in (library.AutoTokenizer, library.AutoModelForImageTextToText):
            call = loader.from_pretrained.call_args
            self.assertEqual(call.args[0], checkpoint.repository)
            self.assertEqual(call.kwargs["revision"], checkpoint.revision)
            self.assertFalse(call.kwargs["trust_remote_code"])
        self.assertFalse(network.generate.call_args.kwargs["do_sample"])
        generated.__getitem__.assert_called_once_with((slice(None), slice(7, None)))
        self.assertEqual([answer.finish for answer in answers], ["stop", "length"])
        self.assertEqual([answer.input_tokens for answer in answers], [7, 5])
        self.assertEqual(answers[0].prompt_hash, digest("first"))
        self.assertEqual(answers[0].rendered_hash, digest("rendered"))
        self.assertEqual(tokenizer.apply_chat_template.call_count, 2)
        self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"])
