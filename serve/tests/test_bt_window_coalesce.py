"""A batch slot's BT window reaches Service.run as one list: the tokens still go one by one through the
detokenizer, the stop strings and the tool markup, but _note is called once per window and the window's events
go out coalesced (one per run of the same text kind). The solo path, one int at a time, is unchanged."""
import threading
import unittest
from pathlib import Path

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, token as logprob_token
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
ANSWER = "The answer is 4, and it is final."


def make_service(script=ANSWER):
    tok = ByteTokenizer()
    engine = MockEngine(tok, script, max_context=4096)
    svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
    return svc, tok


def windowed(svc, window=4, with_lp=False):
    """Replace engine.generate with one that yields the script's tokens in lists of `window`."""
    tok = svc.tok
    toks = tok.encode(ANSWER, parse_special=True)

    def generate(ids, max_new, sampling, cancel, embeddings=None, session=None, **kw):
        for w in range(0, min(len(toks), int(max_new)), window):
            chunk = toks[w:w + window]
            if with_lp:
                chunk = [logprob_token(t, (t, -0.5, [])) for t in chunk]
            yield list(chunk)

    svc.engine.generate = generate
    return toks


def solo(svc):
    """The same reply, one int at a time (the control pump's T lines)."""
    tok = svc.tok
    toks = tok.encode(ANSWER, parse_special=True)

    def generate(ids, max_new, sampling, cancel, embeddings=None, session=None, **kw):
        yield from toks[:int(max_new)]

    svc.engine.generate = generate
    return toks


def run_all(svc, sampling, max_new=200):
    ids = svc.encode_prompt([{"role": "user", "content": "two plus two?"}], None, {})
    notes = []
    orig_note = svc._note

    def counted(*a, **kw):
        notes.append(a)
        return orig_note(*a, **kw)

    svc._note = counted
    try:
        out = list(svc.run(ids, False, None, max_new, sampling, threading.Event()))
    finally:
        svc._note = orig_note
    return out, notes


class BtWindowCoalesce(unittest.TestCase):
    def test_windows_note_once_and_coalesce(self):
        svc, _ = make_service()
        toks = windowed(svc, window=4)
        out, notes = run_all(svc, {}, max_new=len(toks))
        self.assertEqual(len(notes), (len(toks) + 3) // 4, "one _note per BT window, not per token")
        evs = [x for k, x in out if k == "event"]
        self.assertTrue(all(ev.kind == "content" for ev in evs), evs)
        self.assertEqual(len(evs), len(notes), "one event per window when the window stays in one kind")
        self.assertEqual("".join(ev.text for ev in evs), ANSWER)
        self.assertEqual(out[-1], ("done", out[-1][1]))
        self.assertEqual(out[-1][1]["finish"], "length")
        self.assertEqual(out[-1][1]["completion_tokens"], len(toks))

    def test_solo_path_notes_per_token_and_events_uncoalesced(self):
        svc, _ = make_service()
        toks = solo(svc)
        out, notes = run_all(svc, {}, max_new=len(toks))
        self.assertEqual(len(notes), len(toks), "the solo path notes every token, as before")
        evs = [x for k, x in out if k == "event"]
        self.assertEqual("".join(ev.text for ev in evs), ANSWER)

    def test_stop_string_mid_window_truncates(self):
        svc, _ = make_service()
        windowed(svc, window=4)
        out, notes = run_all(svc, {"stop": ["answer is"]})
        content = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertEqual(content, "The ")
        self.assertEqual(out[-1][1]["finish"], "stop")
        self.assertEqual(out[-1][1].get("stop_sequence"), "answer is")
        self.assertLess(len(notes), 9)     # it stopped inside the second window, not at its end

    def test_logprobs_pair_with_their_tokens_across_windows(self):
        svc, _ = make_service()
        toks = windowed(svc, window=4, with_lp=True)
        out, _ = run_all(svc, {LOGPROBS_KEY: {}}, max_new=len(toks))
        entries = [x[1] for k, x in out if k == "logprobs" and x[0] == "content"]
        self.assertEqual("".join(e["token"] for e in entries), ANSWER,
                         "every token's entry, in order, ahead of its events")
        self.assertEqual("".join(x.text for k, x in out if k == "event" and x.kind == "content"), ANSWER)


if __name__ == "__main__":
    unittest.main()
