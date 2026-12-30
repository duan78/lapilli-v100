"""Real pipe/process protocol regression for a native ERR that leaves its process alive."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import json
import urllib.request
from serve import voice_companions as K
from serve.frontend import ChatTemplate
from serve.engine.errors import EngineDied, EngineStartError
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.service import Service
from serve.service_load import ServiceLoad
from serve.util.text import ByteTokenizer

FAKE=r'''
import sys
from pathlib import Path
state=Path(sys.argv[sys.argv.index('--state')+1])
mode=sys.argv[sys.argv.index('--mode')+1]
print('READY 4096 stop',flush=True)
for line in sys.stdin:
 if line.startswith('QUIT'):break
 if line.startswith(('GEN','BGEN')):
  if line.startswith('BGEN '):
   _, slot, rid, max_new, *_ = line.split()
   int(slot); int(rid); int(max_new)
  if not state.exists():
   state.write_text('first request was attempted')
   if mode=='invalid':print('ERR prompt exceeds context',flush=True)
   else:
    kind='verify batch' if mode=='batch' else 'verify'
    print(f'ERR {kind}: timed out at layer 18; its GPU waits were released and the GPU finished (#267)',flush=True)
    print('DONE 0 1 0 1 error',flush=True)
   continue
  print('T 90\nDONE 1 1 0 1 stop',flush=True)
'''

class FatalRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);py=self.root/'native.py'
        if os.name=='nt':   # no shebangs on Windows: a .cmd runs the same fake engine
            py.write_text(FAKE);self.script=self.root/'native.cmd'
            self.script.write_text(f'@"{sys.executable}" "{py}" %*\r\n')
        else:
            self.script=py;py.write_text('#!'+sys.executable+'\n'+FAKE);py.chmod(0o700)
    def engine(self,mode='fatal'):
        e=ProcessEngine(str(self.script),['--state',str(self.root/'state'),'--mode',mode])
        self.addCleanup(e.close);return e
    def service(self,e):
        return Service(e,ByteTokenizer(),ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
    def wait_dead(self,e):
        end=time.monotonic()+2
        while e.alive() and time.monotonic()<end:time.sleep(.01)
        self.assertFalse(e.alive(),'unrecoverable native ERR must invalidate health before a new request')
    def run_request(self,svc):
        return list(svc.run([1],False,[],8,{},threading.Event()))
    def test_fatal_error_is_not_a_success_and_next_request_reloads(self):
        e=self.engine();svc=self.service(e)
        with self.assertRaises(EngineDied):self.run_request(svc)
        self.wait_dead(e)
        self.assertIs(svc.engine,e,'the failed request must not be retried automatically')
        self.assertEqual(svc.history[-1]['finish'],'error')
        result=self.run_request(svc);self.addCleanup(svc.engine.close)
        self.assertTrue(svc.engine.alive())
        self.assertTrue(svc.loaded());self.assertEqual(result[-1][1]['completion_tokens'],1)
    def test_http_health_and_next_request_recovery(self):
        old=self.engine();svc=self.service(old);http=serve(svc,port=0)
        base=f'http://127.0.0.1:{http.server_address[1]}'
        body={"model":"basalt","messages":[{'role':'user','content':'hi'}],'max_tokens':8,
              'chat_template_kwargs':{'enable_thinking':False},'stream':True}
        try:
            def post():
                req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=5) as r:return r.read().decode()
            text=post()
            self.assertIn('"error"',text);self.assertTrue(text.rstrip().endswith('data: [DONE]'))
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertFalse(json.load(r)['loaded'])
            body['stream']=False
            self.assertEqual(json.loads(post())['usage']['completion_tokens'],1)
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertTrue(json.load(r)['loaded'])
        finally:
            http.shutdown();http.server_close();svc.engine.close()
    def test_batch_timeout_signature_also_invalidates_engine(self):
        e=self.engine('batch')
        with self.assertRaises(EngineDied):list(e.generate([1],8,{},threading.Event()))
        self.wait_dead(e)

    def feed(self,e,lines,slots):
        import queue
        class P:
            stdout=iter(lines)
            terminated=False
            def terminate(self):self.terminated=True
        old=e.proc;e.proc=P();e.lines=queue.Queue();e.slot_q=[queue.Queue() for _ in range(slots)];e.ended=False
        e._pump()
        self.assertTrue(e.ended);self.assertTrue(e.proc.terminated)
        self.assertIsNone(e.lines.get_nowait());self.assertTrue(e.lines.empty())   # EOF, never the trailing DONE
        e.proc=old
    def test_fatal_lines_are_checked_before_batch_routing(self):
        e=self.engine('fatal')
        self.feed(e,['ERR verify batch: timed out at layer 3\n','BDONE 0 1 0 1 error\n'],2)
        self.assertTrue(all(q.get_nowait() is None and q.empty() for q in e.slot_q))   # only the EOF reached a slot, not the BDONE
    def test_an_earlier_window_never_finished_is_fatal(self):
        e=self.engine('fatal')
        self.feed(e,['ERR verify: an earlier window never finished on the GPU (#267); restart the engine\n','DONE 0 1 0 1 error\n'],0)
        self.feed(e,['ERR verify batch: an earlier window never finished on the GPU (#267)\n'],2)
    def test_generate_batched_refuses_a_dead_engine(self):
        e=self.engine('fatal');e.close()
        with self.assertRaises(EngineDied):list(e.generate_batched([1],8,{},threading.Event()))

    def test_validation_error_does_not_kill_engine(self):
        e=self.engine('invalid')
        with self.assertRaises(ValueError):list(e.generate([1],8,{},threading.Event()))
        self.assertTrue(e.alive())
        self.assertEqual(list(e.generate([1],8,{},threading.Event())),[90])
    def test_closed_serial_engine_rejects_without_accessing_closed_pipe(self):
        e=self.engine();e.close()
        with self.assertRaises(EngineDied):list(e.generate([1],8,{},threading.Event()))


FATAL_NOTE = "unrecoverable verification failure: verify: timed out at layer 18; its GPU waits were released and the GPU finished (#267)"


class FakeDeadEngine:
    """An engine that died fatally and whose restart fails the same way, whatever it is asked."""
    def __init__(self):
        self.asleep = False
        self.known_ctx = 4096          # a load happened before: _ensure_loaded's `again`
        self.unloaded = False
        self.spawn = ("fake", ["--x"], None, None, None)
        self.log_path = "/tmp/fake-engine.log"
        self.restarts = 0
        self.note = FATAL_NOTE

    def death_note(self):
        return self.note

    def exit_code(self):
        return 1

    def restart(self, tries=3):
        self.restarts += 1
        raise EngineStartError("the engine did not start", self.log_path)


class FatalRestartRefusal(unittest.TestCase):
    """After a start fails with the same unrecoverable verification failure, _ensure_loaded refuses to start it again
    until the configuration changes or the model is unloaded: the same start would fail the same way."""

    def setUp(self):
        svc = object.__new__(ServiceLoad)
        svc.stopping = threading.Event()
        svc.engine = FakeDeadEngine()
        svc.loaded = lambda: False
        svc.vision = None
        svc.release_gpu = None
        svc.before_load = None
        svc.min_free_vram_mib = None
        svc.booting = False
        svc.start_tries = 3
        svc.vram_reserve = None
        svc.model = "test"
        svc.lora = None
        self.svc, self.e = svc, svc.engine

    def test_second_identical_fatal_start_is_refused(self):
        with self.assertRaises(EngineStartError):
            self.svc._ensure_loaded()
        self.assertEqual(self.e.restarts, 1, "the first start after a fatal death is attempted")
        with self.assertRaisesRegex(EngineStartError, "nothing has changed"):
            self.svc._ensure_loaded()
        self.assertEqual(self.e.restarts, 1, "no second restart with the same configuration")

    def test_a_configuration_change_allows_the_start_again(self):
        for _ in range(2):
            with self.assertRaises(EngineStartError):
                self.svc._ensure_loaded()
        self.assertEqual(self.e.restarts, 1)
        self.svc.vram_reserve = 512
        with self.assertRaises(EngineStartError):
            self.svc._ensure_loaded()
        self.assertEqual(self.e.restarts, 2, "a changed reserve starts it again")

    def test_an_unload_clears_the_refusal(self):
        for _ in range(2):
            with self.assertRaises(EngineStartError):
                self.svc._ensure_loaded()
        self.assertEqual(self.e.restarts, 1)
        self.e.unloaded = True
        with self.assertRaises(EngineStartError):
            self.svc._ensure_loaded()
        self.assertEqual(self.e.restarts, 2, "an explicit unload is a fresh start")

    def test_a_plain_crash_restarts_as_before(self):
        self.e.note = "the engine stopped (exit code 1)"
        for _ in range(2):
            with self.assertRaises(EngineStartError):
                self.svc._ensure_loaded()
        self.assertEqual(self.e.restarts, 2, "only the fatal verification failure is held back")


class ProcessStopSecondWait(unittest.TestCase):
    """voice_companions.Process.stop(): the wait after kill() may time out too, and stop() still answers, keeping proc."""

    class Stubborn:
        stdin = stdout = None

        def __init__(self):
            self.killed = False
            self.waits = 0

        def poll(self):
            return None

        def terminate(self):
            pass

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            self.waits += 1
            raise subprocess.TimeoutExpired("fake", timeout)

    def test_second_wait_is_suppressed_and_proc_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            p = K.Process(Path(d) / "companion.log")
            p.proc = self.Stubborn()
            p.stop()                                           # must not raise
            self.assertTrue(p.proc.killed)
            self.assertEqual(p.proc.waits, 2)
            self.assertIsNotNone(p.proc, "stop() never clears proc")

    def test_a_dead_process_is_left_alone(self):
        with tempfile.TemporaryDirectory() as d:
            p = K.Process(Path(d) / "companion.log")
            p.proc = self.Stubborn()
            p.proc.poll = lambda: 0
            p.stop()
            self.assertEqual(p.proc.waits, 0)
            self.assertFalse(p.proc.killed)


if __name__=='__main__':unittest.main()
