import tempfile
import time
import unittest
import zipfile
from pathlib import Path
import numpy as np
from dataset import Dataset
from web_control import Control
from transfer import copy_one

class FakeSerial:
    def __init__(self): self.sent=[]
    def write(self, data): self.sent.append(data)

class SafetyTest(unittest.TestCase):
    def test_manual_mode_stop_and_stale_sequence(self):
        port=FakeSerial(); c=Control(port,'x'*32)
        c.set_mode('dataset'); c.set_move('W', 2, c.epoch)
        self.assertEqual(c.send('M,90,90'),'M,65,65')
        c.set_move('X', 3, c.epoch); c.set_move('W', 2, c.epoch)
        self.assertEqual(c.send('M,90,90'),'X')
        c.set_move('D',4,c.epoch); c.move_at=time.monotonic()-1
        self.assertEqual(c.send('M,90,90'),'X')
        c.set_mode('auto'); self.assertEqual(port.sent[-1],b'X\n')
    def test_dataset_and_verified_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); d=Dataset(root/'data','test')
            d.add(np.zeros((48,64,3),dtype=np.uint8),'X')
            d.finish(); d.thread.join(10)
            self.assertFalse(d.thread.is_alive()); self.assertIsNone(d.error)
            archive=root/'data'/(d.session+'.zip')
            with zipfile.ZipFile(archive) as z:
                self.assertTrue(any(x.endswith('.jpg') for x in z.namelist()))
                self.assertTrue(any(x.endswith('raw_video.avi') for x in z.namelist()))
            target=root/'share'; target.mkdir()
            self.assertEqual(copy_one(archive,target),'copied')
            self.assertEqual(copy_one(archive,target),'exists')
            self.assertTrue(archive.exists())

if __name__=='__main__': unittest.main()

class HttpTest(unittest.TestCase):
    def test_endpoints_and_auth(self):
        import json
        import urllib.request
        import urllib.error
        from web_control import serve
        c=Control(FakeSerial(),'q'*32)
        server=serve(c,'127.0.0.1',0)
        base=f'http://127.0.0.1:{server.server_port}'
        def post(path, data=None, token='q'*32):
            req=urllib.request.Request(base+path,data=json.dumps(data or {}).encode(),headers={'X-RC-Token':token,'Content-Type':'application/json'})
            return json.loads(urllib.request.urlopen(req,timeout=3).read())
        try:
            self.assertFalse(post('/heartbeat')['running'])
            with self.assertRaises(urllib.error.HTTPError): post('/mode',{'mode':'dataset'},'bad')
            self.assertEqual(post('/mode',{'mode':'dataset'})['mode'],'dataset')
            post('/move',{'move':'W','seq':1,'epoch':c.epoch})
            post('/move',{'move':'X','seq':2,'epoch':c.epoch})
            self.assertEqual(c.serial.sent[-1],b'X\n')
        finally:
            c.ready=False
            server.shutdown(); server.server_close()
