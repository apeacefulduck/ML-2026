import tempfile
import unittest
from pathlib import Path
from transfer import copy_one

class TransferTest(unittest.TestCase):
    def test_unavailable_then_recovery_preserves_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'session.zip'
            source.write_bytes(b'dataset-contents')
            destination = root / 'windows'
            with self.assertRaises(OSError): copy_one(source, destination)
            self.assertEqual(source.read_bytes(), b'dataset-contents')
            destination.mkdir()
            self.assertEqual(copy_one(source, destination), 'copied')
            self.assertEqual((destination / source.name).read_bytes(), source.read_bytes())
            self.assertTrue(source.exists())
    def test_collision_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'one' / 'file.zip'; dest = root / 'two'
            source.parent.mkdir(); dest.mkdir()
            source.write_bytes(b'new'); (dest / source.name).write_bytes(b'old')
            with self.assertRaises(RuntimeError): copy_one(source, dest)
            self.assertEqual((dest / source.name).read_bytes(), b'old')
            self.assertEqual(source.read_bytes(), b'new')
