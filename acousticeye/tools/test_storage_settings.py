"""Storage controls validate and save configuration without touching recordings."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import monitor_control
from monitor_control import LiveControl
from storage_manager import StorageConfig


class StorageSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.root=Path(self.temporary.name)
        self.original={}
        for name,cache in [('learned_storage_config.json',120),('storage_config.json',60)]:
            config=dict(vars(StorageConfig()),raw_cache_seconds=cache,save_full_raw=True)
            self.original[name]=config
            (self.root/name).write_text(json.dumps(config),encoding='utf-8')
        self.control=LiveControl(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def test_read_and_save_toggle_preserves_capture_settings(self):
        self.assertTrue(self.control.storage_settings()['auto_delete_enabled'])
        self.control.save_storage(dict(auto_delete_enabled=False,normal_retention_seconds=1800))
        for name,original in self.original.items():
            current=json.loads((self.root/name).read_text(encoding='utf-8'))
            self.assertFalse(current['auto_delete_enabled'])
            self.assertEqual(current['normal_retention_seconds'],1800)
            self.assertEqual(current['raw_cache_seconds'],original['raw_cache_seconds'])
            self.assertTrue(current['save_full_raw'])
        self.assertFalse(self.control.status()['storage']['auto_delete_enabled'])

    def test_invalid_values_do_not_change_files(self):
        for change in [dict(auto_delete_enabled='false'),dict(max_total_gb=float('nan')),
                       dict(normal_retention_seconds=-1),dict(unreviewed_max_gb=20),
                       dict(save_full_raw=False),{}]:
            before={name:(self.root/name).read_bytes() for name in self.original}
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.control.save_storage(change)
            self.assertEqual(before,{name:(self.root/name).read_bytes() for name in self.original})

    def test_running_capture_cannot_change_settings(self):
        self.control.process=object()
        with self.assertRaises(ValueError):
            self.control.save_storage(dict(auto_delete_enabled=False))

    def test_second_config_failure_rolls_back_first(self):
        real=monitor_control.atomic_json
        def fail_second(path,content):
            if path.name=='storage_config.json':raise OSError('simulated write failure')
            real(path,content)
        with patch.object(monitor_control,'atomic_json',side_effect=fail_second):
            with self.assertRaises(OSError):
                self.control.save_storage(dict(auto_delete_enabled=False))
        for name,original in self.original.items():
            self.assertEqual(json.loads((self.root/name).read_text(encoding='utf-8')),original)


if __name__=='__main__':
    unittest.main()
