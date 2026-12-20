"""Single-service switching and spill isolation, without a GPU or user bus."""
import fcntl
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from strata_cli import cli
from strata_cli import gfx1100 as local


class LocalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        paths = patch.multiple(local, STATE=self.root, SPILL=self.root / 'spill')
        paths.start()
        self.addCleanup(paths.stop)

    def test_default_and_rollback(self):
        self.assertEqual(local.selected(), 'ag')
        with patch.object(local, 'settings'), patch.object(local, 'running', return_value=True), \
                patch.object(local, 'api', return_value={'loaded': True}) as api, \
                patch.object(local, 'control') as control, \
                patch.object(local, 'ready', side_effect=[ValueError('failed'), None]) as ready:
            with self.assertRaisesRegex(ValueError, 'failed'):
                local.switch('abl')
            api.assert_called_with('/unload?wait=1', True)
            self.assertEqual(ready.call_args_list, [call('abl', True), call('ag', True)])
            self.assertEqual(control.call_args_list, [call('stop'), call('start')] * 2)
        self.assertEqual(local.selected(), 'ag')

    def test_busy_aborts_before_stop(self):
        with patch.object(local, 'settings'), patch.object(local, 'running', return_value=True), \
                patch.object(local, 'api', side_effect=[{'loaded': True}, ValueError('busy')]), \
                patch.object(local, 'control') as control:
            with self.assertRaisesRegex(ValueError, 'busy'):
                local.switch('abl')
            control.assert_not_called()
        self.assertEqual(local.selected(), 'ag')

    def test_lock_and_selective_cleanup(self):
        files = []
        for name in local.NAMES.values():
            folder = local.SPILL / name / ('fp-' + 'a' * 16)
            folder.mkdir(parents=True)
            files.append(folder / 'conv-1.session')
            files[-1].touch()
        with (files[1].parent / '.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(cli.main(['cache', 'clear', 'all']), 1)
            self.assertTrue(all(p.exists() for p in files))
        self.assertEqual(cli.main(['cache', 'clear', 'ag']), 0)
        self.assertFalse(files[0].exists())
        self.assertTrue(files[1].exists())

    def test_alias_and_lock(self):
        with patch.object(local, 'switch') as switch, patch.object(local, 'running', return_value=False):
            self.assertEqual(cli.main(['model', 'abliterated']), 0)
            switch.assert_called_once_with('abl')
            with (self.root / 'lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.assertEqual(cli.main(['model', 'ag']), 1)
            switch.assert_called_once()
