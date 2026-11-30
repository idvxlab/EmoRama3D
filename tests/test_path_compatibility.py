import json
import tempfile
import unittest
from pathlib import Path, PurePosixPath
from unittest.mock import patch

from emorama3d import paths
from emorama3d.config import load_config
from emorama3d.prepare import require_preflight


class PathCompatibilityTests(unittest.TestCase):
    def test_posix_separator_semantics(self):
        with patch.object(paths, 'Path', PurePosixPath):
            for value in ('images/s0001r01/front.png', r'images\s0001r01\front.png', r'images\s0001r01/front.png'):
                self.assertEqual(paths.portable_path(value).parts, ('images', 's0001r01', 'front.png'))
            self.assertEqual(str(paths.portable_path('/inspire/project/cache')), '/inspire/project/cache')

    def test_foreign_absolute_path_fails_explicitly(self):
        with patch.object(paths.os, 'name', 'posix'), patch.object(paths, 'Path', PurePosixPath):
            for value in (r'D:\3dEmo\models', 'D:/3dEmo/models', r'\\server\share\cache'):
                with self.assertRaisesRegex(ValueError, 'Windows drive/UNC'):
                    paths.portable_path(value)

    def test_config_backslash_paths_and_model_id(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            config = root / 'base.yaml'
            config.write_text("project_root: .\npaths:\n  dataset_root: 'cache\\images'\nmodels:\n  siglip:\n    model_id: 'models\\siglip'\n", encoding='utf-8')
            c = load_config(config)
            self.assertEqual(Path(c['paths']['dataset_root']), root / 'cache' / 'images')
            self.assertEqual(Path(c['models']['siglip']['model_id']), root / 'models' / 'siglip')

    def test_old_preflight_path_is_normalized_before_join(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            image = root / 'images' / 's0001r01' / 'front.png'
            image.parent.mkdir(parents=True)
            image.write_bytes(b'path-test')
            stat = image.stat()
            report = {'images_checked': True, 'images': [{'path': r'images\s0001r01\front.png', 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}]}
            (root / 'preflight.json').write_text(json.dumps(report), encoding='utf-8')
            c = {'paths': {'split_manifest': str(root / 'split.json'), 'dataset_root': str(root)}}
            calls = []
            def checked(value):
                normalized = paths.portable_path(value)
                calls.append(normalized.as_posix())
                return normalized
            with patch('emorama3d.prepare.data_identity', return_value={}), patch('emorama3d.prepare.portable_path', side_effect=checked):
                self.assertEqual(require_preflight(c), report)
            self.assertIn('images/s0001r01/front.png', calls)


if __name__ == '__main__':
    unittest.main()
