import json
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class ModelAssetTests(unittest.TestCase):
    def test_label_count_is_38(self):
        labels = json.loads((ROOT / 'class_labels.json').read_text(encoding='utf-8'))
        self.assertEqual(len(labels), 38)

    def test_keras_model_has_38_outputs_and_160_input(self):
        with zipfile.ZipFile(ROOT / 'agriscan_model.keras') as zf:
            config = json.loads(zf.read('config.json'))
        layers = config.get('config', {}).get('layers', [])
        dense_units = [
            layer.get('config', {}).get('units')
            for layer in layers
            if layer.get('class_name') == 'Dense'
        ]
        self.assertIn(38, dense_units)
        input_shapes = []
        for layer in layers:
            if layer.get('class_name') == 'InputLayer':
                input_shapes.append(layer.get('config', {}).get('batch_shape'))
        self.assertTrue(any(shape and shape[-3:] == [160, 160, 3] for shape in input_shapes))

if __name__ == '__main__':
    unittest.main()
