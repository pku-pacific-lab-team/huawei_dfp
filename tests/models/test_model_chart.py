import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from src.runtime.model_chart import ARCHITECTURES, MODELS, refresh_cycle_chart, report_filename


class ModelChartTests(unittest.TestCase):
    def test_grouped_bars_and_separate_scopes(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            for backbone in (False, True):
                scope = "backbone" if backbone else "full"
                labels = []
                colors = []
                for group, (arch, label) in enumerate(ARCHITECTURES.items()):
                    for index, (model, (name, color)) in enumerate(MODELS.items()):
                        value = (group + 1) * 1_000 + index + int(backbone) * 10
                        report = dict(architecture=arch, model=model, model_scope=scope, mode="timing",
                                      critical_path_cycles=value, stages=[{"layers": [0, 4]}],
                                      request=dict(sequence_length=(4096, 131072)[index], batch=1, decode_steps=2),
                                      configuration=dict(hardware=arch, execution={}, routing=None))
                        path = out / report_filename(arch, model, "timing", backbone, False)
                        path.write_text(json.dumps(report), encoding="utf-8")
                        labels.append(f"{label} · {name} · {value:,} cycles")
                        colors.append(color)
                chart = refresh_cycle_chart(out, backbone=backbone)
                self.assertEqual(chart, out / f"model_cycles_{scope}.svg")
                bars = ElementTree.parse(chart).findall(".//{*}rect[@class='bar']")
                self.assertEqual([bar.find("{*}title").text for bar in bars], labels)
                self.assertEqual([bar.get("fill") for bar in bars], colors)
                self.assertEqual(len(set(colors)), 2)
            self.assertIsNone(refresh_cycle_chart(out, auto_tile=True))
            previous = chart.read_bytes()
            for field, replacement in (("request", dict(sequence_length=42, batch=1, decode_steps=2)),
                                       ("model_scope", "full"), ("mode", "count"), ("critical_path_cycles", None)):
                with self.subTest(field=field):
                    path.write_text(json.dumps({**report, field: replacement}), encoding="utf-8")
                    self.assertIsNone(refresh_cycle_chart(out, backbone=True))
                    self.assertEqual(chart.read_bytes(), previous)
            path.unlink()
            self.assertIsNone(refresh_cycle_chart(out, backbone=True))
            self.assertIsNotNone(refresh_cycle_chart(out))

