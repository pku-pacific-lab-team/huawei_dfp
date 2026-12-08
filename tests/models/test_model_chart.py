import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from scripts.run_models import latest_matrix
from src.runtime.model_chart import ARCHITECTURES, MODELS, refresh_cycle_chart, report_filename, system_latency_svg
from src.system.report import plot_system_matrices, sha, summarize
from src.system.spread import SCENARIOS, scenario_design, spread_rows


class ModelChartTests(unittest.TestCase):
    def test_latest_matrix_skips_fixed_tile_runs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, tuned in (("01-auto", True), ("02-fixed", False)):
                folder = root / "full" / name
                folder.mkdir(parents=True)
                (folder / "summary.csv").touch()
                # Older matrices only record the policy in the compute input.
                (folder / "compute.json").write_text(json.dumps({"tile_search": {}} if tuned else {}))
                case = {"summary": {}, "provenance": {"inputs": [{"path": "compute.json"}]}}
                for arch in ARCHITECTURES:
                    for model in MODELS:
                        dest = folder / arch / model
                        dest.mkdir(parents=True)
                        (dest / "system.json").write_text(json.dumps(case))
            self.assertEqual(latest_matrix(root, "full").name, "01-auto")

    def test_scenario_chart_pools_all_sixteen_traces(self):
        row = dict(architecture="tsp", model="deepseek_r1", scope="full",
                   system_us_per_step=900, route_sample_count=16)
        for i, name in enumerate(SCENARIOS):
            base = 100 * (i + 1)
            for k, value in (("mean", base + 1.5), ("min", base), ("max", base + 3)):
                row[f"{name}_{k}_us_per_step"] = value
        with TemporaryDirectory() as tmp:
            summarize(Path(tmp), [row], auto_tile=True)
            chart = ElementTree.parse(Path(tmp)/"latency.svg")
            self.assertIn("自动分块", chart.find("{*}title").text)
            bars = chart.findall(".//{*}rect[@class='bar']")
            self.assertEqual([float(b.get("data-us-per-step")) for b in bars], [251.5])
            self.assertIsNone(chart.find(".//{*}path[@class='spread-range']"))
            self.assertIn("16 条专家路由的等权平均值", "".join(chart.getroot().itertext()))

    def test_physical_route_scenarios_are_paired_and_separated(self):
        from src.models.config import load_model
        from src.models.deepseek_placement import compact_tsp_stages
        from src.system.topology import load_config
        from src.system.report import scenario_comparison
        config = load_config("tsp")
        stages = compact_tsp_stages(load_model("deepseek_r1"))
        layout = config["layout"]
        size = layout["slots_per_node"] * layout["nodes_per_rack"]
        live = size - layout["slots_per_node"] * layout["spare_nodes_per_rack"]
        slots = {r: r//live*size+r%live for s in stages for r in s["chips"]}
        def design(selected):
            return scenario_design(dict(stages=selected, request=dict(decode_steps=2)), config, slots)
        full, bb = design(stages[29:35]), design(stages[30:34])
        for samples in (full, bb):
            self.assertEqual(len(samples), 16)
            for s in samples:
                counts = []
                for item in s["trace"]:
                    row = item["experts"]
                    self.assertEqual(len(set(row)), 8)
                    self.assertLessEqual(len({e//32 for e in row}), 4)
                    owners = stages[item["layer"]]["expert_owners"]
                    counts.append(len({owners[e] for e in row}))
                self.assertEqual(sum(counts), s["reference_groups_total"])
                self.assertTrue(max(counts)<=3 if s["scenario"].startswith("concentrated") else min(counts)>=5)
                s["system_us_per_step"] = 50
            for i in range(4):
                for j in (0, 8):
                    self.assertLess(samples[j+i]["reference_cross_rack_bytes"],
                                    samples[j+4+i]["reference_cross_rack_bytes"])
        fulls, bbs = ({a: rows for a in ARCHITECTURES} for rows in (full, bb))
        results = scenario_comparison(bbs, fulls, (30,34), {"deepseek_r1": (4,6)}, ["bb","full"])
        self.assertEqual(results["minimum_full_paired_speedup"], 1)
        self.assertEqual(list(results["scenarios"]), list(SCENARIOS))
        bb[0]["trace"][0]["experts"] = []
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            scenario_comparison(bbs, fulls, (30,34), {"deepseek_r1": (4,6)}, ["bb","full"])

    def test_system_charts_use_only_network_inclusive_times_and_report_layer_counts(self):
        def bars(chart):
            return ElementTree.parse(chart).findall(".//{*}rect[@class='bar']")

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            for scope in ("backbone", "full"):
                for arch in ARCHITECTURES:
                    for model in MODELS:
                        folder = out / scope / arch / model
                        folder.mkdir(parents=True)
                        compute = folder / "compute.json"
                        compute.write_text(json.dumps(dict(source=model, configuration=arch)), encoding="utf-8")
                        interval = ([0,80] if model=="llama3_70b" else
                                    [30,34] if scope=="backbone" else [0,61])
                        row = dict(architecture=arch, model=model, scope=scope, compute_us_per_step=17,
                                   system_us_per_step=2200 if scope=="full" else 1500)
                        case = dict(summary=row, stages=[dict(layers=interval)], request=dict(batch=1, sequence_length=4096, decode_steps=2),
                                    provenance=dict(source_sha256="source", network_sha256=arch, inputs=[dict(
                                        path=str(compute.relative_to(out/scope)), sha256=sha(compute))]))
                        (folder / "system.json").write_text(json.dumps(case), encoding="utf-8")
            bb, full, comparison = plot_system_matrices(out, out/"backbone", out/"full")
            for path_to_chart in (bb, full, comparison):
                self.assertIn("固定分块", ElementTree.parse(path_to_chart).find("{*}title").text)
            self.assertEqual([float(r.get("data-us-per-step")) for r in bars(bb)], [1500]*8)
            self.assertEqual([float(r.get("data-us-per-step")) for r in bars(full)], [2200]*8)
            self.assertEqual(len(bars(comparison)), 16)
            for bar in bars(comparison):
                expected = 2200 if bar.get("data-series")=="full" else (
                    1500 if bar.get("data-model")=="llama3_70b" else 1500*61/4)
                self.assertEqual(float(bar.get("data-us-per-step")), expected)
            # The same value must occupy the same height across all three charts.
            self.assertEqual(bars(bb)[0].get("height"), bars(comparison)[0].get("height"))
            case["request"]["sequence_length"] = 42
            (folder/"system.json").write_text(json.dumps(case), encoding="utf-8")
            previous = comparison.read_bytes()
            with self.assertRaisesRegex(ValueError, "Incompatible request"):
                plot_system_matrices(out, out/"backbone", out/"full")
            self.assertEqual(comparison.read_bytes(), previous)

            case["request"].update(sequence_length=4096, batch=2)
            (folder/"system.json").write_text(json.dumps(case), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incompatible request"):
                plot_system_matrices(out, out/"backbone", out/"full")
            self.assertEqual(comparison.read_bytes(), previous)
            case["request"]["batch"] = 1
            case["provenance"]["source_sha256"] = "another-source"
            (folder/"system.json").write_text(json.dumps(case), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "simulator source"):
                plot_system_matrices(out, out/"backbone", out/"full")
            self.assertEqual(comparison.read_bytes(), previous)
            case["provenance"]["source_sha256"] = "source"
            (folder/"system.json").write_text(json.dumps(case), encoding="utf-8")
            routes = spread_rows()
            self.assertEqual(routes[0], [0,16,64,80,128,144,192,208])
            self.assertEqual(routes[-1], [15,31,79,95,143,159,207,223])
            for scope, base in (("backbone", 1500), ("full", 2200)):
                for arch in ARCHITECTURES:
                    path = out/scope/arch/"deepseek_r1"/"system.json"
                    data = json.loads(path.read_bytes())
                    data["spread_offsets"] = [dict(offset=i, experts=row, system_us_per_step=base+i)
                                              for i, row in enumerate(routes)]
                    path.write_text(json.dumps(data), encoding="utf-8")
            bb, full, comparison = plot_system_matrices(out, out/"backbone", out/"full")
            for path_to_chart in (bb, full, comparison):
                self.assertIsNone(ElementTree.parse(path_to_chart).find(".//{*}path[@class='spread-range']"))
            self.assertEqual(float(bars(bb)[1].get("data-us-per-step")), 1507.5)
            deepseek = {b.get("data-series"): float(b.get("data-us-per-step")) for b in bars(comparison)
                        if b.get("data-model") == "deepseek_r1" and b.get("data-arch") == "tsp"}
            self.assertEqual(deepseek, {"extrapolated": 1507.5 * 61 / 4, "full": 2207.5})
            paired = json.loads((out/"spread_comparison.json").read_bytes())["cases"]["tsp"]
            self.assertEqual(paired["by_offset"][15]["paired_delta"], 1515*61/4-2215)
            self.assertEqual(paired["full"], dict(mean=2207.5, min=2200, max=2215))
            data["spread_offsets"][1]["experts"] = routes[0]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "spread offsets"):
                plot_system_matrices(out, out/"backbone", out/"full")

    def test_filtered_system_chart_with_missing_time(self):
        row = dict(architecture="tsp", model="deepseek_r1", scope="full",
                   compute_us_per_step=42, system_us_per_step=None)
        root = ElementTree.fromstring(system_latency_svg([row]))
        self.assertFalse(root.findall(".//{*}rect[@class='bar']"))
        self.assertIn("缺参", "".join(root.itertext()))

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
