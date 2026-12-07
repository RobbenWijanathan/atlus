"""Collection contracts: geographic identity, strict scope, cache and safe replacement."""

import argparse
import csv
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx

from atlus.collect_roads import (
    atomic_replace, build_catalog, download_city, endpoint_region, fetch_osm, inspect_graph,
    load_source, preserve_originals, publish, run, selection, validate_city, validate_osm,
    write_csv,
)
from atlus.data import file_hash


def city(label="Alpha, Testland", lon="10", lat="20"):
    from atlus.data import city_identity
    ident = city_identity(label)
    return dict(City=label, city_id=ident, graph_file=f"roads/{ident}.graphml",
                city=label.split(",")[0], country=label.split(",")[-1].strip(), region="",
                longitude=lon, latitude=lat, match_status="qualified_worldcities",
                centre_source="synthetic fixture", label_valid=True, **{"Traffic Index": "123.40"})


def graph_file(path, label="Alpha, Testland", highway="primary", **metadata):
    graph = nx.MultiDiGraph(crs="EPSG:4326", city=label, crop_centre_lon=10.0,
                            crop_centre_lat=20.0, crop_half_width_km=10, **metadata)
    graph.add_node(1, x=10.0, y=20.0)
    graph.add_node(2, x=10.001, y=20.001)
    graph.add_edge(1, 2, highway=highway, length=152.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, path)
    return path


OSM = b'''<osm version="0.6"><meta osm_base="2026-12-01T00:00:00Z"/>
<node id="1" lon="10" lat="20"/><node id="2" lon="10.001" lat="20.001"/>
<way id="3"><nd ref="1"/><nd ref="2"/><tag k="highway" v="secondary_link"/></way></osm>'''


class RoadCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_strict_classes_and_matching_country_state(self):
        c = city("San Jose, CA, United States")
        path = graph_file(self.root / c["graph_file"], c["City"], "secondary_link")
        self.assertEqual(validate_city(path, c, {})["status"], "valid")
        for label in ["San Jose, Costa Rica", "San Jose, NY, United States"]:
            graph_file(path, label)
            self.assertEqual(validate_city(path, c, {})["status"], "invalid")
        for highway in ["residential", "tertiary", "service", "path", "['primary', 'service']"]:
            graph_file(path, c["City"], highway)
            self.assertEqual(validate_city(path, c, {})["status"], "invalid")

    def test_truncated_xml_bad_lengths_and_administrative_extent_rejected(self):
        c = city()
        path = graph_file(self.root / c["graph_file"])
        original = path.read_bytes()
        path.write_bytes(original[:100])
        self.assertEqual(validate_city(path, c, {})["status"], "invalid")
        for length in ["0.0", "-1.0", "nan", "inf"]:
            path.write_bytes(original.replace(b">152.0<", f">{length}<".encode()))
            self.assertEqual(validate_city(path, c, {})["status"], "invalid")
        path.write_bytes(original.replace(b">10.001<", b">11.0<"))
        self.assertEqual(validate_city(path, c, {})["status"], "invalid")

    def test_cached_validation_rechecks_changed_bytes_and_identity(self):
        c = city()
        path = graph_file(self.root / c["graph_file"])
        cache = {}
        self.assertEqual(validate_city(path, c, cache)["status"], "valid")
        c["longitude"] = "40"
        self.assertEqual(validate_city(path, c, cache)["status"], "invalid")
        c["longitude"] = "10"
        graph_file(path, highway="service")
        self.assertEqual(validate_city(path, c, cache)["status"], "invalid")

    def test_bad_crs_geometry_and_qualified_point_are_reported_invalid(self):
        c = city()
        path = graph_file(self.root / c["graph_file"])
        original = path.read_bytes()
        path.write_bytes(original.replace(b"EPSG:4326", b"NOT_A_CRS"))
        self.assertEqual(validate_city(path, c, {})["status"], "invalid")
        path.write_bytes(original)
        c["longitude"] = "nan"
        self.assertEqual(validate_city(path, c, {})["status"], "invalid")
        c["longitude"] = "10"
        graph = nx.read_graphml(path, force_multigraph=True)
        for u, v, key in graph.edges(keys=True):
            graph[u][v][key]["geometry"] = "INVALID WKT"
        nx.write_graphml(graph, path)
        self.assertEqual(validate_city(path, c, {})["status"], "invalid")

    def test_qualified_world_match_never_uses_row_order(self):
        raw = self.root / "raw/worldcities.csv"
        world = [dict(id="1", city="San Jose", city_ascii="San Jose", country="United States", admin_name="California", lng="-121.9", lat="37.3"),
                 dict(id="2", city="San Jose", city_ascii="San Jose", country="Costa Rica", admin_name="San Jose", lng="-84.08", lat="9.93"),
                 dict(id="3", city="Vancouver", city_ascii="Vancouver", country="United States", admin_name="Washington", lng="-122.6", lat="45.6")]
        write_csv(raw, world, list(world[0]))
        rows = [city("San Jose, CA, United States"), city("San Jose, Costa Rica"), city("Vancouver, WA, United States")]
        matches = self.root / "matches.csv"
        catalog = build_catalog(self.root, rows, matches)
        self.assertEqual([c["worldcity_id"] for c in catalog], ["1", "2", "3"])
        world.append(dict(world[0], id="4"))
        write_csv(raw, world, list(world[0]))
        self.assertEqual(build_catalog(self.root, rows, matches)[0]["match_status"], "unresolved")

    def test_source_preserves_labels_and_missing_records(self):
        source = self.root / "numbeo_traffic_index.csv"
        write_csv(source, [dict(City="Alpha, Testland", **{"Traffic Index": "123.40"}),
                           dict(City="Beta, Testland", **{"Traffic Index": ""})], ["City", "Traffic Index"])
        rows = load_source(self.root, expected=2)
        self.assertEqual(rows[0]["Traffic Index"], "123.40")
        self.assertFalse(rows[1]["label_valid"])
        with self.assertRaises(ValueError):
            load_source(self.root)
        rows[1]["City"] = rows[0]["City"]
        write_csv(source, rows, ["City", "Traffic Index"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_source(self.root, expected=2)

    def test_reports_keep_all_cities_and_never_claim_partial_complete(self):
        rows = [city(), city("Beta, Testland")]
        write_csv(self.root / "numbeo_traffic_index.csv", rows, ["City", "Traffic Index"])
        graph_file(self.root / rows[0]["graph_file"])
        old = self.root / "traffic_index.csv"
        old.write_bytes(b'City,Traffic Index,graph_file\r\n"Alpha, Testland",99,roads/alpha__testland.graphml\r\n')
        original = old.read_bytes()
        preserve_originals(self.root)
        records, summary = publish(self.root, rows, {}, {})
        self.assertEqual(len(records), 2)
        self.assertEqual(summary["valid_road_and_label_records"], 1)
        self.assertFalse(summary["complete"])
        self.assertEqual((self.root / "raw/legacy_traffic_index.csv").read_bytes(), original)
        with old.open(encoding="utf-8") as stream:
            saved = list(csv.DictReader(stream))
        self.assertEqual(saved[0]["Traffic Index"], "123.40")
        preserve_originals(self.root)
        self.assertEqual((self.root / "raw/legacy_traffic_index.csv").read_bytes(), original)

    def test_queue_comments_validate_ids(self):
        path = self.root / "cities.txt"
        path.write_text('# done\nAlpha, Testland # inline\n# beta__testland\n', encoding="utf-8")
        self.assertEqual(selection(path, {"alpha__testland", "beta__testland"}), {"alpha__testland"})
        path.write_text("unknown__testland", encoding="utf-8")
        with self.assertRaises(ValueError):
            selection(path, {"alpha__testland"})

    def test_atomic_write_retries_transient_locks_and_skips_unchanged_tables(self):
        temporary, target = self.root / "x.tmp", self.root / "x.csv"
        temporary.write_bytes(b"complete")
        original_replace = Path.replace
        calls = []

        def sometimes_locked(path, destination):
            calls.append(path)
            if len(calls) < 3:
                raise PermissionError("sync client holds file")
            return original_replace(path, destination)

        with patch.object(Path, "replace", sometimes_locked), patch("atlus.collect_roads.time.sleep"):
            atomic_replace(temporary, target)
        self.assertEqual(target.read_bytes(), b"complete")
        write_csv(target, [{"value": "1"}], ["value"])
        with patch.object(Path, "replace", side_effect=AssertionError("unchanged table must not be replaced")):
            write_csv(target, [{"value": "1"}], ["value"])

    def test_overpass_rejects_html_partial_and_minor_ways(self):
        self.assertEqual(validate_osm(OSM), "2026-12-01T00:00:00Z")
        for content in [b"<html>error</html>", OSM.replace(b'</osm>', b'<remark>runtime timeout</remark></osm>'),
                        OSM.replace(b'<node id="2" lon="10.001" lat="20.001"/>', b''),
                        OSM.replace(b'secondary_link', b'service'), OSM[:80]]:
            with self.assertRaises(Exception):
                validate_osm(content)

    def test_retry_then_raw_cache_resume_avoids_network(self):
        import requests
        c = city()
        response = type("Response", (), {"content": OSM, "raise_for_status": lambda self: None})()
        with patch("requests.post", side_effect=[requests.ConnectionError("offline"), response]) as post:
            path, receipt = fetch_osm(c, self.root, ["https://example.test/interpreter"], attempts=2, pause=0, backoff=0)
            self.assertEqual(post.call_count, 2)
        with patch("requests.post", side_effect=AssertionError("cache must be used")):
            resumed, same = fetch_osm(c, self.root, ["https://example.test/interpreter"], pause=0)
        self.assertEqual(path, resumed)
        self.assertEqual(receipt, same)
        path.write_bytes(b"<osm")
        with patch("requests.post", return_value=response) as post:
            fetch_osm(c, self.root, ["https://example.test/interpreter"], pause=0)
            self.assertEqual(post.call_count, 1)

    def test_download_is_offline_after_cache_and_preserves_invalid_original(self):
        c = city()
        target = graph_file(self.root / c["graph_file"], highway="service")
        old_hash = file_hash(target)
        raw = self.root / "network.osm"
        raw.write_bytes(OSM)
        receipt = dict(osm_base_utc="2026-12-01T00:00:00Z", retrieved_utc="2026-12-01T01:00:00Z", sha256=file_hash(raw), query="fixture")
        args = argparse.Namespace(endpoint=["https://example.test"], attempts=1, timeout=30, pause=0, backoff=0)
        with patch("atlus.collect_roads.fetch_osm", return_value=(raw, receipt)):
            download_city(self.root, c, self.root / "outputs/road_collection", args, {})
        self.assertEqual(validate_city(target, c, {})["status"], "valid")
        backup = self.root / "raw/road_graph_backups" / old_hash / target.name
        self.assertEqual(file_hash(backup), old_hash)

    def test_valid_download_is_never_rewritten(self):
        c = city()
        target = graph_file(self.root / c["graph_file"])
        digest = file_hash(target)
        with patch("atlus.collect_roads.fetch_osm", side_effect=AssertionError("valid graph must be skipped")):
            download_city(self.root, c, self.root / "work", None, {})
        self.assertEqual(file_hash(target), digest)

    def test_region_selection_distinguishes_eastern_russia(self):
        self.assertEqual(endpoint_region("Russia", "39.7"), "api")
        self.assertEqual(endpoint_region("Russia", "82.9"), "api-as")
        self.assertEqual(endpoint_region("Russia", "49.1"), "api-as")
        self.assertEqual(endpoint_region("Russia", "44.0"), "api")
        self.assertEqual(endpoint_region("Costa Rica", "-84.08"), "api-ca")
        self.assertEqual(endpoint_region("United States", "-122"), "api-na")

    def test_parallel_prefetch_keeps_one_ordered_graph_writer_and_resumes(self):
        rows = [city(f"City {i}, Testland") for i in range(3)]
        write_csv(self.root / "numbeo_traffic_index.csv", rows, ["City", "Traffic Index"])
        world = [dict(id=str(i), city=f"City {i}", city_ascii=f"City {i}", country="Testland", admin_name="", lng="10", lat="20") for i in range(3)]
        write_csv(self.root / "raw/worldcities.csv", world, list(world[0]))
        args = argparse.Namespace(dataset_root=self.root, matches=self.root / "matches.csv", audit_only=False,
                                  cities_file=None, limit=None, fetch_workers=2, endpoint=["https://example.test"],
                                  attempts=1, timeout=10, pause=0, backoff=0, max_consecutive_failures=3)
        writing_threads, published = set(), []
        counter = dict(active=0, maximum=0)
        mutex = threading.Lock()

        def fetch(c, *unused):
            with mutex:
                counter["active"] += 1
                counter["maximum"] = max(counter["active"], counter["maximum"])
            time.sleep(.05)
            with mutex:
                counter["active"] -= 1
            return c["city_id"], {"fixture": True}

        def save(root, c, work, options, cache, prepared=None):
            writing_threads.add(threading.get_ident())
            self.assertEqual(prepared[0], c["city_id"])
            published.append(c["city_id"])
            graph_file(root / c["graph_file"], c["City"])

        with patch("atlus.collect_roads.load_source", return_value=rows), patch("atlus.collect_roads.fetch_osm", side_effect=fetch), patch("atlus.collect_roads.download_city", side_effect=save):
            summary = run(args)
        self.assertEqual(summary["valid_road_records"], 3)
        self.assertEqual(published, [c["city_id"] for c in rows])
        self.assertEqual(writing_threads, {threading.get_ident()})
        self.assertEqual(counter["maximum"], 2)
        with patch("atlus.collect_roads.load_source", return_value=rows), patch("atlus.collect_roads.fetch_osm", side_effect=AssertionError("saved graphs must resume offline")):
            summary = run(args)
        self.assertEqual(summary["valid_road_records"], 3)

    def test_complete_requires_342_valid_graphs_and_supplied_labels(self):
        rows = [city(f"City {i}, Testland") for i in range(342)]
        write_csv(self.root / "numbeo_traffic_index.csv", rows, ["City", "Traffic Index"])
        valid = dict(status="valid", reason="synthetic fixture", nodes=2, edges=1, graph_sha256="a"*64)
        with patch("atlus.collect_roads.validate_city", return_value=valid):
            _, summary = publish(self.root, rows, {}, {})
            self.assertTrue(summary["complete"])
            rows[0]["label_valid"] = False
            _, summary = publish(self.root, rows, {}, {})
            self.assertFalse(summary["complete"])


if __name__ == "__main__":
    unittest.main()
