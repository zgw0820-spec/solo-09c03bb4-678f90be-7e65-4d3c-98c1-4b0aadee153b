"""Layout tests: exports follow the standard MaxMind DB v2.0 layout
(search tree, 16 zero bytes, data section, metadata tail marker; data
pointers count from the data-section start), a spec-compliant reader
reproduces the service's lookups network by network, legacy-layout exports
of the previous service version still import with identical results, and
corrupt files are rejected with the offset of their genuinely bad byte."""

import ipaddress
import json
import os
import unittest

from mmdb.encoder import MARKER, SEPARATOR_LEN, encode_pointer, encode_simple, pack_header
from mmdb.errors import MMDBError
from mmdb.reader import load
from mmdb.writer import export_mmdb, pack_node
from policy.samples import build_samples
from policy.store import Store
from policy.trie import combined_view

try:
    from layouttools import read_metadata, spec_lookup, to_legacy_layout
except ImportError:  # pragma: no cover - package-style test invocation
    from tests.layouttools import read_metadata, spec_lookup, to_legacy_layout

SAMPLES_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "samples"))

V4_PROBES = ("10.0.0.1", "10.1.2.3", "10.2.3.4", "192.168.0.7",
             "203.0.113.9", "8.8.8.8", "0.0.0.0", "255.255.255.255")


def export_of(store, vid):
    """Export a version exactly the way the HTTP export handler does."""
    version = store.get(vid)
    root, depth, ip_version = combined_view(version.ipv4, version.ipv6)
    return b"".join(export_mmdb(
        root,
        max_depth=depth,
        ip_version=ip_version,
        database_type="PolicyLibrary",
        description="layout test",
        build_epoch=1_700_000_000,
    ))


def stocked_store():
    store = Store()
    store.revise("ipv4", [
        {"op": "replace", "cidr": "10.0.0.0/8",
         "record": {"plan": "gold", "score": 85, "tags": {"region": "cn-north"}}},
        {"op": "replace", "cidr": "10.1.0.0/16",
         "record": {"plan": "gold", "score": 91, "tags": {"region": "cn-north"}}},
        {"op": "replace", "cidr": "192.168.0.0/24",
         "record": {"plan": "gold", "score": 85, "tags": {"region": "cn-north"}}},
        {"op": "replace", "cidr": "203.0.113.0/24",
         "record": {"plan": "bronze", "score": 10, "tags": {"region": "us-west"}}},
    ], description="v4 batch")
    store.revise("ipv6", [
        {"op": "replace", "cidr": "2001:db8::/32", "record": {"plan": "v6"}},
        {"op": "replace", "cidr": "2001:db8:dead::/48", "record": {"plan": "v6-dead"}},
    ], description="v6 batch")
    return store


class StandardLayoutStructureTest(unittest.TestCase):
    """The exported bytes follow the spec layout, checked independently of
    the project's own reader."""

    def test_export_layout_structure(self):
        store = stocked_store()
        blob = export_of(store, 1)
        meta, marker_at = read_metadata(blob)
        tree_size = meta["node_count"] * (meta["record_size"] * 2 // 8)
        # 16 zero bytes sit between the search tree and the data section
        self.assertEqual(blob[tree_size:tree_size + SEPARATOR_LEN],
                         b"\x00" * SEPARATOR_LEN)
        # the data section begins right after the separator and the
        # metadata tail marker directly follows the data section
        self.assertGreater(marker_at, tree_size + SEPARATOR_LEN)
        self.assertEqual(blob[marker_at:marker_at + len(MARKER)], MARKER)
        self.assertEqual(load(blob).layout, "standard")

    def test_valid_samples_use_standard_layout(self):
        for name, info in build_samples().items():
            if info["expect"] != "ok":
                continue
            with self.subTest(sample=name):
                data = info["data"]
                parsed = load(data)
                self.assertEqual(parsed.layout, "standard")
                tree_size = parsed.search_tree_size
                self.assertEqual(data[tree_size:tree_size + SEPARATOR_LEN],
                                 b"\x00" * SEPARATOR_LEN)


class SpecReaderConsistencyTest(unittest.TestCase):
    """A spec-compliant gateway reader must read back, network by network,
    exactly what the service answers for the same version."""

    def test_spec_reader_matches_service_lookups_ipv4(self):
        store = stocked_store()
        blob = export_of(store, 1)  # IPv4-only version -> 32-bit tree
        for ip in V4_PROBES:
            expected = store.lookup(1, ip)["record"]
            got = spec_lookup(blob, int(ipaddress.IPv4Address(ip)), 32)
            self.assertEqual(got, expected, ip)

    def test_spec_reader_matches_service_lookups_combined(self):
        store = stocked_store()
        blob = export_of(store, 2)  # mixed version -> 128-bit tree
        # IPv4 addresses are looked up through the mapped prefix, exactly
        # like a gateway holding an IPv6 database does
        for ip in V4_PROBES:
            expected = store.lookup(2, ip)["record"]
            mapped = (0xFFFF << 32) | int(ipaddress.IPv4Address(ip))
            self.assertEqual(spec_lookup(blob, mapped, 128), expected, ip)
        for ip in ("2001:db8::1", "2001:db8:dead::beef", "2001:db8:ffff::1",
                   "2001:db9::1", "::1"):
            expected = store.lookup(2, ip)["record"]
            got = spec_lookup(blob, int(ipaddress.IPv6Address(ip)), 128)
            self.assertEqual(got, expected, ip)

    def test_empty_version_export_reads_empty(self):
        store = Store()
        blob = export_of(store, 0)
        self.assertIsNone(spec_lookup(blob, int(ipaddress.IPv4Address("10.0.0.1")), 32))
        self.assertEqual(load(blob).entries, [])

    def test_samples_readable_by_spec_reader(self):
        for name, info in build_samples().items():
            if info["expect"] != "ok":
                continue
            with self.subTest(sample=name):
                data = info["data"]
                parsed = load(data)
                depth = 32 if parsed.metadata.ip_version == 4 else 128
                for prefix, plen, record in parsed.entries:
                    got = spec_lookup(data, prefix, depth)
                    self.assertEqual(got, record, f"{name}: {prefix:x}/{plen}")
                # an address outside every network reads as empty
                outsider = 0x01020304 if depth == 32 else (0x20010DB9 << 96)
                self.assertIsNone(spec_lookup(data, outsider, depth))


class LegacyLayoutCompatTest(unittest.TestCase):
    """Files exported by the previous service version (data section before
    the 16 zero bytes) must still import with unchanged lookup results."""

    def test_legacy_exports_import_with_same_entries(self):
        for name, info in build_samples().items():
            if info["expect"] != "ok":
                continue
            with self.subTest(sample=name):
                legacy = to_legacy_layout(info["data"])
                standard = load(info["data"])
                parsed = load(legacy)
                self.assertEqual(parsed.layout, "legacy")
                self.assertEqual(parsed.entries, standard.entries)
                self.assertEqual(parsed.metadata, standard.metadata)

    def test_legacy_empty_database(self):
        blob = export_of(Store(), 0)
        parsed = load(to_legacy_layout(blob))
        self.assertEqual(parsed.entries, [])

    def test_legacy_lookup_results_unchanged(self):
        standard_blob = build_samples()["valid-v4-28bit"]["data"]
        store = Store()
        v_std, summary = store.import_mmdb(standard_blob)
        self.assertEqual(summary["layout"], "standard")
        v_leg, summary = store.import_mmdb(to_legacy_layout(standard_blob))
        self.assertEqual(summary["layout"], "legacy")
        for ip in V4_PROBES:
            self.assertEqual(store.lookup(v_std.vid, ip)["record"],
                             store.lookup(v_leg.vid, ip)["record"], ip)


def _meta(node_count, record_size, ip_version):
    return {
        "binary_format_major_version": 2,
        "binary_format_minor_version": 0,
        "build_epoch": 1_700_000_000,
        "database_type": "Test",
        "description": {"en": "layout test"},
        "ip_version": ip_version,
        "languages": ["en"],
        "node_count": node_count,
        "record_size": record_size,
    }


def _legacy_blob(tree, data, meta):
    return tree + data + b"\x00" * SEPARATOR_LEN + MARKER + encode_simple(meta)


class CorruptLayoutAttributionTest(unittest.TestCase):
    """A corrupt file must be reported at its genuinely bad byte, not at an
    offset produced by parsing it under the other layout."""

    def test_standard_separator_corruption_reports_true_byte(self):
        blob = bytearray(build_samples()["valid-v4-28bit"]["data"])
        tree_size = load(bytes(blob)).search_tree_size
        blob[tree_size] = 0x01  # first byte of the standard separator
        with self.assertRaises(MMDBError) as ctx:
            load(bytes(blob))
        self.assertEqual(ctx.exception.offset, tree_size)
        self.assertIn("separator", ctx.exception.reason)

    def test_legacy_separator_corruption_reports_true_byte(self):
        legacy = bytearray(to_legacy_layout(build_samples()["valid-v4-28bit"]["data"]))
        sep_at = bytes(legacy).rfind(MARKER) - SEPARATOR_LEN
        legacy[sep_at] = 0x01  # first byte of the legacy separator
        with self.assertRaises(MMDBError) as ctx:
            load(bytes(legacy))
        self.assertEqual(ctx.exception.offset, sep_at)
        self.assertIn("separator", ctx.exception.reason)

    def test_legacy_multihop_reports_offset_in_legacy_coordinates(self):
        # one-node tree (6 bytes), data section directly after the tree:
        # the offending second-hop pointer sits at data offset 3
        blob = _legacy_blob(pack_node(2, 1, 24),
                            b"\x00" + encode_pointer(3) + encode_pointer(1),
                            _meta(1, 24, 4))
        with self.assertRaises(MMDBError) as ctx:
            load(blob)
        self.assertEqual(ctx.exception.offset, 6 + 3)
        self.assertIn("multi-hop", ctx.exception.reason)

    def test_legacy_pointer_range_reports_record_slot(self):
        blob = _legacy_blob(pack_node(1 + 100, 1, 24),
                            pack_header(3, 1) + b"x",
                            _meta(1, 24, 4))
        with self.assertRaises(MMDBError) as ctx:
            load(blob)
        self.assertEqual(ctx.exception.offset, 0)
        self.assertIn("beyond the data section", ctx.exception.reason)

    def test_legacy_truncated_tail_reports_truncation(self):
        legacy = to_legacy_layout(build_samples()["valid-v4-28bit"]["data"])
        with self.assertRaises(MMDBError) as ctx:
            load(legacy[:-7])
        self.assertIn("truncat", ctx.exception.reason)
        self.assertLess(ctx.exception.offset, len(legacy) - 7)


class ShippedSamplesSyncTest(unittest.TestCase):
    """The files under samples/ must be the regenerated standard-layout
    output of scripts/make_samples.py."""

    def test_disk_samples_match_generator(self):
        for name, info in build_samples().items():
            path = os.path.join(SAMPLES_DIR, f"{name}.mmdb")
            self.assertTrue(os.path.exists(path),
                            f"{path} missing - run scripts/make_samples.py")
            with open(path, "rb") as fh:
                self.assertEqual(fh.read(), info["data"],
                                 f"{name}.mmdb is stale - run "
                                 "scripts/make_samples.py")

    def test_manifest_matches_generator(self):
        with open(os.path.join(SAMPLES_DIR, "manifest.json"), "rb") as fh:
            entries = {s["name"]: s for s in json.load(fh)["samples"]}
        self.assertEqual(set(entries), set(build_samples()))
        for name, info in build_samples().items():
            with self.subTest(sample=name):
                entry = entries[name]
                self.assertEqual(entry["size"], len(info["data"]))
                self.assertEqual(entry["expect"], info["expect"])
                self.assertEqual(entry["reason_substring"], info["reason"])


if __name__ == "__main__":
    unittest.main()
