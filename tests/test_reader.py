"""Reader/validator tests: legal samples load, malformed ones are rejected
with byte offset and reason, and hostile structures cannot hang the parser."""

import threading
import time
import unittest

from mmdb.errors import MMDBError
from mmdb.reader import load
from policy.samples import build_samples


class ValidSampleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = build_samples()

    def test_valid_samples_load(self):
        for name, info in self.samples.items():
            if info["expect"] != "ok":
                continue
            with self.subTest(sample=name):
                parsed = load(info["data"])
                self.assertGreater(len(parsed.entries), 0)
                self.assertEqual(parsed.metadata.binary_format_major, 2)
                self.assertEqual(parsed.metadata.binary_format_minor, 0)

    def test_valid_samples_use_standard_layout(self):
        """The 16 zero bytes sit between the search tree and the data
        section (standard MaxMind DB v2.0 layout)."""
        for name, info in self.samples.items():
            if info["expect"] != "ok":
                continue
            with self.subTest(sample=name):
                data = info["data"]
                parsed = load(data)
                self.assertEqual(parsed.layout, "standard")
                tree_size = parsed.search_tree_size
                self.assertEqual(data[tree_size:tree_size + 16], b"\x00" * 16)

    def test_28bit_records_and_pointer_reuse(self):
        parsed = load(self.samples["valid-v4-28bit"]["data"])
        self.assertEqual(parsed.metadata.record_size, 28)
        self.assertEqual(parsed.metadata.ip_version, 4)
        # pointer reuse actually happened in the data section
        self.assertGreater(parsed.pointer_count, 0)
        records = {plen and prefix: rec for prefix, plen, rec in parsed.entries}
        # 10.0.0.0/16 is one of the canonical A segments
        a_record = records[0x0A000000]
        self.assertEqual(a_record["country"], "CN")
        self.assertEqual(a_record["score"], 85)
        self.assertIs(a_record["active"], True)
        self.assertEqual(a_record["tags"]["segment"], "gold")

    def test_record_sizes(self):
        self.assertEqual(
            load(self.samples["valid-v4-24bit"]["data"]).metadata.record_size, 24)
        self.assertEqual(
            load(self.samples["valid-v4-28bit"]["data"]).metadata.record_size, 28)
        self.assertEqual(
            load(self.samples["valid-v4-32bit"]["data"]).metadata.record_size, 32)

    def test_valid_samples_use_standard_layout(self):
        """16 zero bytes sit between the search tree and the data section."""
        for name, info in self.samples.items():
            if info["expect"] != "ok":
                continue
            with self.subTest(sample=name):
                data = info["data"]
                parsed = load(data)
                self.assertEqual(parsed.layout, "standard")
                tree_size = parsed.search_tree_size
                self.assertEqual(data[tree_size:tree_size + 16], b"\x00" * 16)

    def test_valid_samples_use_standard_layout(self):
        """16 zero bytes separate the search tree from the data section."""
        for name, info in self.samples.items():
            if info["expect"] != "ok":
                continue
            with self.subTest(sample=name):
                data = info["data"]
                parsed = load(data)
                self.assertEqual(parsed.layout, "standard")
                tree_size = parsed.search_tree_size
                self.assertEqual(data[tree_size:tree_size + 16], b"\x00" * 16)

    def test_ipv6_sample(self):
        parsed = load(self.samples["valid-v6-28bit"]["data"])
        self.assertEqual(parsed.metadata.ip_version, 6)
        self.assertEqual(parsed.max_depth, 128)
        prefixes = {prefix for prefix, _, _ in parsed.entries}
        # the IPv4-mapped network ::ffff:10.0.0.0/104 is present
        mapped = (0xFFFF << 32) | 0x0A000000
        self.assertIn(mapped, prefixes)

    def test_valid_samples_use_standard_layout(self):
        """16 zero bytes separate the search tree from the data section."""
        for name, info in self.samples.items():
            if info["expect"] != "ok":
                continue
            with self.subTest(sample=name):
                data = info["data"]
                parsed = load(data)
                self.assertEqual(parsed.layout, "standard")
                tree_size = parsed.search_tree_size
                self.assertEqual(data[tree_size:tree_size + 16], b"\x00" * 16)


class MalformedSampleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = build_samples()

    def test_malformed_samples_rejected_with_offset_and_reason(self):
        for name, info in self.samples.items():
            if info["expect"] != "error":
                continue
            with self.subTest(sample=name):
                with self.assertRaises(MMDBError) as ctx:
                    load(info["data"])
                err = ctx.exception
                self.assertIsInstance(err.offset, int)
                self.assertGreaterEqual(err.offset, 0)
                self.assertLessEqual(err.offset, len(info["data"]))
                self.assertTrue(err.reason)
                self.assertIn(info["reason"], err.reason)

    def test_cycle_reports_node(self):
        with self.assertRaises(MMDBError) as ctx:
            load(self.samples["bad-cycle"]["data"])
        self.assertIn("cycle", ctx.exception.reason)
        self.assertEqual(ctx.exception.offset, 0)

    def test_depth_reports_offset_of_record_slot(self):
        with self.assertRaises(MMDBError) as ctx:
            load(self.samples["bad-depth"]["data"])
        # node 32's left record slot: 32 nodes * 6 bytes (24-bit records)
        self.assertEqual(ctx.exception.offset, 32 * 6)
        self.assertIn("maximum depth", ctx.exception.reason)

    def test_multihop_offset_counts_from_data_section_start(self):
        # one 24-bit node (6 bytes), then the 16 zero separator bytes, then
        # the data section; the offending pointer sits at data offset 3
        with self.assertRaises(MMDBError) as ctx:
            load(self.samples["bad-multihop-pointer"]["data"])
        self.assertEqual(ctx.exception.offset, 6 + 16 + 3)
        self.assertIn("multi-hop", ctx.exception.reason)

    def test_pointer_range_reports_record_slot(self):
        with self.assertRaises(MMDBError) as ctx:
            load(self.samples["bad-pointer-range"]["data"])
        self.assertEqual(ctx.exception.offset, 0)
        self.assertIn("beyond the data section", ctx.exception.reason)

    def test_bad_separator_reports_first_nonzero_separator_byte(self):
        data = self.samples["bad-separator"]["data"]
        tree_size = load(self.samples["valid-v4-28bit"]["data"]).search_tree_size
        with self.assertRaises(MMDBError) as ctx:
            load(data)
        self.assertEqual(ctx.exception.offset, tree_size)
        self.assertIn("separator", ctx.exception.reason)

    def test_truncation_reports_offset(self):
        data = self.samples["bad-truncated-tail"]["data"]
        with self.assertRaises(MMDBError) as ctx:
            load(data)
        self.assertIn("truncat", ctx.exception.reason)
        self.assertLess(ctx.exception.offset, len(data))

    def test_multihop_offset_is_in_standard_layout_coordinates(self):
        # one 24-bit node (6 bytes), 16 zero separator bytes, then the data
        # section; the offending pointer sits at data offset 3
        with self.assertRaises(MMDBError) as ctx:
            load(self.samples["bad-multihop-pointer"]["data"])
        self.assertEqual(ctx.exception.offset, 6 + 16 + 3)
        self.assertIn("multi-hop", ctx.exception.reason)

    def test_pointer_range_reports_record_slot(self):
        with self.assertRaises(MMDBError) as ctx:
            load(self.samples["bad-pointer-range"]["data"])
        self.assertEqual(ctx.exception.offset, 0)
        self.assertIn("beyond the data section", ctx.exception.reason)

    def test_separator_corruption_reports_true_byte(self):
        data = bytearray(self.samples["valid-v4-28bit"]["data"])
        tree_size = load(bytes(data)).search_tree_size
        data[tree_size] = 0x01  # first byte of the 16-byte zero separator
        with self.assertRaises(MMDBError) as ctx:
            load(bytes(data))
        self.assertEqual(ctx.exception.offset, tree_size)
        self.assertIn("separator", ctx.exception.reason)

    def test_hostile_inputs_terminate_quickly(self):
        """Every malformed sample must be rejected promptly (no hangs)."""
        results = {}

        def hammer(name, blob):
            start = time.monotonic()
            try:
                load(blob)
            except MMDBError:
                pass
            results[name] = time.monotonic() - start

        threads = [
            threading.Thread(target=hammer, args=(n, i["data"]))
            for n, i in self.samples.items() if i["expect"] == "error"
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertFalse(any(t.is_alive() for t in threads),
                         "parser hung on a hostile sample")
        for name, elapsed in results.items():
            self.assertLess(elapsed, 5, f"parsing {name} took too long")

    def test_garbage_bytes(self):
        with self.assertRaises(MMDBError):
            load(b"\x00" * 100)
        with self.assertRaises(MMDBError):
            load(b"")
        with self.assertRaises(MMDBError):
            load(b"\xab\xcd\xefMaxMind.com")  # marker only, no separator/metadata

    def test_multihop_offset_is_in_standard_layout_coordinates(self):
        # one 24-bit node (6 bytes), 16 zero separator bytes, then the data
        # section; the offending pointer sits at data offset 3
        with self.assertRaises(MMDBError) as ctx:
            load(self.samples["bad-multihop-pointer"]["data"])
        self.assertEqual(ctx.exception.offset, 6 + 16 + 3)
        self.assertIn("multi-hop", ctx.exception.reason)

    def test_pointer_range_reports_record_slot(self):
        with self.assertRaises(MMDBError) as ctx:
            load(self.samples["bad-pointer-range"]["data"])
        self.assertEqual(ctx.exception.offset, 0)
        self.assertIn("beyond the data section", ctx.exception.reason)

    def test_separator_corruption_reports_true_byte(self):
        data = bytearray(self.samples["valid-v4-28bit"]["data"])
        tree_size = load(bytes(data)).search_tree_size
        data[tree_size] = 0x01  # first byte of the 16-byte zero separator
        with self.assertRaises(MMDBError) as ctx:
            load(bytes(data))
        self.assertEqual(ctx.exception.offset, tree_size)
        self.assertIn("separator", ctx.exception.reason)


if __name__ == "__main__":
    unittest.main()
