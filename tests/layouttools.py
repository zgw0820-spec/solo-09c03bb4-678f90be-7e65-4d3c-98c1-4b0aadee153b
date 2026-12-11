"""Test helpers: an independent spec-layout .mmdb reader and layout tools.

Nothing here imports the project's reader/writer: the spec reader below
follows the MaxMind DB v2.0 specification directly (16 zero bytes between
the search tree and the data section, data-section pointers counted from
the first byte of the data section), so the tests can check the service's
exports the same way a spec-compliant gateway reader would.
"""

MARKER = b"\xab\xcd\xefMaxMind.com"
SEPARATOR_LEN = 16


def _read_size(size, buf, pos):
    if size < 29:
        return size, pos
    if size == 29:
        return 29 + buf[pos], pos + 1
    if size == 30:
        return 285 + int.from_bytes(buf[pos:pos + 2], "big"), pos + 2
    return 65821 + int.from_bytes(buf[pos:pos + 3], "big"), pos + 3


def _decode(buf, pos, data_start):
    """Decode one value; pointers resolve to data_start + offset."""
    ctrl = buf[pos]
    pos += 1
    type_num = ctrl >> 5
    size_bits = ctrl & 0x1F
    if type_num == 1:  # extended type
        type_num = buf[pos] + 7
        pos += 1
    if type_num == 2:  # pointer
        kind = size_bits >> 3
        if kind == 0:
            target = ((size_bits & 7) << 8) | buf[pos]
            pos += 1
        elif kind == 1:
            target = 2048 + (((size_bits & 7) << 16)
                             | int.from_bytes(buf[pos:pos + 2], "big"))
            pos += 2
        elif kind == 2:
            target = 526336 + (((size_bits & 7) << 24)
                               | int.from_bytes(buf[pos:pos + 3], "big"))
            pos += 3
        else:
            target = int.from_bytes(buf[pos:pos + 4], "big")
            pos += 4
        value, _ = _decode(buf, data_start + target, data_start)
        return value, pos
    if type_num == 15:  # boolean
        return size_bits == 1, pos
    size, pos = _read_size(size_bits, buf, pos)
    if type_num == 3:  # utf8_string
        return buf[pos:pos + size].decode("utf-8"), pos + size
    if type_num in (6, 7, 10, 11):  # uint16/32/64/128
        return int.from_bytes(buf[pos:pos + size], "big"), pos + size
    if type_num == 8:  # map
        out = {}
        for _ in range(size):
            key, pos = _decode(buf, pos, data_start)
            value, pos = _decode(buf, pos, data_start)
            out[key] = value
        return out, pos
    if type_num == 12:  # array
        out = []
        for _ in range(size):
            value, pos = _decode(buf, pos, data_start)
            out.append(value)
        return out, pos
    raise ValueError(f"unsupported type {type_num} at offset {pos}")


def read_metadata(blob):
    """Return (metadata_dict, marker_offset), scanning for the tail marker."""
    marker_at = blob.rfind(MARKER)
    assert marker_at >= 0, "metadata tail marker not found"
    meta, _ = _decode(blob, marker_at + len(MARKER), None)
    return meta, marker_at


def search_tree_size_of(blob):
    meta, _ = read_metadata(blob)
    return meta["node_count"] * (meta["record_size"] * 2 // 8)


def _read_record(buf, off, bit, record_size):
    if record_size == 24:
        if bit == 0:
            return int.from_bytes(buf[off:off + 3], "big")
        return int.from_bytes(buf[off + 3:off + 6], "big")
    if record_size == 28:
        mid = buf[off + 3]
        if bit == 0:
            return ((buf[off] << 20) | (buf[off + 1] << 12)
                    | (buf[off + 2] << 4) | (mid >> 4))
        return (((mid & 0xF) << 24) | (buf[off + 4] << 16)
                | (buf[off + 5] << 8) | buf[off + 6])
    if record_size == 32:
        if bit == 0:
            return int.from_bytes(buf[off:off + 4], "big")
        return int.from_bytes(buf[off + 4:off + 8], "big")
    raise ValueError(f"unsupported record size {record_size}")


def spec_lookup(blob, ip_int, depth):
    """Look one address up in ``blob`` exactly per the MaxMind DB v2.0 spec.

    Walks the search tree bit by bit, resolves the record pointer as
    ``record - node_count`` bytes into the data section, which starts right
    after the 16 zero separator bytes that follow the tree.
    """
    meta, _ = read_metadata(blob)
    node_count = meta["node_count"]
    record_size = meta["record_size"]
    node_bytes = record_size * 2 // 8
    data_start = node_count * node_bytes + SEPARATOR_LEN
    node = 0
    for i in range(depth):
        if node >= node_count:
            break
        bit = (ip_int >> (depth - 1 - i)) & 1
        node = _read_record(blob, node * node_bytes, bit, record_size)
    if node == node_count:
        return None
    assert node > node_count, "ran out of address bits inside the tree"
    value, _ = _decode(blob, data_start + (node - node_count), data_start)
    return value


def to_legacy_layout(blob):
    """Rewrite a standard-layout file into the legacy (pre-standardization)
    layout of this service: data section directly after the search tree,
    16 zero bytes between the data section and the metadata.

    Data-section pointers count from the data-section start in both
    layouts, so only the byte blocks move.
    """
    tree_size = search_tree_size_of(blob)
    _, marker_at = read_metadata(blob)
    assert blob[tree_size:tree_size + SEPARATOR_LEN] == b"\x00" * SEPARATOR_LEN
    return (blob[:tree_size]
            + blob[tree_size + SEPARATOR_LEN:marker_at]
            + b"\x00" * SEPARATOR_LEN
            + blob[marker_at:])
