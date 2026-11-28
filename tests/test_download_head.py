"""Tests for the truncated download used by X1.5.

``download_head`` exists because the unaligned English fastText file is 6.6 GB
and nothing loads past the 200k most frequent vectors.  The first version of it
wrote the header without its newline and then spliced from the *body's* first
newline, which silently dropped one vector and left a file the header disagreed
with; gensim then failed with a misleading "unexpected end of input".  These
tests pin the properties that bug broke: the file must be self-consistent, must
load, and must record the number of vectors it actually holds.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

from scripts.download_data import download_head


class _Handler(BaseHTTPRequestHandler):
    payload = b""

    def do_GET(self):  # noqa: N802 - required by BaseHTTPRequestHandler
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()
        self.wfile.write(self.payload)

    def log_message(self, *args):  # silence the test server
        return


@pytest.fixture()
def served():
    handler = type("Handler", (_Handler,), {"payload": b""})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def make_payload(rows: int) -> bytes:
    header = f"1000000 3\n".encode()
    body = b"".join(f"w{index} 0.1 0.2 0.3\n".encode() for index in range(rows))
    return header + body


def test_writes_exactly_the_requested_lines(served, tmp_path):
    server, handler = served
    handler.payload = make_payload(10)
    target = tmp_path / "wiki.xx.vec"
    download_head(f"http://127.0.0.1:{server.server_port}/vec", target, lines=5)

    lines = target.read_bytes().split(b"\n")
    assert lines[0] == b"4 3"  # 5 lines requested = 1 header + 4 vectors
    assert lines[1].split()[0] == b"w0"
    assert lines[4].split()[0] == b"w3"
    assert lines[5] == b""  # trailing newline, nothing else


def test_header_matches_the_vectors_actually_present(served, tmp_path):
    server, handler = served
    handler.payload = make_payload(10)
    target = tmp_path / "wiki.xx.vec"
    download_head(f"http://127.0.0.1:{server.server_port}/vec", target, lines=4)

    raw = target.read_bytes()
    count, dim = raw.split(b"\n", 1)[0].split()
    vectors = [line for line in raw.split(b"\n")[1:] if line]
    assert int(count) == len(vectors)
    assert dim == b"3"


def test_truncated_file_loads_with_gensim(served, tmp_path):
    gensim = pytest.importorskip("gensim")
    server, handler = served
    handler.payload = make_payload(10)
    target = tmp_path / "wiki.xx.vec"
    download_head(f"http://127.0.0.1:{server.server_port}/vec", target, lines=6)

    kv = gensim.models.KeyedVectors.load_word2vec_format(str(target))
    assert len(kv.index_to_key) == 5
    assert kv.vector_size == 3


def test_short_source_is_reported_honestly(served, tmp_path):
    """When the remote file ends early the header must say what was written."""
    server, handler = served
    handler.payload = make_payload(3)
    target = tmp_path / "wiki.xx.vec"
    download_head(f"http://127.0.0.1:{server.server_port}/vec", target, lines=100)

    raw = target.read_bytes()
    count = int(raw.split(b"\n", 1)[0].split()[0])
    assert count == 3


def test_partial_file_is_removed_on_failure(tmp_path):
    """A failed download must not leave a ``.part`` file behind to be mistaken for data."""
    target = tmp_path / "wiki.xx.vec"
    with pytest.raises(RuntimeError):
        download_head("http://127.0.0.1:1/vec", target, lines=5, timeout=2.0)
    assert not target.exists()
    assert not (tmp_path / "wiki.xx.vec.part").exists()


def test_header_without_two_fields_is_rejected(served, tmp_path):
    server, handler = served
    handler.payload = b"not-a-header\nw0 0.1 0.2 0.3\n"
    target = tmp_path / "wiki.xx.vec"
    with pytest.raises(RuntimeError):
        download_head(f"http://127.0.0.1:{server.server_port}/vec", target, lines=2)
    assert not target.exists()
