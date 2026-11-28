"""The tree hash: sha256 over the sorted "relpath<TAB>sha256-of-file" lines of a folder, which is what a run freezes."""
from __future__ import annotations

import hashlib
import os
import unicodedata

from sai_loop.hashing import file_sha256, frozen_sha256, manifest_text, tree_entries, tree_sha256

from tests.helpers import write


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make(root):
    write(root / "a.txt", "alpha")
    write(root / "sub" / "b.txt", "beta")
    return root


def test_the_tree_hash_is_the_hash_of_its_manifest(tmp_path):
    root = make(tmp_path / "t")
    lines = f"a.txt\t{sha(b'alpha')}\nsub/b.txt\t{sha(b'beta')}\n"
    assert manifest_text(tree_entries(root)) == lines
    assert tree_sha256(root) == sha(lines.encode("utf-8"))


def test_an_empty_folder_hashes_the_empty_manifest(tmp_path):
    (tmp_path / "e").mkdir()
    assert tree_entries(tmp_path / "e") == [] and tree_sha256(tmp_path / "e") == sha(b"")


def test_the_hash_ignores_the_order_files_were_made_in_and_their_times(tmp_path):
    one = make(tmp_path / "one")
    two = tmp_path / "two"
    write(two / "sub" / "b.txt", "beta")
    write(two / "a.txt", "alpha")
    os.utime(two / "a.txt", (1, 1))
    assert tree_sha256(one) == tree_sha256(two)


def test_the_hash_moves_with_content_name_and_extra_files(tmp_path):
    root = make(tmp_path / "t")
    base = tree_sha256(root)
    (root / "a.txt").write_text("alpha!", encoding="utf-8")
    edited = tree_sha256(root)
    (root / "a.txt").write_text("alpha", encoding="utf-8")
    assert edited != base and tree_sha256(root) == base
    (root / "a.txt").rename(root / "c.txt")
    renamed = tree_sha256(root)
    (root / "c.txt").rename(root / "a.txt")
    write(root / "new.txt", "x")
    assert len({base, edited, renamed, tree_sha256(root)}) == 4


def test_only_what_a_file_manager_leaves_behind_is_ignored(tmp_path):
    root = make(tmp_path / "t")
    base = tree_sha256(root)
    write(root / ".DS_Store", "ds")
    write(root / "sub" / ".DS_Store", "ds")
    assert tree_sha256(root) == base
    assert [rel for rel, _ in tree_entries(root)] == ["a.txt", "sub/b.txt"]
    write(root / "__pycache__" / "m.cpython-312.pyc", "x")
    write(root / ".git" / "HEAD", "ref: refs/heads/main")
    assert tree_sha256(root) != base
    assert [rel for rel, _ in tree_entries(root)] == [".git/HEAD", "__pycache__/m.cpython-312.pyc", "a.txt", "sub/b.txt"]


def test_a_symlink_is_hashed_by_its_target_never_followed(tmp_path):
    root = make(tmp_path / "t")
    (root / "link").symlink_to(tmp_path / "nowhere")                 # dangling: still hashable
    entries = dict(tree_entries(root))
    assert entries["link"] == sha(b"symlink:" + str(tmp_path / "nowhere").encode("utf-8"))
    (root / "link").unlink()
    (root / "link").symlink_to(tmp_path / "elsewhere")
    assert dict(tree_entries(root))["link"] != entries["link"]


def test_names_are_normalised_so_a_hash_travels_between_systems(tmp_path):
    composed, decomposed = unicodedata.normalize("NFC", "é.txt"), unicodedata.normalize("NFD", "é.txt")
    one, two = tmp_path / "one", tmp_path / "two"
    write(one / composed, "same")
    write(two / decomposed, "same")
    assert tree_sha256(one) == tree_sha256(two)


def test_a_file_is_frozen_by_its_bytes_and_a_folder_by_its_tree(tmp_path):
    root = make(tmp_path / "t")
    assert file_sha256(root / "a.txt") == sha(b"alpha")
    assert frozen_sha256(root / "a.txt") == sha(b"alpha")
    assert frozen_sha256(root) == tree_sha256(root)


def test_a_large_file_is_read_in_chunks(tmp_path):
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * (3 * (1 << 20) + 5))
    assert file_sha256(big) == sha(b"x" * (3 * (1 << 20) + 5))
