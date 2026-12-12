"""The stat signature's bytes are what identity records written by other builds hold."""

import hashlib
import json
import os
import stat

from triton_msl.backend import _toolchain_contract as toolchain


def _reference(root, *, ignore_bytecode=False, exclude_root_names=()):
    """The signature as first published: one ``json.dumps`` row per entry, link then target."""
    digest = hashlib.sha256()

    def feed(*fields):
        digest.update(json.dumps(fields, separators=(",", ":")).encode() + b"\n")

    def fields(status):
        return status.st_size, status.st_mtime_ns, status.st_ctime_ns, status.st_ino, status.st_dev, status.st_mode

    def visit(path, rel, ancestors):
        link = os.lstat(path)
        if stat.S_ISLNK(link.st_mode):
            feed(rel, "symlink", os.readlink(path), *fields(link))
        status = os.stat(path)
        inode = status.st_dev, status.st_ino
        if stat.S_ISDIR(status.st_mode):
            if inode in ancestors:
                feed(rel, "directory-back-edge", ancestors[inode], *fields(status))
                return
            feed(rel, "directory", *fields(status))
            for name in sorted(os.listdir(path)):
                if not rel and name in exclude_root_names:
                    continue
                if ignore_bytecode and (name == "__pycache__" or name.endswith((".pyc", ".pyo"))):
                    continue
                visit(os.path.join(path, name), f"{rel}/{name}" if rel else name, {**ancestors, inode: rel})
        else:
            feed(rel, "file", *fields(status))

    visit(os.path.realpath(root), "", {})
    return digest.hexdigest()


def test_signature_bytes_equal_the_published_encoding(tmp_path):
    root = tmp_path / "root"
    (root / "pkg" / "deep").mkdir(parents=True)
    (root / "site-packages").mkdir()
    (root / "site-packages" / "skipped.py").write_text("x")
    (root / "pkg" / "a.py").write_text("a")
    (root / "pkg" / "a.pyc").write_bytes(b"c")
    (root / "pkg" / "deep" / "b é.txt").write_text("b")
    (root / "pkg" / "deep" / "up").symlink_to(root / "pkg", target_is_directory=True)
    (root / "pkg" / "alias.py").symlink_to("a.py")
    (root / "pkg" / "__pycache__").mkdir()
    for options in ({}, {"ignore_bytecode": True}, {"ignore_bytecode": True, "exclude_root_names": ("site-packages",)}):
        assert toolchain._stat_signature(root, **options) == _reference(root, **options), options
    alias = tmp_path / "alias-root"
    alias.symlink_to(root, target_is_directory=True)
    assert toolchain._stat_signature(alias) == _reference(root)
