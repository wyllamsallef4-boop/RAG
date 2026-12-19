"""Regressões dos controles de entrada e da execução do Codex."""

import os
from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfWriter

import ingestion
import rag


def test_only_supported_extensions_are_read(tmp_path, monkeypatch):
    (tmp_path / "notas.TXT").write_bytes(b"ok")
    (tmp_path / "ignorar.bin").write_bytes(b"arquivo")
    original = ingestion._read
    opened = []

    def record(path, *args):
        opened.append(path.name)
        return original(path, *args)

    monkeypatch.setattr(ingestion, "_read", record)
    files, warnings = ingestion.sources(tmp_path)
    assert not warnings and files == (("notas.TXT", b"ok"),)
    assert opened == ["notas.TXT"]


def test_hardlinks_ignored(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    other = tmp_path / "other.txt"
    other.write_bytes(b"teste")
    (folder / "atalho.txt").hardlink_to(other)
    files, warnings = ingestion.sources(folder)
    assert not files and warnings


def test_reparse_points_and_symlinks(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import stat

    assert ingestion._linked(SimpleNamespace(st_mode=stat.S_IFLNK))
    assert ingestion._linked(SimpleNamespace(
        st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
    ))
    folder = tmp_path / "docs"
    folder.mkdir()
    link = folder / "pasta"
    link.mkdir()
    (link / "doc.txt").write_bytes(b"texto")
    actual = ingestion._linked
    inode = link.lstat().st_ino
    monkeypatch.setattr(ingestion, "_linked", lambda info: info.st_ino == inode or actual(info))
    files, warnings = ingestion.sources(folder)
    assert not files and warnings
    with pytest.raises(ValueError):
        ingestion.sources(link)


def test_containment_and_identity_before_read(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    outside = tmp_path / "arquivo.txt"
    outside.write_bytes(b"texto")
    other = folder / "novo.txt"
    other.write_bytes(b"teste")
    with pytest.raises(ValueError):
        ingestion._read(outside, outside.lstat(), folder.resolve(), 20)
    with pytest.raises(ValueError):
        ingestion._read(other, outside.lstat(), folder.resolve(), 20)


@pytest.mark.parametrize(("limit", "cap", "expected"), [
    ("MAX_FILE_BYTES", 3, 0),
    ("MAX_BATCH_BYTES", 7, 1),
    ("MAX_FILES", 1, 1),
])
def test_batch_limits(tmp_path, monkeypatch, limit, cap, expected):
    for name in ("a.md", "b.txt"):
        (tmp_path / name).write_bytes(b"text")
    monkeypatch.setattr(ingestion, limit, cap)
    files, warnings = ingestion.sources(tmp_path)
    assert len(files) == expected and warnings


def test_pdf_page_limit(monkeypatch):
    monkeypatch.setattr(ingestion, "MAX_PAGES", 1)
    writer = PdfWriter()
    for _ in range(2):
        writer.add_blank_page(72, 72)
    data = BytesIO()
    writer.write(data)
    chunks, warnings = ingestion.extract([("teste.pdf", data.getvalue())], 350, 53)
    assert not chunks and "limite de 1" in warnings[0]


@pytest.mark.parametrize("limit", ["MAX_TEXT", "MAX_CHUNKS"])
def test_extraction_budget(monkeypatch, limit):
    monkeypatch.setattr(ingestion, limit, 1)
    chunks, warnings = ingestion.extract([("notas.txt", b"um dois tres")], 4, 1)
    assert not chunks and warnings


def test_cli_blocks_relative_paths_and_project_binaries(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "ROOT", tmp_path)
    name = "codex.exe" if os.name == "nt" else "codex"
    exe = tmp_path / name
    exe.write_bytes(b"teste")
    exe.chmod(0o700)
    assert rag.codex_executable(str(exe)) is None
    assert rag.codex_executable(str(Path("bin") / name)) is None
    assert rag.codex_executable("programa") is None


def test_cli_environment_is_allowlisted(monkeypatch):
    monkeypatch.setenv("CUSTOM_TOKEN", "teste")
    monkeypatch.setenv("OPENAI_API_KEY", "teste")
    assert not {"CUSTOM_TOKEN", "OPENAI_API_KEY", "PATH"}.intersection(rag._cli_env())
