"""Leitura limitada de documentos locais, sem seguir links."""

import os
import stat
from io import BytesIO
from pathlib import Path

from langchain_text_splitters import CharacterTextSplitter
from pypdf import PdfReader

ALLOWED = {".pdf", ".md", ".txt"}
MAX_ENTRIES = 1000
MAX_DEPTH = 10
MAX_FILES = 50
MAX_FILE_BYTES = 8 * 1024**2
MAX_BATCH_BYTES = 32 * 1024**2
MAX_PAGES = 200
MAX_TEXT = 1_000_000
MAX_CHUNKS = 4000


def _linked(info):
    # Inclui junções e outros pontos de reanálise no Windows.
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _read(path, original, root, limit):
    if original.st_size > limit:
        raise ValueError("O arquivo excede o limite de tamanho por arquivo ou lote.")
    if not path.resolve(strict=True).is_relative_to(root) or original.st_nlink != 1:
        raise ValueError("O arquivo precisa estar em docs/ e não pode ser um link.")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        # Compare o arquivo aberto com o inspecionado antes de ler seu conteúdo.
        current = os.fstat(stream.fileno())
        if (not stat.S_ISREG(current.st_mode) or not os.path.samestat(current, original)
                or current.st_nlink != 1 or not path.resolve(strict=True).is_relative_to(root)):
            raise ValueError("O arquivo mudou durante a leitura.")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("O tamanho do arquivo excedeu o limite.")
        return data


def sources(directory: Path):
    if not directory.exists():
        return (), []
    if _linked(directory.lstat()) or not directory.is_dir():
        raise ValueError("Use uma pasta docs/ local, sem links.")
    root = directory.resolve(strict=True)
    pending = [(root, 0)]
    files, warnings = [], []
    entries = total = 0
    while pending:
        folder, depth = pending.pop()
        if _linked(folder.lstat()) or not folder.resolve(strict=True).is_relative_to(root):
            raise ValueError("O diretório de origem mudou durante a leitura.")
        with os.scandir(folder) as items:
            for item in items:
                entries += 1
                if entries > MAX_ENTRIES:
                    raise ValueError("A pasta docs/ excedeu o limite de entradas.")
                path = Path(item.path)
                name = path.relative_to(root).as_posix()
                try:
                    info = path.lstat()
                    if _linked(info):
                        warnings.append(f"Link ignorado em docs/ ({name}).")
                    elif stat.S_ISDIR(info.st_mode):
                        if depth >= MAX_DEPTH:
                            warnings.append(f"Subpasta muito profunda ignorada ({name}).")
                        else:
                            pending.append((path, depth + 1))
                    elif stat.S_ISREG(info.st_mode) and path.suffix.lower() in ALLOWED:
                        if len(files) == MAX_FILES:
                            warnings.append(f"Limite de {MAX_FILES} documentos atingido.")
                            return tuple(sorted(files)), warnings
                        data = _read(path, info, root, min(MAX_FILE_BYTES, MAX_BATCH_BYTES - total))
                        total += len(data)
                        files.append((name, data))
                except ValueError as exc:
                    warnings.append(f"{name} ignorado. {exc}")
                except OSError:
                    warnings.append(f"Não foi possível ler {name}.")
    return tuple(sorted(files)), warnings


def _pages(name, content):
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(content))
        if int(reader.root_object["/Pages"]["/Count"]) > MAX_PAGES or len(reader.pages) > MAX_PAGES:
            raise ValueError("Limite de páginas excedido.")
        for page in reader.pages:
            yield page.extract_text()
    elif suffix in ALLOWED:
        yield content.decode("utf-8-sig")
    else:
        raise ValueError("Formato incompatível.")


def extract(files, size: int, overlap: int):
    if not 0 <= overlap < size:
        raise ValueError("Divisão de texto inválida.")
    splitter = CharacterTextSplitter(
        separator="", chunk_size=size, chunk_overlap=overlap,
        strip_whitespace=False, add_start_index=True,
    )
    chunks, warnings = [], []
    total = 0
    for name, content in files:
        number = 0
        try:
            for number, page in enumerate(_pages(name, content), 1):
                total += len(page or "")
                if total > MAX_TEXT:
                    return chunks, warnings + [f"Limite de texto atingido em {name}. Base parcial."]
                text = " ".join((page or "").replace("ﬁ", "fi").replace("ﬂ", "fl").split())
                if not text:
                    warnings.append(f"{name}, página {number}, sem texto extraível.")
                    continue
                # Verifique a quantidade antes de materializar os chunks da página.
                count = 1 + (max(0, len(text) - size) + size - overlap - 1) // (size - overlap)
                if len(chunks) + count > MAX_CHUNKS:
                    return chunks, warnings + [f"Limite de chunks atingido em {name}. Base parcial."]
                for doc in splitter.create_documents([text], [{"source": name, "page": number}]):
                    doc.metadata["number"] = len(chunks) + 1
                    doc.id = f"chunk-{len(chunks) + 1}"
                    chunks.append(doc)
            if not number:
                warnings.append(f"{name} não tem páginas.")
        except Exception:
            warnings.append(f"Falha ao ler {name}. Confira o formato e o limite de {MAX_PAGES} páginas.")
    return chunks, warnings
