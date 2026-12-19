import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from langchain_openai import OpenAIEmbeddings
from streamlit.testing.v1 import AppTest

import rag


def test_chunks_preserve_text_offsets_and_overlap():
    cfg = rag.Settings()
    assert cfg.overlap == 53
    text = " ".join(str(i) for i in range(300))
    chunks, warnings = rag.extract([("input.txt", text.encode())], cfg.size, cfg.overlap)
    assert not warnings
    assert [doc.metadata["start_index"] for doc in chunks] == [0, 297, 594, 891]
    assert all(len(doc.page_content) == 350 for doc in chunks[:-1])
    for a, b in zip(chunks, chunks[1:]):
        assert a.page_content[-53:] == b.page_content[:53]
    assert chunks[0].page_content + "".join(doc.page_content[53:] for doc in chunks[1:]) == text


def test_bad_sources_do_not_block_other_files():
    docs, warnings = rag.extract(
        [("a.pdf", b"broken"), ("b.txt", b""), ("c.md", b"ok"), ("d.bin", b"")], 350, 53
    )
    assert len(warnings) == 3
    assert docs[0].metadata["source"] == "c.md"


def test_local_search():
    docs, _ = rag.extract([("a.txt", "Comissão estornada".encode()), ("b.md", b"Algo")], 350, 53)
    assert rag.local_search(docs, "estorno", 3)[0].document == docs[0]
    assert rag.local_search(docs, "comissao", 3)[0].document == docs[0]
    assert not rag.local_search(docs, "inexistente", 3)


def test_chroma_and_openai_offline():
    cfg = rag.Settings()
    vectors = {"a": [0., 1.], "b": [0.6, 0.8], "c": [1., 0.], "d": [-1., 0.]}
    chunks, _ = rag.extract([(x + ".txt", x.encode()) for x in vectors], 350, 53)
    question = "Pergunta de teste"

    def handle(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            assert body["model"] == "text-embedding-3-small"
            values = body["input"]
            if isinstance(values, str):
                values = [values]
            data = [
                {"index": i, "object": "embedding",
                 "embedding": vectors["c"] if text == question else vectors[text]}
                for i, text in enumerate(values)
            ]
            return httpx.Response(200, json={"object": "list", "model": cfg.embedding_model,
                                  "data": data, "usage": {"prompt_tokens": 5, "total_tokens": 5}})
        pytest.fail("Requisição inesperada")

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        embeddings = OpenAIEmbeddings(model=cfg.embedding_model, api_key="test",
                                      check_embedding_ctx_length=False, http_client=http)
        store = rag.build_index(chunks, embeddings)
        try:
            hits = rag.semantic_search(store, question, 3)
            assert [h.document.page_content for h in hits] == ["c", "b", "a"]
            assert [h.score for h in hits] == pytest.approx([1., 0.6, 0.], abs=1e-5)
        finally:
            store.delete_collection()


@pytest.fixture
def codex_run(monkeypatch):
    run = Mock()
    monkeypatch.setattr(rag.shutil, "which", lambda _: "codex.exe")
    monkeypatch.setattr(rag.subprocess, "run", run)
    return run


def evidence():
    docs, _ = rag.extract([(x + ".txt", x.encode()) for x in "abcd"], 350, 53)
    return [rag.Hit(docs[i], 1) for i in (2, 1, 0)]


def test_codex_payload_and_isolation(codex_run, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    question = "Qual é a regra? --help"

    def respond(cmd, **opts):
        assert cmd[-1] == "-" and question not in cmd
        assert "--ephemeral" in cmd and "--no-subagents" in cmd
        assert cmd[cmd.index("--sandbox") + 1] == "read-only"
        assert "shell_tool" in cmd and "unified_exec" in cmd
        assert "OPENAI_API_KEY" not in opts["env"]
        assert not list(Path(opts["cwd"]).iterdir())
        prompt = opts["input"].decode("utf-8")
        assert prompt.startswith(rag.SYSTEM_PROMPT)
        payload = json.loads(prompt.removeprefix(rag.SYSTEM_PROMPT))
        assert payload["pergunta"] == question
        assert [t["texto"] for t in payload["trechos"]] == ["c", "b", "a"]
        assert [t["fonte"] for t in payload["trechos"]] == [1, 2, 3]
        output = Path(cmd[cmd.index("--output-last-message") + 1])
        output.write_text("Resposta válida [1]\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    codex_run.side_effect = respond
    assert rag.generate(rag.Settings(), question, evidence()) == "Resposta válida [1]"
    assert not Path(codex_run.call_args.kwargs["cwd"]).exists()


@pytest.mark.parametrize("failure", ["missing", "timeout", "error", "empty"])
def test_codex_failures(codex_run, monkeypatch, failure):
    if failure == "missing":
        monkeypatch.setattr(rag.shutil, "which", lambda _: None)
    if failure == "timeout":
        codex_run.side_effect = subprocess.TimeoutExpired("codex", 120)
    codex_run.return_value = subprocess.CompletedProcess([], int(failure == "error"))
    with pytest.raises(rag.CodexError):
        rag.generate(rag.Settings(), "Pergunta", evidence())


def test_no_generation_without_evidence(codex_run):
    with pytest.raises(ValueError):
        rag.generate(rag.Settings(), "Pergunta", [])
    codex_run.assert_not_called()


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(rag.Settings, "load", lambda: rag.Settings())
    monkeypatch.setattr(rag, "sources", lambda _: (("teste.txt", b"teste de busca " * 90),))
    return AppTest.from_file(str(rag.ROOT / "app.py"), default_timeout=20)


def test_ui_explore_and_local_search(app):
    app.run()
    app.button(key="Explorar chunks").click().run()
    assert not app.exception and app.selectbox[1].value == 1
    next(b for b in app.button if b.label == "Próximo").click().run()
    assert app.selectbox[1].value == 2
    app.text_input[0].set_value("ausente").run()
    assert app.info
    app.button(key="new").click().run()
    app.chat_input[0].set_value("teste").run()
    assert not app.exception
    assert len(app.session_state["history"][0]["hits"]) == 3
    app.button(key="Configurações").click().run()
    assert not app.exception


def test_generation_requires_separate_click(app, monkeypatch):
    monkeypatch.setattr(rag.Settings, "load", lambda: rag.Settings(openai_key="test"))
    store = Mock()
    docs, _ = rag.extract(rag.sources(None), 350, 53)
    store.similarity_search_with_score.return_value = [(d, 0.1) for d in docs[:3]]
    monkeypatch.setattr(rag, "openai_index", lambda *args: store)
    generate = Mock(return_value="Resposta [1]")
    monkeypatch.setattr(rag, "generate", generate)
    app.run()
    app.chat_input[0].set_value("teste").run()
    assert not app.exception
    assert len(app.session_state["history"][0]["hits"]) == 3
    generate.assert_not_called()
    next(b for b in app.button if b.label == "Gerar resposta").click().run()
    generate.assert_called_once()
    assert app.session_state["history"][0]["answer"] == "Resposta [1]"
    assert app.subheader[-1].value == "Resposta · Codex"
    assert app.text[-1].value == "Resposta [1]"
    app.run()
    generate.assert_called_once()
