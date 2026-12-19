"""Interface local do assistente interno da Xperiun."""

import base64
import hashlib
from collections import Counter
from html import escape

import streamlit as st

import ingestion
import rag

st.set_page_config(page_title="Xperiun · Assistente interno", page_icon=":material/layers:",
                   layout="wide", initial_sidebar_state="expanded")
if (st.get_option("server.address") != "127.0.0.1"
        or not st.get_option("server.enableCORS")
        or not st.get_option("server.enableXsrfProtection")):
    st.error("Use o servidor local em 127.0.0.1 com as proteções CORS e XSRF ativas.")
    st.stop()

st.html(rag.ROOT / "style.css")
state = st.session_state
state.setdefault("page", "Chat")
state.setdefault("history", [])
state.setdefault("current", None)


@st.cache_data(show_spinner=False, max_entries=2)
def load_chunks(files, size, overlap):
    return rag.extract(files, size, overlap)


@st.cache_resource(show_spinner=False, max_entries=1)
def index(version, model, credential_id, _chunks, _key):
    return rag.openai_index(_chunks, model, _key)


def navigate(page, current=None):
    state.page = page
    state.current = current


def show_error(exc, provider):
    status = getattr(exc, "status_code", None)
    message = {
        401: "Confira a chave no arquivo .env.",
        403: "Verifique as permissões da conta.",
        404: "Confira o acesso ao modelo configurado.",
        429: "Confira a cota ou tente novamente em alguns instantes.",
    }.get(status, "Confira a conexão, o modelo e as credenciais. Tente novamente.")
    st.error(f"Falha na integração com {provider}. {message}")


try:
    cfg = rag.Settings.load()
    files, source_warnings = rag.sources(rag.ROOT / "docs")
    chunks, read_warnings = load_chunks(files, cfg.size, cfg.overlap)
    warnings = source_warnings + read_warnings
except (OSError, ValueError, RuntimeError):
    st.error("Confira as permissões e os limites de docs/ e a configuração do arquivo .env.")
    st.stop()

counts = Counter(doc.metadata["source"] for doc in chunks)
version = hashlib.sha256(b"".join(
    hashlib.sha256(name.encode()).digest() + hashlib.sha256(content).digest()
    for name, content in files
) + f"langchain-memory:{cfg.size}:{cfg.overlap}".encode()).hexdigest()
if state.get("version") != version:
    state.update(version=version, history=[], current=None)

def illustration(svg):
    data = base64.b64encode(svg.encode()).decode()
    return f'<img alt="" src="data:image/svg+xml;base64,{data}">'


with st.sidebar:
    logo = """
        <svg xmlns="http://www.w3.org/2000/svg" width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
        <rect width="34" height="34" rx="10" fill="#6742D9"/>
        <path d="M6 7h7l15 20h-7zM6 27l7-9 3.5 4.5L13 27z" fill="white"/>
        <path d="M18 11.5L21.5 7H28l-6.5 9z" fill="#CDC0FF"/></svg>
        """
    st.html(f'<div class="brand">{illustration(logo)}Xperiun</div>')
    st.button("Nova conversa", icon=":material/add:", type="primary", width="stretch",
              on_click=navigate, args=("Chat",), key="new")
    with st.container(key="menu"):
        for page, icon in [("Chat", "chat_bubble"), ("Explorar chunks", "layers"),
                           ("Configurações", "tune")]:
            st.button(page, icon=f":material/{icon}:", width="stretch",
                      on_click=navigate, args=(page, state.current),
                      key="active" if state.page == page else page)
    st.html('<div class="eyebrow recent">Consultas recentes</div>')
    if not state.history:
        st.caption("Suas consultas aparecerão aqui.")
    for i in reversed(range(len(state.history))):
        question = state.history[i]["question"]
        label = question.replace("[", "［").replace("]", "］").replace("<", "‹")
        st.button(label[:29] + ("…" if len(label) > 29 else ""),
                  key=f"history_{i}", width="stretch", on_click=navigate,
                  args=("Chat", i), help=label)
    st.html(f"""<div class="library"><span class="dot"></span> Base de conhecimento
        <div>{len(counts)} documentos &nbsp;·&nbsp; {len(chunks)} chunks</div></div>""")

if warnings:
    with st.expander(f"Avisos de leitura ({len(warnings)})", expanded=True):
        for warning in warnings:
            st.text(warning)


def configuration():
    st.title("Configurações")
    st.write("Configure a busca no .env e entre no Codex CLI com sua conta.")
    with st.container(border=True):
        st.subheader("Processamento local")
        st.write(f"{len(counts)} documentos · {len(chunks)} chunks · até {cfg.size} caracteres")
        st.write(f"Sobreposição de {cfg.overlap_percent}% ({cfg.overlap} caracteres) na mesma página.")
        st.write(f"Até {cfg.k} resultados por pergunta. O índice do LangChain fica em memória.")
    with st.container(border=True):
        st.subheader("Proteções de acesso e leitura")
        st.caption("Acesso local em 127.0.0.1 · CORS e XSRF ativos")
        st.write("Apenas PDF, TXT e Markdown da pasta docs/. Links e atalhos são ignorados.")
        st.caption(f"Até {ingestion.MAX_FILES} arquivos · {ingestion.MAX_FILE_BYTES // 2**20} MiB "
                   f"por arquivo · {ingestion.MAX_BATCH_BYTES // 2**20} MiB por lote · "
                   f"{ingestion.MAX_PAGES} páginas por PDF · {ingestion.MAX_CHUNKS} chunks")
    with st.container(border=True):
        st.subheader("Busca semântica")
        st.write(cfg.embedding_model)
        st.caption(f"OPENAI_API_KEY · {'Chave preenchida' if cfg.openai_key else 'Chave pendente'}")
        st.write("Na primeira busca, a OpenAI recebe os trechos para criar os embeddings. "
                 "Cada nova consulta envia a pergunta para comparação por similaridade de cosseno.")
    with st.container(border=True):
        st.subheader("Geração da resposta · Codex")
        installed = rag.codex_executable(cfg.codex_cli) is not None
        st.caption(f"Codex CLI · {'Encontrado' if installed else 'Não encontrado'} · "
                   f"Tempo limite de {cfg.codex_timeout} segundos")
        st.write("Ao clicar em Gerar resposta, o Codex recebe as instruções abaixo, a pergunta "
                 "e os trechos exibidos com suas referências. Cada consulta usa uma sessão independente.")
        st.caption("Para verificar a autenticação, execute codex login status no terminal.")
    with st.expander("Ver instrução do sistema"):
        st.text(rag.SYSTEM_PROMPT)


def chunk_view(doc, rank=None, score=None):
    meta = doc.metadata
    start = meta["start_index"]
    label = f'<b>[{rank}]</b> ' if rank else ""
    detail = score or f"Caracteres {start + 1}–{start + len(doc.page_content)}"
    st.html(f"""<article class="chunk">
        <div>{label}{escape(meta['source'])} &nbsp;·&nbsp; pág. {meta['page']}</div>
        <p>{escape(doc.page_content)}</p>
        <footer>Chunk #{meta['number']:03} &nbsp;·&nbsp; {len(doc.page_content)} caracteres
        <span>{detail}</span></footer></article>""")


def explore():
    st.title("Explorar chunks")
    st.write(f"{len(chunks)} chunks em {len(counts)} documentos. Cada trecho tem até "
             f"{cfg.size} caracteres e compartilha {cfg.overlap} com o próximo na mesma página.")
    if not chunks:
        return
    source = st.selectbox("Documento", [None, *counts],
                          format_func=lambda s: f"{s}  ({counts[s]})" if s else "Todos os documentos")
    query = st.text_input("Filtrar trechos", placeholder="Digite uma palavra ou expressão")
    visible = {doc.metadata["number"]: doc for doc in chunks
               if (not source or doc.metadata["source"] == source)
               and query.strip().casefold() in doc.page_content.casefold()}
    if not visible:
        st.info("Nenhum trecho corresponde ao filtro.")
        return
    ids = list(visible)
    if state.get("selected") not in ids:
        state.selected = ids[0]
    choice = st.selectbox(f"Selecionar chunk · {len(ids)} disponíveis", ids, key="selected",
                          format_func=lambda i: f"#{i:03}  ·  {visible[i].page_content[:65]}…")
    pos = ids.index(choice)
    chunk_view(visible[choice])
    with st.container(horizontal=True):
        for label, step in [("Anterior", -1), ("Próximo", 1)]:
            target = pos + step
            valid = 0 <= target < len(ids)
            st.button(label, disabled=not valid, on_click=state.update,
                      kwargs={"selected": ids[target] if valid else choice})


def search(question, semantic):
    if not question.strip():
        st.warning("Digite uma pergunta.")
        return
    if semantic and not cfg.openai_key:
        st.info("Preencha OPENAI_API_KEY em .env para usar a busca semântica.")
        return
    if semantic:
        try:
            with st.spinner("Calculando a similaridade dos trechos…"):
                key_id = hashlib.sha256(cfg.openai_key.encode()).hexdigest()
                store = index(version, cfg.embedding_model, key_id, chunks, cfg.openai_key)
                hits = rag.semantic_search(store, question, min(cfg.k, len(chunks)))
        except Exception as exc:
            show_error(exc, "OpenAI ou índice local")
            return
    else:
        hits = rag.local_search(chunks, question, cfg.k)
    state.history.append(dict(question=question, semantic=semantic, hits=hits, answer=None))
    state.current = len(state.history) - 1
    st.rerun()


def show_results(item):
    st.html(f'<h2 class="query">{escape(item["question"])}</h2>')
    mode = "Busca semântica" if item["semantic"] else "Busca por palavras"
    hits = item["hits"]
    st.caption(f"{mode}  ·  {len(hits)} trechos encontrados")
    for i, hit in enumerate(hits, 1):
        score = f"Cosseno {hit.score:.3f}" if item["semantic"] else f"Relevância {hit.score:.2f}"
        chunk_view(hit.document, i, score.replace(".", ","))
    if not hits:
        st.info("Não encontrei essa informação. Tente outros termos ou a busca semântica.")
        return
    if not item["semantic"]:
        st.caption("Para gerar uma resposta com o Codex, refaça a consulta no modo semântico.")
        return
    if not item["answer"]:
        if st.button("Gerar resposta", type="primary", icon=":material/auto_awesome:"):
            try:
                with st.spinner("Consultando o Codex…"):
                    item["answer"] = rag.generate(cfg, item["question"], hits)
                st.rerun()
            except rag.CodexError as exc:
                st.error(str(exc))
    else:
        with st.container(border=True):
            st.subheader("Resposta · Codex")
            st.text(item["answer"])


def chat():
    if not chunks:
        st.info("Adicione documentos com texto à pasta docs/ para começar.")
        return
    empty = state.current is None
    if empty:
        graphic = (rag.ROOT / "layers.svg").read_text(encoding="utf-8")
        st.html(f"""<div class="hero">{illustration(graphic)}
          <h1>Como posso ajudar?</h1>
          <p>Consulte contratos, políticas e regras internas da Xperiun.</p></div>""")
    else:
        show_results(state.history[state.current])
    with st.container(key="composer"):
        question = st.chat_input("Faça uma pergunta sobre os documentos…", max_chars=2000)
        with st.container(horizontal=True, vertical_alignment="center"):
            if "mode" not in state:
                state.mode = "Semântica" if cfg.openai_key else "Por palavras"
            mode = st.segmented_control("Modo de busca", ["Por palavras", "Semântica"],
                                        key="mode", label_visibility="collapsed",
                                        required=True)
            st.caption(f"Até {cfg.k} trechos")
    semantic = mode == "Semântica"
    if semantic and not cfg.openai_key:
        st.info("Preencha OPENAI_API_KEY no .env para ativar a busca semântica.")
    if question:
        search(question, semantic)
    if empty:
        st.html('<div class="eyebrow suggestions">Sugestões de perguntas</div>')
        prompts = [
            ("Fornecedores", "business_center", "Com que antecedência o fornecedor deve comunicar o reajuste?"),
            ("Vendas", "trending_up", "Como funciona o estorno de comissão?"),
            ("Trabalho", "badge", "Quantos dias devo comparecer presencialmente ao escritório?"),
        ]
        for column, (title, icon, prompt) in zip(st.columns(3), prompts):
            with column:
                if st.button(f"**{title}**  \n{prompt}", key=f"topic_{icon}",
                             icon=f":material/{icon}:", width="stretch"):
                    search(prompt, semantic)
        if not semantic:
            st.html('<div class="hint">Busca local por palavras · Sem envio de dados às APIs</div>')


if state.page == "Configurações":
    configuration()
elif state.page == "Explorar chunks":
    explore()
else:
    chat()
