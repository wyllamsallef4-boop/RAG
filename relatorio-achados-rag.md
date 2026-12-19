# Achados de segurança do RAG

A revisão estática inicial da branch `vulnerabilidade-projeto`, no commit `c4b10fb7f50abe004787e467b691c09ea98794d7`, identificou dois achados de gravidade média na ingestão de documentos.

## Gravidade média — ingestão sem limites de recursos

**Evidência.** `rag.py` percorre o diretório `docs` e carrega cada arquivo inteiro antes de verificar a extensão. O processamento de PDF, TXT e Markdown não impõe limites de tamanho, quantidade de arquivos, páginas ou trechos indexados. [Leitura dos arquivos](https://github.com/wyllamsallef4-boop/RAG/blob/c4b10fb7f50abe004787e467b691c09ea98794d7/rag.py#L73-L75) · [Processamento dos documentos](https://github.com/wyllamsallef4-boop/RAG/blob/c4b10fb7f50abe004787e467b691c09ea98794d7/rag.py#L84-L90)

**Impacto.** Documentos locais grandes ou malformados podem esgotar a memória ou ocupar a CPU a ponto de indisponibilizar o aplicativo.

**Correção recomendada.** Filtrar pelas extensões permitidas antes de abrir os arquivos. Impor limites de tamanho por arquivo, volume por lote, páginas por PDF e texto extraído. Processar e indexar os documentos incrementalmente.

## Gravidade média — leitura de arquivos fora de `docs`

**Evidência.** A ingestão usa `is_file()` e `read_bytes()` sem rejeitar links simbólicos nem verificar se o destino resolvido continua dentro de `docs`. [Trecho revisado](https://github.com/wyllamsallef4-boop/RAG/blob/c4b10fb7f50abe004787e467b691c09ea98794d7/rag.py#L73-L75)

**Impacto.** Conteúdo de arquivos fora do diretório pode entrar no índice e acabar exibido no aplicativo ou incluído no contexto enviado à OpenAI ou ao Codex.

**Correção recomendada.** Rejeitar links simbólicos, conferir se o caminho resolvido está dentro da raiz de `docs` e, quando a plataforma oferecer suporte, abrir o arquivo sem seguir links simbólicos.

## Escopo

Foram revisados `app.py`, `rag.py`, `.streamlit/config.toml`, `.env.example`, `.gitignore`, `README.md` e os testes, com foco em configuração, segredos, entradas de texto e ingestão de arquivos. Na versão revisada, a interface não oferece upload, o servidor está configurado para escutar em `127.0.0.1` e não foram encontrados segredos embutidos nos arquivos inspecionados. A revisão foi apenas estática.
