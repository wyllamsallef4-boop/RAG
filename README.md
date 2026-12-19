# RAG | Assistente de documentos da Xperiun

Faça uma pergunta em português e confira os trechos encontrados antes de pedir uma resposta ao Codex. O aplicativo mostra o arquivo, a página e o texto de cada resultado. É possível testar a busca por palavras sem credenciais.

[Guia em PDF](output/pdf/Guia-RAG.pdf) · [Configuração](#configuração) · [Diagnóstico](#diagnóstico) · [Testes](#testes)

> **Privacidade**
>
> Esta versão pública inclui o código e os testes. Os documentos da empresa ficam fora do Git. Ao criar o índice semântico, a aplicação envia **todos os trechos** à API da OpenAI. Use apenas dados autorizados para esse processamento. Para consultar arquivos localmente, selecione **Por palavras**.

## Primeira consulta no Windows

Use Git, Python 3.11 ou superior e PowerShell. Em uma instalação nova, execute os comandos abaixo. Se já estiver na pasta do projeto, comece pelo comando que cria o ambiente virtual.

```powershell
git clone https://github.com/wyllamsallef4-boop/RAG.git
Set-Location RAG
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force -Path docs | Out-Null
```

Para testar em uma cópia nova, use o texto de exemplo de [um dos testes](tests/test_rag.py). Este comando preserva um arquivo de mesmo nome que já exista.

```powershell
if (-not (Test-Path docs/teste.txt)) {
    Set-Content -Path docs/teste.txt -Value 'Comissão estornada' -Encoding UTF8
}
.\.venv\Scripts\python.exe -m streamlit run app.py
```

1. Abra [o chat local](http://127.0.0.1:8501) e selecione **Por palavras**.
2. Digite `estorno`. Com apenas o exemplo na pasta, você verá um trecho de `teste.txt`, página 1, com o texto “Comissão estornada”.
3. Em **Explorar chunks**, filtre pelo arquivo para conferir o início, o fim e o tamanho do trecho.
4. Retire o exemplo de `docs/` antes de usar a base real. Para encerrar o servidor, pressione **Ctrl+C** no terminal.

### Atualizar a versão anterior

Prefira um ambiente virtual novo. No Windows com Python 3.13, use a instalação reproduzível com versões e hashes verificados no lugar do comando de instalação acima.

```powershell
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements-win-py313.lock
```

Caso reutilize um ambiente exclusivo do projeto, encerre o servidor antes de atualizar. Remova os pacotes antigos com `python -m pip uninstall langchain-chroma chromadb orjson` usando o Python desse ambiente. A simples instalação dos novos requisitos não remove dependências antigas.

## Consultar seus documentos

Coloque os arquivos em `docs/` e atualize a página. O aplicativo percorre as subpastas e lê PDFs com texto selecionável, TXT e Markdown em UTF-8. Converta digitalizações com OCR antes de adicioná-las. Mantenha a documentação do projeto fora dessa pasta para que ela não entre nas respostas.

Use apenas arquivos confiáveis. O leitor ignora links simbólicos, junções e arquivos com múltiplos vínculos. Os limites são 50 documentos, 8 MiB por arquivo, 32 MiB por lote, 200 páginas por PDF, um milhão de caracteres extraídos e 4.000 chunks. O percurso aceita até 1.000 entradas e 10 níveis de subpastas. Se aparecerem avisos de leitura, confira os documentos incluídos antes de consultar. Os limites reduzem o consumo de recursos, mas o processamento de cada página de PDF ainda ocorre no processo do aplicativo.

| Modo | Como funciona | O que sai do computador |
| --- | --- | --- |
| **Por palavras** | Compara prefixos e frequência dos termos. Pode encontrar de zero a três trechos por padrão. | A busca ocorre localmente. |
| **Semântica** | Compara vetores em memória no LangChain por similaridade de cosseno. | A OpenAI recebe os trechos ao criar o índice e a pergunta em cada busca. |
| **Gerar resposta** | Após a busca semântica, o usuário revisa os trechos e clica no botão. | O Codex recebe instruções, pergunta e trechos exibidos com arquivo, página e número de referência. |

O número entre colchetes na resposta indica a posição do resultado naquela pergunta. Por exemplo, `[2]` aponta para o segundo trecho exibido. O identificador global do chunk aparece no rodapé. Confira as citações, principalmente se uma regra terminar no meio do trecho. A similaridade mede proximidade entre textos e não garante a resposta correta.

## Configuração

Edite o arquivo local `.env` criado a partir de [`.env.example`](.env.example). As variáveis do sistema têm prioridade. Reinicie o Streamlit após alterações.

| Variável | Padrão | Uso |
| --- | --- | --- |
| `OPENAI_API_KEY` | vazio | Chave da API para a busca semântica. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Modelo que converte trechos e perguntas em vetores. |
| `CHUNK_SIZE` | `350` | Limite de caracteres por trecho. |
| `CHUNK_OVERLAP_PERCENT` | `15` | Percentual compartilhado entre trechos consecutivos da mesma página. |
| `TOP_K` | `3` | Máximo de resultados exibidos por consulta. |
| `CODEX_CLI` | `codex` | Instalação padrão ou caminho absoluto confiável para codex.exe. |
| `CODEX_TIMEOUT_SECONDS` | `120` | Tempo máximo em segundos para gerar a resposta. |

### Ativar a geração

1. Para a busca semântica, preencha `OPENAI_API_KEY`. A criação de embeddings pode gerar custos.
2. Instale o [Codex CLI](https://github.com/openai/codex) no mesmo computador e verifique a sessão no usuário que executa o Streamlit.

   ```powershell
   codex --version
   codex login status
   ```

3. O atalho `codex` aponta para `%LOCALAPPDATA%\Programs\OpenAI\Codex\bin\codex.exe` na instalação padrão do Windows. Para outra instalação, indique o caminho absoluto do binário em `CODEX_CLI`. O aplicativo recusa binários da pasta do projeto e não procura comandos no PATH. Se necessário, execute `codex login` e entre com a conta do ChatGPT. A geração usa a sessão e a cota do Codex.
4. Em **Configurações**, confira o modelo de embeddings e a disponibilidade do CLI. Em **Chat**, escolha **Semântica**, envie a pergunta, confira as fontes e clique em **Gerar resposta**.

## Arquitetura

```mermaid
flowchart TD
    A["Arquivos em docs/"] --> B["Extração e divisão por página"]
    B --> C["Explorar chunks"]
    B --> D["Busca local por palavras"]
    B --> E["Embeddings da OpenAI"]
    E --> F["Índice em memória do LangChain"]
    D --> G["Trechos com arquivo e página"]
    F --> H["Trechos em ordem de similaridade"]
    H --> I["Revisão e clique em Gerar resposta"]
    I --> J["Codex CLI · Resposta com referências"]
```

- [`app.py`](app.py) controla o chat, a exploração de trechos, as configurações e o histórico da sessão. Cada pergunta é independente.
- [`ingestion.py`](ingestion.py) lê as fontes com pypdf e Python, normaliza espaços e divide o texto com LangChain. Uma janela de 350 caracteres compartilha 53 com a próxima e avança 297. A contagem reinicia a cada página e pode cortar palavras.
- [`rag.py`](rag.py) realiza a recuperação e prepara o pedido ao Codex. O [índice vetorial do LangChain](https://reference.langchain.com/python/langchain-core/vectorstores/in_memory/InMemoryVectorStore) fica em memória e é compartilhado no processo. Reiniciar o servidor, trocar a chave ou o modelo, modificar os arquivos ou alterar a divisão pode exigir novos embeddings.
- A geração usa uma pasta temporária e uma sessão efêmera em modo de leitura, com shell, plugins, subagentes e busca na web desativados. A instrução pede citações e a indicação de lacunas. O aplicativo não valida automaticamente as afirmações.
- [`.streamlit/config.toml`](.streamlit/config.toml) limita o servidor a `127.0.0.1`. A aplicação recusa configurações com endereço diferente de 127.0.0.1 ou proteções CORS e XSRF desativadas. Use apenas em uma sessão privada do computador. Não há autenticação multiusuário nem controle por documento. Não publique o aplicativo por proxy ou túnel.

## Diagnóstico

| Sintoma | O que verificar |
| --- | --- |
| A base está vazia | Confira a pasta `docs/`, a codificação dos textos e os avisos de leitura. Atualize a página. |
| Faltam resultados por palavras | Tente um termo presente no texto e veja se ele aparece em **Explorar chunks**. |
| A busca semântica falhou | Confira a chave, o acesso ao modelo, a conexão e a cota. Uma chave preenchida só é validada durante a chamada. |
| O botão de geração não aparece | Faça uma busca em **Semântica** com pelo menos um trecho recuperado. |
| O Codex falhou | Confira `codex login status`, o caminho do executável e o tempo limite. Os trechos ficam disponíveis para nova tentativa. |

## Verificar a segurança

```powershell
uvx pip-audit --path .\.venv\Lib\site-packages
uvx bandit -r app.py rag.py ingestion.py
```

## Testes

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

A suíte usa textos de teste e um índice em memória do LangChain. Simula as chamadas de embeddings e a execução do Codex. Verifica a divisão, a recuperação, o envio das fontes, o tratamento de falhas e o fluxo da interface, sem precisar de credenciais ou documentos internos.
