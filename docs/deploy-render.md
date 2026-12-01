# Referência Técnica — Modo Hospedado e Deploy no Render

Este documento descreve a arquitetura, variáveis de ambiente, limites operacionais e medições do **modo hospedado (`NOTESID_HOSTED=1`)** do NotesId, voltado para publicação via Docker no **Render** (ou qualquer provedor compatível com contêineres HTTP/WebSocket).

> [!NOTE]
> **O que foi testado vs. não testado:** a imagem `Dockerfile`, a autenticação, os limites, o armazenamento de perfis no navegador (`localStorage`), o WebSocket ao vivo e o desempenho sob `512 MB RAM` / `0,1 CPU` foram testados localmente com Docker e Playwright. **O deploy real na nuvem do Render não foi executado** neste ambiente — valide a abertura da URL pública e o cold start após criar o Blueprint na sua conta Render.

---

## 1. Arquitetura do modo hospedado

- **Servidor sem estado (*stateless*):** o disco do plano gratuito do Render é efêmero e a instância é compartilhada entre visitantes. Por isso, quando `NOTESID_HOSTED=1`:
  - O backend usa `ClientProfileStore` (somente leitura, contendo apenas o perfil padrão `egfxset` em memória).
  - Todos os endpoints de gravação/exclusão de perfis (`/api/profiles` POST/PUT/DELETE/activate/duplicate/rename) retornam **HTTP 403**.
  - Os perfis do usuário ficam salvos no **`localStorage`** do navegador (`notesid_profiles_v1`) e são enviados em cada análise (campo `profile_data` no WebSocket `/ws/live` e `profile_json` / `profile_data` nas rotas REST), validados com Pydantic e limite de tamanho (`NOTESID_MAX_PROFILE_BYTES`).
  - Calibração Guiada e Auto Tuning devolvem o perfil atualizado ao navegador (`saved_on_server: false`) sem gravar nada em disco.
  - O áudio enviado nunca é salvo em disco nem em logs; uploads são decodificados exclusivamente em memória (`io.BytesIO`).
- **HTTPS e WebSocket (`wss://`):** o proxy reverso do Render encerra o TLS/HTTPS externamente e encaminha HTTP/WS para `0.0.0.0:$PORT` dentro do contêiner. Por isso, o modo hospedado **não** usa `--https` autoassinado e habilita `proxy_headers=True` no Uvicorn. O frontend usa automaticamente `wss://` quando aberto em `https://`.
- **Concorrência sem travar o loop:** o processamento pesado (FFT, ajuste de $B$, calibração) executa fora do loop de eventos via `asyncio.to_thread`, em um único worker (`workers=1`).
- **Segurança:**
  - Sem `NOTESID_PASSWORD` (e sem `NOTESID_ALLOW_OPEN=1`), o servidor recusa iniciar com erro explícito.
  - Todas as rotas — incluindo `/`, `/api/*`, `/static/app.js` e o handshake de `/ws/live` e `/ws/autotune` — exigem cookie de sessão assinado (`HMAC-SHA256`, `HttpOnly`, `Secure`, `SameSite=Lax`), exceto `/healthz`, `/login` e `/static/login.css`.
  - Comparação de senha em tempo constante (`hmac.compare_digest`), limite de tentativas de login por IP em memória com atraso exponencial e cabeçalhos `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` e `Permissions-Policy: microphone=(self), camera=(), geolocation=()`.

---

## 2. Variáveis de ambiente

| Variável | Padrão | Obrigatória (hospedado) | Descrição |
|---|---|:---:|---|
| `NOTESID_HOSTED` | `0` | Sim (`1`) | Liga o modo hospedado sem estado. Quando `0`/ausente, o modo local permanece idêntico. |
| `PORT` | `8000` (`10000` no Dockerfile) | Injetada pelo Render | Porta TCP em que o Uvicorn escuta em `0.0.0.0:$PORT`. |
| `NOTESID_PASSWORD` | *(nenhuma)* | Sim | Senha compartilhada para login. Configure **somente no painel do Render** (`sync: false` no `render.yaml`). |
| `NOTESID_SECRET` | *(aleatória por boot)* | Recomendada | Chave HMAC-SHA256 para assinar cookies de sessão (`generateValue: true` no `render.yaml`). |
| `NOTESID_ALLOW_OPEN` | `0` | Não | Se `1`, permite iniciar hospedado sem senha (não recomendado em URL pública). |
| `NOTESID_COOKIE_SECURE` | `1` (hospedado) | Não | Define atributo `Secure` no cookie. Mantenha `1` em HTTPS/Render (`0` apenas para testes HTTP locais em Docker). |
| `NOTESID_SESSION_TTL_SEC` | `86400` | Não | Validade do cookie de sessão em segundos (padrão: 24 h). |
| `NOTESID_MAX_WS_CONNECTIONS` | `4` | Não | Máximo de conexões WebSocket simultâneas (retorna erro amigável / código `4429` ao exceder). |
| `NOTESID_MAX_WS_DURATION_SEC` | `900` | Não | Duração máxima por conexão WebSocket em segundos (padrão: 15 min; encerra com código `4408`). |
| `NOTESID_MAX_WS_MESSAGE_BYTES` | `262144` | Não | Tamanho máximo de cada frame WebSocket (padrão: 256 KB; código `1009`). |
| `NOTESID_MAX_UPLOAD_BYTES` | `10485760` | Não | Tamanho máximo de upload de áudio (padrão: 10 MB; HTTP `413`). |
| `NOTESID_MAX_PROFILE_BYTES` | `65536` | Não | Tamanho máximo de um perfil JSON enviado/importado pelo navegador (padrão: 64 KB). |
| `NOTESID_LOGIN_MAX_ATTEMPTS` | `5` | Não | Tentativas de login permitidas por janela por IP (HTTP `429` ao exceder). |
| `NOTESID_LOGIN_WINDOW_SEC` | `60` | Não | Janela de contagem das tentativas de login em segundos. |
| `NOTESID_TRUST_PROXY` | `1` (hospedado) | Não | Confia em `X-Forwarded-For` e `X-Forwarded-Proto` vindos do proxy reverso do provedor. |

---

## 3. Endpoints de operação

- `GET /healthz`: **sem autenticação**, resposta leve `{"status": "ok"}`, configurado em `healthCheckPath: /healthz` no `render.yaml`.
- `GET /api/mode`: **autenticado**, informa ao frontend se `hosted: true`, o modo de armazenamento (`"browser"` vs. `"server"`), se o dataset está disponível e os limites ativos.

---

## 4. Medições de memória e desempenho (Docker sob limites do Render Free)

Conforme a documentação atual do Render, o plano gratuito oferece **512 MB de RAM** e **0,1 CPU**, com desligamento após **15 minutos** sem tráfego e religamento (*cold start*) em torno de **1 minuto**.

Medições obtidas localmente rodando a imagem `Dockerfile` com `docker run --memory=512m --cpus=0.1` (`workers=1`, usuário não-root `appuser`), analisando 5 notas reais de 48 kHz do EGFxSet (`Bridge` 2-1, 3-5, 4-10, 5-15, 6-20):

| Métrica | Valor medido (`512 MB RAM`, `0,1 CPU`) |
|---|---|
| Memória ociosa (`VmRSS` / `docker stats`) | **145 MB** (`97,7 MiB / 512 MiB`) |
| Pico de memória em análise (`VmHWM` / `docker stats`) | **202,7 MB** (`118,3 MiB / 512 MiB`) |
| Tempo médio por nota (5 WAVs 48 kHz) | **562 ms** (mín. **500 ms**, máx. **697 ms**) |

Como o tempo médio por nota ficou em ~0,56 s e o pico de RAM ficou bem abaixo dos 512 MB mesmo a `0,1 CPU`, **não foi necessário reduzir o zero-padding nem a janela da FFT no modo hospedado**, preservando integralmente a acurácia do pipeline clássico.

---

## 5. Trocar de plano ou de provedor

- **Trocar para plano pago no Render (sem desligamento por inatividade):** no painel do Render, abra o serviço `notesid` → **Settings** → **Instance Type** e escolha um plano pago (consulte os planos e preços atuais em [render.com/pricing](https://render.com/pricing)), ou altere `plan: free` no `render.yaml`.
- **Hospedar em outro provedor com Docker (Fly.io, Railway, VPS própria):** o `Dockerfile` é independente do Render. Basta construir a imagem, injetar `NOTESID_HOSTED=1`, `PORT`, `NOTESID_PASSWORD` e `NOTESID_SECRET`, apontar o health check para `/healthz` e colocar um proxy HTTPS na frente (com suporte a WebSocket).
