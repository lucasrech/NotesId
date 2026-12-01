# Contribuindo

Obrigado pelo interesse em contribuir com o **Guitar String Identifier**!

## Padrões do projeto

- **Idioma**: documentação e textos de interface em português do Brasil (`pt-BR`); nomes de código, módulos, funções e variáveis em inglês.
- **Sem machine learning**: o núcleo de identificação deve permanecer baseado exclusivamente em algoritmos clássicos de processamento de sinais e física acústica.
- **Commits**: utilize o padrão [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `refactor:`).

## Fluxo de branches

- **`main`:** branch principal de desenvolvimento e publicação. Contém o modo local e o modo hospedado (Render). Todo PR e nova funcionalidade deve ser feito a partir de `main`. Commits enviados à `main` disparam deploy automático no Render (use `[skip render]` na mensagem de commit para alterações estritamente de documentação que não exigem redeploy).
- **`local` (tag `pre-hosted`):** snapshot congelado do estado anterior ao modo hospedado (`70ab116`). **Não** recebe novas funcionalidades — apenas eventuais correções críticas.

## Fluxo de trabalho

1. Crie um ambiente local com `uv sync`.
2. Faça suas alterações em uma branch a partir de `main`.
3. Rode lint e testes antes de abrir PR:
   ```bash
   uv run ruff check .
   uv run pytest
   ```
4. Atualize `requirements.txt` se alterar dependências:
   ```bash
   uv export --no-hashes --format requirements-txt -o requirements.txt
   ```
