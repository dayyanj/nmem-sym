# nmem-sym — local test targets.
#
# `make test` reproduces the DEFAULT gate (DB-gated tests skipped).
# `make test-db` reproduces the REAL gate: it spins up a THROWAWAY pgvector container, runs the
# full suite against it, and tears the container down. Use this one before claiming "suite green" —
# see _design/core-agent-drives-design.md §9.3 for why the distinction matters.

PY      ?= python3
PORT    ?= 55433
PGNAME  ?= nmem-sym-throwaway-pg
PGIMAGE ?= pgvector/pgvector:pg16
DSN     := postgresql://nmem:throwaway@127.0.0.1:$(PORT)/nmem_sym_test

.PHONY: test test-db db-up db-down

## Default suite — DB-gated tests SKIP. Green here does NOT cover the Law-5 backoff SQL.
test:
	$(PY) -m pytest tests/ -q -p no:randomly -rs

## Full gate — provisions a throwaway Postgres, runs everything, always tears down.
test-db: db-up
	@trap '$(MAKE) --no-print-directory db-down' EXIT; \
	NMEM_SYM_TEST_DSN="$(DSN)" NMEM_SYM_TEST_DB_DSN="$(DSN)" \
		$(PY) -m pytest tests/ -q -p no:randomly -rs

## Start a disposable Postgres. NEVER point the tests at a real database: the fixtures
## DROP TABLE and apply migrations directly.
db-up:
	@docker rm -f $(PGNAME) >/dev/null 2>&1 || true
	@docker run -d --name $(PGNAME) \
		-e POSTGRES_USER=nmem -e POSTGRES_PASSWORD=throwaway -e POSTGRES_DB=nmem_sym_test \
		-p 127.0.0.1:$(PORT):5432 $(PGIMAGE) >/dev/null
	@printf 'waiting for postgres'; \
	for i in $$(seq 1 45); do \
		if docker exec $(PGNAME) pg_isready -U nmem -d nmem_sym_test >/dev/null 2>&1; then \
			echo " ok"; break; fi; \
		printf '.'; sleep 1; \
		if [ $$i -eq 45 ]; then echo " TIMED OUT"; exit 1; fi; \
	done
	@docker exec $(PGNAME) psql -U nmem -d nmem_sym_test -qc "CREATE EXTENSION IF NOT EXISTS vector;"

db-down:
	@docker rm -f $(PGNAME) >/dev/null 2>&1 || true
