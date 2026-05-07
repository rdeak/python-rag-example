.PHONY: db-connect typecheck

db-connect:
	docker exec -it $$(docker-compose ps -q db) psql -U rag_user -d rag_db

typecheck:
	uv run pyright
