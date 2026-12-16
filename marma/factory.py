from pathlib import Path

from marma.engine import MarmaEngine
from marma.maintenance import MaintenanceConfig
from marma.protocols import EmbeddingProvider, LLMProvider
from marma.providers import build_embedding_provider, build_llm_provider
from marma.ranking import RankingConfig
from marma.reconciliation import ReconciliationConfig
from marma.salience import SalienceGate
from marma.settings import MarmaSettings
from marma.stores.sqlite import SQLiteStore


def create_engine(
    settings: MarmaSettings | None = None,
    *,
    db_path: str | Path | None = None,
    llm: LLMProvider | None = None,
    embedder: EmbeddingProvider | None = None,
    salience: SalienceGate | None = None,
    reconciliation: ReconciliationConfig | None = None,
    ranking: RankingConfig | None = None,
    maintenance: MaintenanceConfig | None = None,
) -> MarmaEngine:
    config = settings or MarmaSettings()
    if db_path is not None:
        config = config.model_copy(update={"db_path": Path(db_path)})

    llm_provider = llm if llm is not None else build_llm_provider(config)
    embedding_provider = embedder if embedder is not None else build_embedding_provider(config)
    store = SQLiteStore(
        config.db_path,
        embedding_model=config.embedding_model,
        dimensions=embedding_provider.dimensions,
    )
    return MarmaEngine(
        store=store,
        llm=llm_provider,
        embedder=embedding_provider,
        documents=store,
        salience=salience,
        reconciliation=reconciliation,
        ranking=ranking,
        maintenance=maintenance,
        document_token_limit=config.document_token_limit,
    )
