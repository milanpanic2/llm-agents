from typing import Any

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import Index, Text, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, declared_attr, mapped_column
from sqlalchemy_searchable import make_searchable
from sqlalchemy_utils import TSVectorType

from src.database.models import Base

make_searchable(Base.metadata)


class RagRecord(Base):
    __abstract__ = True

    @declared_attr.directive
    def __table_args__(cls) -> tuple:
        name = cls.__tablename__
        return (
            Index(
                f"{name}_embedding_hnsw",
                "embedding_vector",
                postgresql_using="hnsw",
                postgresql_ops={"embedding_vector": "vector_cosine_ops"},
            ),
            Index(f"{name}_search_gin", "search_vector", postgresql_using="gin"),
            Index(f"{name}_created_by", "created_by"),
        )

    id: Mapped[str] = mapped_column(Text, primary_key=True, server_default=text("gen_random_uuid()::text"))
    plain_text: Mapped[str] = mapped_column(Text, nullable=False)

    embedding_vector: Mapped[list[float]] = mapped_column(VECTOR(1024), nullable=False)
    search_vector: Mapped[TSVectorType] = mapped_column(TSVectorType("plain_text",
                                                                     regconfig="pg_catalog.english"))

    record_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    context_id: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[str] = mapped_column(Text, nullable=False)


class TranscriptionsRagRecord(RagRecord):
    __tablename__ = "rag_transcriptions"
    search_vector: Mapped[TSVectorType] = mapped_column(TSVectorType("plain_text",
                                                                     regconfig="pg_catalog.simple")) # overrides
