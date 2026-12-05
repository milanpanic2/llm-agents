from pgvector.sqlalchemy import VECTOR
from sqlalchemy import Text, text
from sqlalchemy.orm import Mapped, mapped_column

from src.database.models import Base


class RagRecord(Base):
    __tablename__ = "rag_transcriptions"

    id: Mapped[str] = mapped_column(Text, primary_key=True, server_default=text("gen_random_uuid()::text"))
    embedding: Mapped[list[float]] = mapped_column(VECTOR(3), nullable=False)
    embedding_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_by: Mapped[str] = mapped_column(Text, nullable=False)
    context_id: Mapped[str] = mapped_column(Text, nullable=False)
