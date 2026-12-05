from pydantic import BaseModel


class QueuedTranscriptionsResponse(BaseModel):
    context_id: str