from pydantic import BaseModel, field_validator


class EmbedRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v: str) -> str:
        if v is None or v.strip() == "":
            raise ValueError("Text must not be null, empty, or whitespace-only")
        return v