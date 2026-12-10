"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from pydantic import BaseModel, field_validator

from app.tutor import Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str

    @field_validator("subject", "language", "task", "correct_answer", "student_answer", mode="before")
    @classmethod
    def numbers_as_text(cls, value: object) -> object:
        """Число — строкой, как в CSV: pandas читает «125» как 125, а столбец с пропусками — как 125.0."""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value) if isinstance(value, (int, float)) else value


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    # при сбое модели tutor сам подставляет шаблонный ответ на языке записи
    parsed, _ = tutor.answer(req.model_dump())
    return parsed.to_dict()
