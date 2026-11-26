from fastapi import APIRouter, Depends

from app.schemas.chat import ChatEntrada, ChatSalida
from app.services.llm import get_llm
from app.services.orquestador import responder

router = APIRouter()


@router.post("/chat", response_model=ChatSalida)
def chat(entrada: ChatEntrada, llm=Depends(get_llm)):
    """Chat con el agente. El LLM entra por inyeccion de dependencias para que los
    tests puedan sustituirlo por uno falso con app.dependency_overrides."""
    return responder(entrada.mensajes, llm)
