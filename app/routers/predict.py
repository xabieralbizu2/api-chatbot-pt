from fastapi import APIRouter

from app.schemas.prestamo import PrediccionSalida, PrestamoEntrada
from app.services.modelo import predecir

router = APIRouter()


@router.post("/predict", response_model=PrediccionSalida)
def predict(entrada: PrestamoEntrada):
    """Prediccion directa, sin LLM. Pydantic valida el body y devuelve 422 si no cuadra."""
    return predecir(entrada)
