from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# Este contrato se usa en dos sitios a la vez: valida el body de POST /predict y,
# convertido a JSON Schema, es el bloque "parameters" de la tool que ve el LLM.
# Por eso lleva extra="forbid": el LLM a veces se inventa algun campo.
class PrestamoEntrada(BaseModel):
    """Datos de una solicitud de prestamo."""

    model_config = ConfigDict(extra="forbid")

    edad: int = Field(ge=18, le=75)
    ingresos_mensuales: float = Field(gt=0)
    importe_prestamo: float = Field(gt=0)
    plazo_meses: int = Field(ge=6, le=84)
    antiguedad_laboral_anios: int = Field(ge=0, le=50)
    impagos_previos: int = Field(ge=0, le=20)

    @field_validator("antiguedad_laboral_anios")
    @classmethod
    def antiguedad_coherente_con_la_edad(cls, valor, info):
        edad = info.data.get("edad")
        if edad is not None and valor > edad - 16:
            raise ValueError(
                "la antiguedad laboral no puede ser mayor que edad - 16 "
                "(maximo {} para edad {})".format(edad - 16, edad)
            )
        return valor


class PrediccionSalida(BaseModel):
    """Contrato de salida: lo que devuelve el modelo."""

    probabilidad_impago: float = Field(ge=0, le=1)
    decision: Literal["aprobar", "revisar", "rechazar"]
