import json

from pydantic import ValidationError

from app.schemas.chat import ChatSalida, HerramientaUsada
from app.schemas.prestamo import PrestamoEntrada
from app.services.modelo import predecir

NOMBRE_TOOL = "calcular_riesgo_impago"
MAX_VUELTAS = 4

SISTEMA = (
    "Eres un asistente de riesgo de un banco. Cuando tengas todos los datos de una solicitud de "
    "prestamo, llama a la herramienta calcular_riesgo_impago. Si falta algun dato, pidelo. "
    "Nunca inventes valores. Responde en espanol y de forma breve."
)


def leer_argumentos(texto):
    """YA HECHO: convierte el texto JSON de la tool en dict ({} si no es JSON valido)."""
    try:
        datos = json.loads(texto)
    except (json.JSONDecodeError, TypeError):
        return {}
    if isinstance(datos, dict):
        return datos
    return {}


def definir_tool():
    """Definicion de la tool que se le ofrece al LLM.

    El bloque "parameters" se saca de PrestamoEntrada (model_json_schema), no se escribe
    a mano: asi el esquema que ve el LLM y el validador del backend son el mismo contrato.
    """
    return {
        "type": "function",
        "function": {
            "name": NOMBRE_TOOL,
            "description": (
                "Calcula la probabilidad de impago de una solicitud de prestamo y "
                "devuelve la decision (aprobar, revisar o rechazar)."
            ),
            "parameters": PrestamoEntrada.model_json_schema(),
        },
    }


def ejecutar_tool(nombre, argumentos_json):
    """Ejecuta la tool que ha pedido el LLM. Nunca lanza excepcion.

    Devuelve siempre un dict con la clave "ok". Si algo falla (tool desconocida, JSON roto,
    dato fuera de rango, campo inventado) devuelve {"ok": False, "error": "..."} para que el
    LLM pueda leer el error y corregirse o pedir el dato que falta al usuario.
    """
    if nombre != NOMBRE_TOOL:
        return {"ok": False, "error": "herramienta desconocida: {}".format(nombre)}

    argumentos = leer_argumentos(argumentos_json)
    if not argumentos:
        return {"ok": False, "error": "los argumentos no son un JSON valido con datos"}

    try:
        entrada = PrestamoEntrada(**argumentos)
    except ValidationError as error:
        return {"ok": False, "error": str(error)}

    salida = predecir(entrada)
    return {
        "ok": True,
        "probabilidad_impago": salida.probabilidad_impago,
        "decision": salida.decision,
    }


def responder(mensajes, llm):
    """Bucle del agente: LLM -> tool -> LLM, hasta que el LLM conteste con texto.

    Como maximo MAX_VUELTAS vueltas, para no quedarse en bucle infinito si el LLM
    insiste en llamar a la tool con datos que nunca llegan a validar.
    """
    historial = [{"role": "system", "content": SISTEMA}]
    for mensaje in mensajes:
        historial.append({"role": mensaje.role, "content": mensaje.content})

    herramientas = [definir_tool()]
    herramienta_usada = None

    for _ in range(MAX_VUELTAS):
        respuesta = llm.completar(historial, herramientas)
        llamadas = respuesta.get("tool_calls")

        # Sin tool_calls el LLM ya ha contestado con texto: hemos terminado.
        if not llamadas:
            return ChatSalida(
                respuesta=respuesta.get("content") or "",
                herramienta=herramienta_usada,
            )

        # El mensaje del assistant con las tool_calls tiene que entrar en el historial
        # ANTES del resultado: si no, el LLM ve un resultado que nadie habia pedido.
        historial.append(respuesta)

        for llamada in llamadas:
            funcion = llamada["function"]
            nombre = funcion["name"]
            resultado = ejecutar_tool(nombre, funcion["arguments"])
            herramienta_usada = HerramientaUsada(
                nombre=nombre,
                argumentos=leer_argumentos(funcion["arguments"]),
                resultado=resultado,
            )
            historial.append(
                {
                    "role": "tool",
                    "tool_call_id": llamada.get("id"),
                    "content": json.dumps(resultado),
                }
            )

    # Se han agotado las vueltas sin que el LLM llegue a redactar una respuesta.
    return ChatSalida(
        respuesta=(
            "No he podido completar el calculo. Revisa los datos de la solicitud "
            "e intentalo de nuevo."
        ),
        herramienta=herramienta_usada,
    )
