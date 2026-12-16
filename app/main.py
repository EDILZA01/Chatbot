"""API FastAPI y entrega de la interfaz web estática."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.rate_limit import SlidingWindowRateLimiter
from app.schemas import ChatRequest, ChatResponse, HealthResponse, ResetRequest, TelefonoRespuesta
from triaje.clausulas import segmentar_clausulas
from triaje.config_loader import ApiConfig, BaseConocimientoTriaje, cargar_base_conocimiento
from triaje.gestor_dialogo import GestorDialogo, RespuestaDialogo
from triaje.motor_riesgo import NivelRiesgo, ResultadoRiesgo

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_DEBUG_CACHE_TTL_SECONDS = 1800.0
_DEBUG_CACHE_MAX_SESSIONS = 2000
_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; "
        "img-src 'self' data:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; "
        "form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(self), geolocation=()",
}
_LOGGER = logging.getLogger("triaje.api")


def _cargar_env_local() -> None:
    """Carga variables de entorno desde `.env` si existe en la raíz del proyecto."""
    ruta_env = Path(__file__).resolve().parent.parent / ".env"
    if not ruta_env.is_file():
        return
    for linea in ruta_env.read_text(encoding="utf-8").splitlines():
        limpia = linea.strip()
        if not limpia or limpia.startswith("#") or "=" not in limpia:
            continue
        clave, valor = limpia.split("=", 1)
        clave = clave.strip()
        valor = valor.strip().strip('"').strip("'")
        if clave:
            os.environ.setdefault(clave, valor)


def _event_log(evento: str, **campos: object) -> None:
    """Escribe un objeto JSON sin incluir el mensaje ni texto clínico original."""
    _LOGGER.info(json.dumps({"evento": evento, **campos}, ensure_ascii=False))


def _chat_response(
    resultado: RespuestaDialogo,
    base: BaseConocimientoTriaje,
) -> ChatResponse:
    riesgo = resultado.riesgo
    alerta = riesgo is not None and riesgo.nivel == NivelRiesgo.EMERGENCIA
    telefonos: list[TelefonoRespuesta] = []
    if riesgo is not None and alerta:
        config = base.config_doc.telefonos_emergencia
        if any(
            bandera.concepto == "BR_11_CRISIS_SALUD_MENTAL" and bandera.estado == "ACTIVA"
            for bandera in riesgo.banderas
        ):
            telefonos.append(
                TelefonoRespuesta(
                    nombre="Línea 113 Salud MINSA, opción 5",
                    numero=config.minsa_salud.numero,
                )
            )
        telefonos.extend(
            [
                TelefonoRespuesta(nombre=config.samu.nombre, numero=config.samu.numero),
                TelefonoRespuesta(nombre=config.bomberos.nombre, numero=config.bomberos.numero),
            ]
        )
    return ChatResponse(
        session_id=resultado.sesion_id,
        respuesta=resultado.respuesta,
        nivel=riesgo.nivel if riesgo is not None else None,
        finalizado=not resultado.requiere_respuesta,
        alerta=alerta,
        turnos=resultado.turnos,
        telefonos=telefonos,
    )


def create_app(
    *,
    base: BaseConocimientoTriaje | None = None,
    gestor: GestorDialogo | None = None,
    cors_origins: Sequence[str] | None = None,
    rate_limit_requests: int | None = None,
    rate_limit_window_seconds: int | None = None,
) -> FastAPI:
    """Crea una aplicación aislada, configurable y lista para pruebas."""
    _cargar_env_local()
    conocimiento = base or cargar_base_conocimiento()
    segmentar_clausulas("hola")
    gestor_dialogo = gestor or GestorDialogo(base=conocimiento)
    config_api = conocimiento.config_doc.api
    api_config = ApiConfig(
        cors_origins=list(cors_origins) if cors_origins is not None else config_api.cors_origins,
        rate_limit_requests=(
            rate_limit_requests
            if rate_limit_requests is not None
            else config_api.rate_limit_requests
        ),
        rate_limit_window_seconds=(
            rate_limit_window_seconds
            if rate_limit_window_seconds is not None
            else config_api.rate_limit_window_seconds
        ),
    )
    limitador = SlidingWindowRateLimiter(
        api_config.rate_limit_requests,
        api_config.rate_limit_window_seconds,
    )
    app = FastAPI(
        title="Orientación y triaje preliminar",
        version="0.1.0",
        debug=False,
    )
    app.state.gestor = gestor_dialogo
    app.state.base = conocimiento
    app.state.rate_limiter = limitador
    cache_debug: dict[str, tuple[float, ResultadoRiesgo | None]] = {}
    lock_debug = threading.Lock()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=api_config.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def aplicar_cabeceras_seguras(request: Request, call_next):
        request_id = str(uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        for header, value in _SECURITY_HEADERS.items():
            response.headers[header] = value
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Request-ID"] = request_id
        if request.url.scheme == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response

    @app.exception_handler(RequestValidationError)
    async def error_validacion_solicitud(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        detail = []
        for error in exc.errors():
            codigo = error.get("type", "invalid")
            mensaje = (
                "El mensaje excede el máximo permitido de 1000 caracteres."
                if codigo == "string_too_long" and error.get("loc", ())[-1:] == ("mensaje",)
                else (
                    "El campo es obligatorio."
                    if codigo == "missing"
                    else "La solicitud no tiene el formato esperado."
                )
            )
            detail.append({"loc": error.get("loc", ()), "msg": mensaje, "type": codigo})
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(Exception)
    async def error_interno(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid4()))
        _event_log(
            "error_interno",
            request_id=request_id,
            tipo_error=type(exc).__name__,
            ruta=request.url.path,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Ocurrió un error interno. Inténtalo nuevamente."},
            headers={"X-Request-ID": request_id},
        )

    def limitar_por_ip(request: Request) -> None:
        cliente = request.client.host if request.client is not None else "desconocido"
        if not limitador.permitir(cliente):
            raise HTTPException(
                status_code=429,
                detail="Se alcanzó el límite temporal de solicitudes. Inténtalo más tarde.",
                headers={"Retry-After": str(api_config.rate_limit_window_seconds)},
            )

    def registrar_debug(resultado: RespuestaDialogo) -> None:
        if not conocimiento.config_doc.debug:
            return
        ahora = time.monotonic()
        with lock_debug:
            expiradas = [
                sesion_id
                for sesion_id, (creada, _riesgo) in cache_debug.items()
                if ahora - creada >= _DEBUG_CACHE_TTL_SECONDS
            ]
            for sesion_id in expiradas:
                del cache_debug[sesion_id]
            if len(cache_debug) >= _DEBUG_CACHE_MAX_SESSIONS:
                sesion_mas_antigua = min(cache_debug, key=lambda key: cache_debug[key][0])
                del cache_debug[sesion_mas_antigua]
            cache_debug[resultado.sesion_id] = (ahora, resultado.riesgo)

    @app.get("/", include_in_schema=False)
    async def interfaz() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", debug_enabled=conocimiento.config_doc.debug)

    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(limitar_por_ip)])
    async def chat(payload: ChatRequest) -> ChatResponse:
        resultado = gestor_dialogo.procesar_turno(payload.mensaje, payload.session_id)
        registrar_debug(resultado)
        riesgo = resultado.riesgo
        _event_log(
            "chat_resultado",
            nivel=riesgo.nivel.value if riesgo is not None else None,
            turnos=resultado.turnos,
            banderas=[
                {"concepto": bandera.concepto, "estado": bandera.estado}
                for bandera in (riesgo.banderas if riesgo is not None else [])
            ],
            alerta=riesgo is not None and riesgo.nivel == NivelRiesgo.EMERGENCIA,
        )
        return _chat_response(resultado, conocimiento)

    @app.post("/reset", response_model=ChatResponse, dependencies=[Depends(limitar_por_ip)])
    async def reset(payload: ResetRequest | None = None) -> ChatResponse:
        sesion_id = payload.session_id if payload is not None else None
        resultado = gestor_dialogo.reiniciar_conversacion(sesion_id)
        if sesion_id:
            with lock_debug:
                cache_debug.pop(sesion_id, None)
        registrar_debug(resultado)
        return _chat_response(resultado, conocimiento)

    if conocimiento.config_doc.debug:

        @app.get("/debug", dependencies=[Depends(limitar_por_ip)])
        async def debug(
            session_id: str = Query(min_length=1, max_length=64),
        ) -> dict[str, object]:
            estado = gestor_dialogo.obtener_estado(session_id)
            with lock_debug:
                entrada = cache_debug.get(session_id)
            if estado is None or entrada is None:
                raise HTTPException(status_code=404, detail="No se encontró esa sesión.")
            _creada, riesgo = entrada
            menciones = [mencion.model_dump(mode="json") for mencion in estado.menciones]
            return {
                "menciones": menciones,
                "aserciones": [
                    {
                        "concepto": mencion.concepto,
                        "estado": mencion.asercion.value,
                        "sujeto": mencion.sujeto,
                        "confianza": mencion.confianza,
                    }
                    for mencion in estado.menciones
                ],
                "entidades": [entidad.model_dump(mode="json") for entidad in estado.entidades],
                "nivel": riesgo.nivel.value if riesgo is not None else None,
                "traza": (
                    [item.model_dump(mode="json") for item in riesgo.traza]
                    if riesgo is not None
                    else []
                ),
                "banderas": (
                    [bandera.model_dump(mode="json") for bandera in riesgo.banderas]
                    if riesgo is not None
                    else []
                ),
            }

    return app


app = create_app()
