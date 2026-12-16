"""Limitador por ventana deslizante, local al proceso y acotado en memoria."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class SlidingWindowRateLimiter:
    """Acepta un máximo de solicitudes por IP durante una ventana configurable."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        *,
        reloj: Callable[[], float] = time.monotonic,
        max_clients: int = 5000,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests debe ser mayor que cero.")
        if window_seconds <= 0:
            raise ValueError("window_seconds debe ser mayor que cero.")
        if max_clients < 1:
            raise ValueError("max_clients debe ser mayor que cero.")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._reloj = reloj
        self._max_clients = max_clients
        self._requests: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._ultima_limpieza = self._reloj()

    def permitir(self, cliente: str) -> bool:
        """Registra el intento y devuelve si permanece dentro del límite."""
        ahora = self._reloj()
        limite = ahora - self._window_seconds
        with self._lock:
            solicitudes = self._requests.get(cliente)
            if solicitudes is None:
                self._limpiar_expirados(ahora, limite)
                if len(self._requests) >= self._max_clients:
                    return False
                solicitudes = deque()
                self._requests[cliente] = solicitudes

            while solicitudes and solicitudes[0] <= limite:
                solicitudes.popleft()
            if len(solicitudes) >= self._max_requests:
                return False
            solicitudes.append(ahora)
            return True

    def _limpiar_expirados(self, ahora: float, limite: float) -> None:
        if ahora - self._ultima_limpieza < self._window_seconds:
            return
        expirados: list[str] = []
        for cliente, solicitudes in self._requests.items():
            while solicitudes and solicitudes[0] <= limite:
                solicitudes.popleft()
            if not solicitudes:
                expirados.append(cliente)
        for cliente in expirados:
            del self._requests[cliente]
        self._ultima_limpieza = ahora
