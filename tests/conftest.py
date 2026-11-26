"""Configuração global dos testes.

Guardrail §4: os testes de gradiente e curvatura rodam em ``float64``. A flag precisa
ser ativada antes de qualquer array JAX ser criado, por isso fica no topo do conftest.
Testes que verificam o comportamento em ``float32`` criam arrays com dtype explícito.
"""

from __future__ import annotations

import gc
import os

os.environ.setdefault("MPLBACKEND", "Agg")

from collections.abc import Iterator

import jax
import pytest

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _release_compiled_executables() -> Iterator[None]:
    """Libera executáveis XLA em cache e buffers mortos após cada teste.

    Os testes são independentes entre si; sem isto o pico de memória cresce ao longo da
    suíte e, em máquinas com pouca RAM (ex.: 7 GB), o XLA aborta por falta de memória.
    """
    yield
    jax.clear_caches()
    gc.collect()
