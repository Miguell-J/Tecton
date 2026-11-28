"""Execução dos dois exemplos pesados e testes JAX. Chamado pelo notebook Colab."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
EXAMPLES = {
    "ex05": ("examples/ex05_3d_showcase.py", []),
    "ex03_ns": ("examples/ex03_fluid_obstacle_2d.py", ["--navier-stokes"]),
}
INDEX = "tecton-colab-indice.json"


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def package(out):
    files = [
        out / INDEX,
        *sorted((out / "tarefas").rglob("*")),
        *sorted((out / "ambientes").glob("*")),
    ]
    tmp = out / ".resultados.zip.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
        for file in files:
            if file.is_file():
                archive.write(file, file.relative_to(out))
    tmp.replace(out / "tecton-colab-resultados.zip")


def environment(out, env):
    # Usa um processo curto para liberar seu contexto CUDA antes dos solves.
    probe = """
import json, jax, jaxlib, jax.numpy as jnp
x = jnp.asarray([1., 2., 3.], dtype=jnp.float64)
y = jnp.dot(x, x).block_until_ready()
if jax.default_backend() != 'gpu' or y.dtype != jnp.float64 or float(y) != 14.:
    raise RuntimeError(f'GPU + FP64 obrigatórios: {jax.devices()} / {y.dtype}')
print(json.dumps(dict(jax=jax.__version__, jaxlib=jaxlib.__version__, dispositivos=[
    d.device_kind for d in jax.devices()], backend=jax.default_backend(), fp64=float(y))))
"""
    data = json.loads(subprocess.check_output([PYTHON, "-c", probe], text=True, env=env))
    data.update(
        python=platform.python_version(),
        nvidia_smi=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
            text=True,
        ).strip(),
        pacotes=subprocess.check_output([PYTHON, "-m", "pip", "freeze"], text=True).splitlines(),
    )
    path = out / "ambientes" / (uuid.uuid4().hex + ".json")
    path.parent.mkdir(exist_ok=True)
    save_json(path, data)
    print(f"GPU verificada: {data['dispositivos']}, JAX {data['jax']}, FP64 OK.", flush=True)
    return str(path.relative_to(out))


def test_modules(selection, env):
    if selection == "nenhum":
        return []
    marker = ["-m", "slow"] if selection == "lentos" else []
    nodes = subprocess.check_output(
        [PYTHON, "-m", "pytest", "--collect-only", "-q", *marker],
        cwd=ROOT,
        env=env,
        text=True,
    )
    modules = sorted(
        {
            line.split("::")[0]
            for line in nodes.splitlines()
            if line.startswith("tests/") and "::" in line
        }
    )
    if not modules:
        raise RuntimeError("O pytest não encontrou os testes solicitados.")
    return [
        (f"{selection}_{Path(module).stem}", ["-m", "pytest", "-q", *marker, module])
        for module in modules
    ]


def run_task(name, args, out, index, env, hardware, mode):
    tasks = index["tarefas"]
    if tasks.get(name, {}).get("estado") in {
        "aprovado",
        "criterios_reprovados",
        "testes_reprovados",
    }:
        print(f"{name} já terminou. Resultado preservado.", flush=True)
        return
    attempt = out / "tarefas" / name / uuid.uuid4().hex[:12]
    attempt.mkdir(parents=True)
    example = name in EXAMPLES
    if example:
        args = [
            *args,
            *(["--smoke"] if mode == "smoke" else []),
            "--seed",
            "0",
            "--pyvista",
            "--out",
            str(attempt),
            "--resume-dir",
            str(out / "checkpoints" / name),
        ]
    else:
        args = [*args, f"--junitxml={attempt / 'junit.xml'}"]
    cmd = [PYTHON, *args]
    task = {
        "estado": "executando",
        "comando": cmd,
        "ambiente": hardware,
        "diretorio": str(attempt.relative_to(out)),
        "inicio_utc": datetime.now(timezone.utc).isoformat(),
    }
    tasks[name] = task
    save_json(out / INDEX, index)
    print(f"\nIniciando {name}. Log: {attempt / 'execucao.log'}", flush=True)
    start = time.monotonic()
    with (
        (attempt / "execucao.log").open("w", buffering=1) as log,
        subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        ) as proc,
    ):
        for line in proc.stdout:
            log.write(line)
            print(line, end="", flush=True)
    task.update(retorno=proc.returncode, segundos=time.monotonic() - start, estado="erro_execucao")
    if example and proc.returncode == 0:
        summary = attempt / ("ex05_summary.json" if name == "ex05" else "ex03_summary.json")
        if summary.is_file():
            result = json.loads(summary.read_text())
            task.update(
                estado="aprovado" if result["accepted"] else "criterios_reprovados",
                criterios=result["acceptance"],
            )
    elif not example and (attempt / "junit.xml").is_file():
        suites = list(ET.parse(attempt / "junit.xml").iter("testsuite"))
        task["contagem"] = {
            key: sum(int(s.get(key, 0)) for s in suites)
            for key in ("tests", "errors", "failures", "skipped")
        }
        if proc.returncode in (0, 1):
            task["estado"] = "aprovado" if proc.returncode == 0 else "testes_reprovados"
    save_json(out / INDEX, index)
    package(out)
    print(f"{name}: {task['estado']} ({task['segundos']:.1f} s). ZIP atualizado.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--casos", choices=["ambos", *EXAMPLES], default="ambos")
    parser.add_argument("--testes", choices=["lentos", "todos", "nenhum"], default="lentos")
    parser.add_argument("--modo", choices=["full", "smoke"], default="full")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    out = args.out.resolve() / revision[:12] / args.modo
    out.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cuda",
        "JAX_ENABLE_X64": "1",
        "PYTHONUNBUFFERED": "1",
        "MPLBACKEND": "Agg",
        "PYVISTA_OFF_SCREEN": "true",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    hardware = environment(out, env)
    index = (
        json.loads((out / INDEX).read_text())
        if (out / INDEX).exists()
        else {
            "commit": revision,
            "modo": args.modo,
            "tarefas": {},
        }
    )
    selected = list(EXAMPLES) if args.casos == "ambos" else [args.casos]
    cases = [(name, [EXAMPLES[name][0], *EXAMPLES[name][1]]) for name in selected]
    # A suíte fica entre os exemplos para devolver resultados antes do Navier–Stokes.
    tests = test_modules(args.testes, env)
    queue = cases[:1] + tests + cases[1:]
    index["selecionadas"] = [name for name, _ in queue]
    for name, command in queue:
        run_task(name, command, out, index, env, hardware, args.modo)
    save_json(out / INDEX, index)
    package(out)
    print(f"Pacote de resultados: {out / 'tecton-colab-resultados.zip'}", flush=True)
    for name, _ in queue:
        print(f"{name}: {index['tarefas'][name]['estado']}")
    if any(index["tarefas"][name]["estado"] == "erro_execucao" for name, _ in queue):
        raise SystemExit("Há erros de execução. O índice e os logs estão no Drive.")


if __name__ == "__main__":
    main()
