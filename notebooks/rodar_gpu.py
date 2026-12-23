"""Execução, na GPU, das tarefas que o roteiro deixa para o responsável pelo projeto.

Chamado pelo notebook ``colab_gpu_pesados.ipynb``. Cada tarefa grava log e resultados no
destino (Drive), é retomável e atualiza um índice e um ZIP ao terminar. Ver a tabela
"To be run by the owner" em ``se/ROADMAP.md``.
"""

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
# nome: (tipo, script, argumentos, arquivo de resumo, retomável por --resume-dir)
TASKS = {
    # Tempo do pré-condicionador multigrid contra o diagonal no dispositivo (DR-0004).
    "tempo_solver": ("ferramenta", "tools/measure_solver_time.py", ["--large"], None, False),
    # Estudo MBB completo com cada pré-condicionador: veredito e tempo dentro de um estudo.
    "ex02": ("exemplo", "examples/ex02_mbb_beam_2d.py", [], "ex02_summary.json", False),
    "ex02_diagonal": (
        "exemplo",
        "examples/ex02_mbb_beam_2d.py",
        ["--preconditioner", "diagonal"],
        "ex02_summary.json",
        False,
    ),
    # Estudo 3D completo (caso de validação TEC-VAL-007), com cada pré-condicionador.
    "ex05": ("exemplo", "examples/ex05_3d_showcase.py", [], "ex05_summary.json", True),
    "ex05_diagonal": (
        "exemplo",
        "examples/ex05_3d_showcase.py",
        ["--preconditioner", "diagonal"],
        "ex05_summary.json",
        True,
    ),
    # Estudo 3D em 96 x 48 x 48 células: critério de saída do bloco 2 (GPU de 16 GB).
    "ex05_48": (
        "exemplo",
        "examples/ex05_3d_showcase.py",
        ["--resolution", "48"],
        "ex05_summary.json",
        True,
    ),
    # Navier–Stokes completo (caso de validação TEC-VAL-004).
    "ex03_ns": (
        "exemplo",
        "examples/ex03_fluid_obstacle_2d.py",
        ["--navier-stokes"],
        "ex03_summary.json",
        True,
    ),
    # Etapa 10 do programa de vibração: tempo, memória e iterações de cada análise (DR-0007).
    "tempo_vibracao": ("ferramenta", "tools/measure_vibration_cost.py", ["--large"], None, False),
    # Barras finas e contraste alto, com cada pré-condicionador (DR-0004, revisão).
    "robustez": ("ferramenta", "tools/measure_robustness.py", ["--large"], None, False),
    # Estudo de vibração em 64 x 32 x 32 células, o dobro da resolução já estudada.
    "ex06_32": (
        "exemplo",
        "examples/ex06_vibration.py",
        ["--dim", "3", "--resolution", "32"],
        "ex06_summary.json",
        True,
    ),
}
GROUPS = {
    "bloco2": ["tempo_solver", "ex02", "ex02_diagonal", "ex05", "ex05_diagonal", "ex05_48", "ex03_ns"],
    "vibracao": ["tempo_vibracao", "robustez", "ex06_32"],
    "ambos": ["ex05", "ex03_ns"],
    **{name: [name] for name in TASKS},
}
PAIRS = [("ex02", "ex02_diagonal"), ("ex05", "ex05_diagonal")]
DONE = {"aprovado", "criterios_reprovados", "testes_reprovados", "concluido"}
COMPARISON = "comparacao-precondicionador.md"
INDEX = "tecton-colab-indice.json"


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def package(out):
    files = [
        out / INDEX,
        out / COMPARISON,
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
    if tasks.get(name, {}).get("estado") in DONE:
        print(f"{name} já terminou. Resultado preservado.", flush=True)
        return
    attempt = out / "tarefas" / name / uuid.uuid4().hex[:12]
    attempt.mkdir(parents=True)
    kind, _, _, summary_name, resumable = TASKS.get(name, ("testes", None, None, None, False))
    example = kind == "exemplo"
    if example:
        if mode == "smoke":  # miniatura: a resolução do preset, não a pedida
            args = [a for i, a in enumerate(args) if a != "--resolution" and args[i - 1] != "--resolution"]
        args = [
            *args,
            *(["--smoke"] if mode == "smoke" else []),
            "--seed",
            "0",
            "--pyvista",
            "--out",
            str(attempt),
            *(["--resume-dir", str(out / "checkpoints" / name)] if resumable else []),
        ]
    elif kind == "ferramenta":
        if mode == "smoke":
            small = ["--cases", "elasticity:16x8", "diffusion:16x16", "--repeats", "1"]
            args = [args[0], *(small if name == "tempo_solver" else ["--smoke"])]
        args = [*args, "--out", str(attempt)]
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
        summary = attempt / summary_name
        if summary.is_file():
            result = json.loads(summary.read_text())
            task.update(
                estado="aprovado" if result["accepted"] else "criterios_reprovados",
                criterios=result["acceptance"],
            )
    elif kind == "ferramenta":
        if proc.returncode == 0:
            task["estado"] = "concluido"
    elif (attempt / "junit.xml").is_file():
        suites = list(ET.parse(attempt / "junit.xml").iter("testsuite"))
        task["contagem"] = {
            key: sum(int(s.get(key, 0)) for s in suites)
            for key in ("tests", "errors", "failures", "skipped")
        }
        if proc.returncode in (0, 1):
            task["estado"] = "aprovado" if proc.returncode == 0 else "testes_reprovados"
    save_json(out / INDEX, index)
    compare(out, index)
    package(out)
    print(f"{name}: {task['estado']} ({task['segundos']:.1f} s). ZIP atualizado.", flush=True)


def compare(out, index):
    """Tabela multigrid contra diagonal para os pares de estudos já terminados."""
    tasks = index["tarefas"]
    rows = []
    for auto, diagonal in PAIRS:
        a, d = tasks.get(auto, {}), tasks.get(diagonal, {})
        if a.get("estado") not in DONE or d.get("estado") not in DONE:
            continue
        differ = sorted(
            k
            for k in set(a.get("criterios", {})) | set(d.get("criterios", {}))
            if a.get("criterios", {}).get(k) != d.get("criterios", {}).get(k)
        )
        rows.append(
            f"| {auto} | {a['estado']} | {d['estado']} | {', '.join(differ) or 'nenhum'} "
            f"| {a['segundos']:.0f} | {d['segundos']:.0f} | {d['segundos'] / a['segundos']:.1f}x |"
        )
    if not rows:
        return
    text = [
        "# Estudos completos: multigrid (padrão) contra diagonal, neste dispositivo",
        "",
        "Os tempos são do processo inteiro, incluída a compilação. Um estudo retomado depois de uma",
        "desconexão soma só a última execução; nesse caso o tempo não serve para comparar.",
        "",
        "| Estudo | Estado, multigrid | Estado, diagonal | Critérios que diferem | Tempo, multigrid (s) "
        "| Tempo, diagonal (s) | Ganho |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
        *rows,
        "",
    ]
    (out / COMPARISON).write_text("\n".join(text), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--casos", choices=sorted(GROUPS), default="bloco2")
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
    cases = [(name, [TASKS[name][1], *TASKS[name][2]]) for name in GROUPS[args.casos]]
    # As tarefas curtas e mais aguardadas vêm primeiro; a suíte de testes fica antes das duas
    # mais longas (3D em 96 x 48 x 48 e Navier–Stokes), para devolver resultados cedo.
    tests = test_modules(args.testes, env)
    long = [c for c in cases if c[0] in ("ex05_48", "ex03_ns")]
    queue = [c for c in cases if c not in long] + tests + long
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
