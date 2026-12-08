# CLAUDE.md — Guardrails de Engenharia (Motor de Otimização Geométrica Multifísica)

Este arquivo define regras obrigatórias para qualquer implementação neste repositório (**Motor de Otimização Geométrica Multifísica** em Python + JAX + Equinox + Optax, rodando em GPU no Google Colab).

Antes de escrever ou alterar código, consulte sempre as fontes de verdade:
- `docs/SPEC_MATH.tex`: contrato matemático imutável (Neural SDF, curvatura média, contrato de EDPs, método adjunto e Lagrangiano Aumentado).
- `docs/PLAN.md`: arquitetura modular, plugins de referência e escopo das fases.

---

## 0. Organização de Engenharia (leia primeiro)

O repositório tem três camadas. Toda mudança passa por elas.

| Camada | Pasta | Para quê |
| :--- | :--- | :--- |
| Sistema | `se/` | O que o Tecton deve cumprir e como se prova: plano (`SEMP.md`), requisitos (`requirements/`), interfaces (`icd/`), riscos, decisões, portões. |
| Specs | `specs/` | Comportamento de cada capacidade, cenário a cenário. |
| Mudanças | `changes/` | Uma pasta por mudança: `proposal.md`, `design.md`, `tasks.md`. |

**Para continuar o trabalho, comece por `se/ROADMAP.md`**: ele diz em que estado o projeto está, qual é a próxima ação e o que cada bloco exige para abrir e fechar. Atualize-o sempre que uma mudança for aceita ou uma decisão for tomada.

Regras que valem para qualquer sessão:

1. **Nenhuma decisão matemática sem o consentimento do responsável pelo projeto.** Classifique toda mudança (`se/SEMP.md` §5.5): **M0** não altera nenhum número; **M1** mesma matemática, aritmética diferente; **M2** muda o problema resolvido. M1 e M2 exigem um registro de decisão aprovado em `se/decisions/math/`, em LaTeX, que comece explicando a escolha em linguagem direta. Quem implementa prepara a escolha; não escolhe.
2. **Toda mudança abre uma pasta em `changes/`** (`changes/README.md`). Comportamento novo vem com requisito, cenário e teste, nessa ordem.
3. **Os testes rodam no GitHub Actions, não nesta máquina** (pouca memória e disco). Uma mudança M0 é aceita com CI verde e sem regressão contra `se/baseline/` (`tools/baseline.py`); a matriz de verificação (`tools/rvm.py`) não pode ter lacunas.
4. **Documentos de sistema em inglês.** `docs/SPEC_MATH.tex` não é editado; desvios vão para `docs/ERRATA.md`.
5. **O pacote de importação é `tecton`** (`from tecton.physics.adjoint import ...`).

---

## 1. Protocolo de Trabalho e Controle de Escopo

1. **Uma fase por vez:** implemente exclusivamente a fase solicitada pelo usuário. Não antecipe módulos físicos ou scripts de fases futuras.
2. **Planeje antes de codar:** antes de criar ou editar arquivos, apresente brevemente o plano de arquivos e os testes numéricos que validarão a entrega.
3. **Sem alterações silenciosas da matemática:** se encontrar qualquer ambiguidade ou instabilidade numérica em `docs/SPEC_MATH.tex`, reporte explicitamente antes de alterar a formulação.
4. **Proibido encerrar uma fase sem rodar testes:** execute `pytest` (incluindo os testes em `float64` de gradiente/curvatura) antes de declarar a fase concluída.

---

## 2. Guardrails de Arquitetura (Agnóstico ao Domínio e à Dimensão)

### 2.1 Zero Acoplamento a Domínios Específicos no Núcleo
- Os pacotes `src/tecton/geom/`, `src/tecton/optim/`, `src/tecton/utils/` e `src/tecton/physics/{base,materials,adjoint,coupler}.py` devem ser **100% agnósticos ao domínio de engenharia**.
- **Proibido** usar nomenclatura específica de aplicação (como `wing`, `airfoil`, `beam`, `heatsink`) dentro do núcleo. Nomes de aplicação existem exclusivamente em `examples/` e `notebooks/`.
- Qualquer novo fenômeno físico deve ser adicionável criando apenas um novo arquivo em `src/tecton/physics/modules/` que implementa o protocolo `PhysicsModule`, sem editar `src/tecton/geom/` ou `src/tecton/optim/`.

### 2.2 Código Agnóstico à Dimensão ($d \in \{2, 3\}$)
- Não duplique classes como `NeuralSDF2D` / `NeuralSDF3D` ou `Grid2D` / `Grid3D`.
- Todas as funções de geometria (`sdf.py`, `differential.py`, `projection.py`) e utilitários de malha (`grid.py`) devem operar sobre coordenadas genéricas de forma `(..., ndim)` com `ndim in (2, 3)`.
- No cálculo da curvatura média $H(\mathbf{x}) = \frac{1}{d - 1} \nabla \cdot \mathbf{n}(\mathbf{x})$, usar sempre `ndim - 1` (não fixar fator `0.5` em 2D).

---

## 3. Guardrails de JAX, Diferenciação e Performance (Colab GPU)

### 3.1 Disciplina Estrita em JAX
- Todas as funções dentro de `jax.jit` devem ser **puras** (sem mutação de estado Python, sem listas dinâmicas modificadas in-place, sem `print` fora de `jax.debug.print`).
- Evite recompilações silenciosas do XLA: marque hiperparâmetros estruturais (`ndim`, `grid_shape`, `max_iter`) como estáticos (`static_argnums` / `eqx.filter_jit`).
- Use `jax.vmap` para avaliar $\phi_\theta(\mathbf{x})$, $\nabla\phi_\theta(\mathbf{x})$ e $H(\mathbf{x})$ sobre todos os pontos da grade — **nunca** use laços `for` em Python sobre voxels/células.

### 3.2 Memória $O(1)$ via Método Adjunto (`custom_vjp`)
- **PROIBIDO** retropropagar gradientes desenrolando iterações de solvers de EDP (`cg`, `gmres`, `bicgstab`, ponto fixo) através do autodiff padrão.
- Todo solver em `src/tecton/physics/modules/` deve ser encapsulado pelo diferenciador implícito em `src/tecton/physics/adjoint.py` usando `jax.lax.custom_vjp`.
- Operadores lineares devem ser **matrix-free** (funções `matvec(v)` operando diretamente nos arrays da grade). **Nunca** montar matrizes esparsas ou densas de tamanho $N \times N$ na memória, pois isso inviabiliza o escalamento para 3D na GPU T4 (16 GB) do Colab.

### 3.3 Estabilidade Numérica
- Proteger todas as normalizações de gradiente com $\delta \approx 10^{-6}$: `norm = jnp.sqrt(jnp.sum(g**2, axis=-1) + 1e-12)`.
- Garantir contraste finito nas leis de interpolação material ($\chi_{\min} > 0$, ex.: $10^{-4} \chi_{\max}$) para evitar operadores singulares no solver linear.
- Implementar checagem explícita de `NaN`/`Inf` no loop do `trainer.py` com *early abort* informativo.

---

## 4. Guardrails de Verificação Matemática (Obrigatórios)

1. **Verificação Analítica de Curvatura Média (Fase 0):**
   - Testar `mean_curvature` contra $\phi(\mathbf{x}) = \|\mathbf{x}\|_2 - R$ em 2D ($H = 1/R$) e 3D ($H = 1/R$) em `float64`, exigindo erro relativo $< 10^{-5}$.
2. **Verificação Adjunto vs. Diferenças Finitas (Fases 1, 2 e 3):**
   - Todo novo `PhysicsModule` e todo acoplamento em `coupler.py` **deve** ter um teste dedicado em `tests/test_adjoint_gradients.py` rodando com `jax.config.update("jax_enable_x64", True)`.
   - Comparar o gradiente adjunto $\frac{dJ}{d\rho}$ com diferenças finitas centrais em pelo menos 10 células aleatórias da grade, exigindo erro relativo $< 10^{-4}$ (módulo isolado) e $< 10^{-3}$ (acoplado).
3. **Verificação de Continuação e Restrições:**
   - Garantir que o Lagrangiano Aumentado reduz efetivamente a violação das restrições $v_k$ nos testes sintéticos antes de aplicá-lo a EDPs reais.

---

## 5. Checklist de Verificação por Fase (Definition of Done)

Não avance para a próxima fase até que todos os itens da fase atual estejam concluídos e validados.

### Fase 0 — Fundação & Núcleo Geométrico (2D/3D)
- [ ] Estrutura de pastas conforme `docs/PLAN.md`, `pyproject.toml` e `Makefile` funcionais.
- [ ] `grid.py` gera coordenadas e metadados para `ndim in {2, 3}`.
- [ ] `sdf.py`, `projection.py` e `differential.py` implementam Neural SDF (*Fourier Features*), $H_\varepsilon(-\phi_\theta)$, $\delta_\varepsilon(\phi_\theta)$, perda Eikonal e curvatura média $H$ via `jax.vmap` + AD.
- [ ] `pytest` confirma erro relativo $< 10^{-5}$ na curvatura média analítica de círculo (2D) e esfera (3D) em `float64`.
- [ ] Experimento de validação geométrica pura (fluxo por curvatura média com área preservada) converge sem instabilidade.

### Fase 1 — Contrato de Física, Método Adjunto e Plugin de Difusão
- [ ] `base.py` e `materials.py` definem o protocolo `PhysicsModule` e leis SIMP/RAMP/Brinkman.
- [ ] `adjoint.py` implementa diferenciação implícita *matrix-free* com `jax.lax.custom_vjp` (CG e BiCGSTAB/GMRES).
- [ ] `modules/diffusion.py` resolve $-\nabla\cdot(k(\rho)\nabla T) = q(\rho)$ em 2D/3D de forma *matrix-free*.
- [ ] Teste adjunto vs. diferenças finitas em `float64` passa com erro relativo $< 10^{-4}$.
- [ ] `examples/ex01_thermal_sink_2d.py` converge para geometria condutora suave e conexa em GPU do Colab.

### Fase 2 — Lagrangiano Aumentado e Plugin de Elasticidade Linear
- [ ] `augmented_lagrangian.py`, `continuation.py` e `trainer.py` implementam laço interno/externo, atualização de $(\boldsymbol{\lambda}, \boldsymbol{\mu}, \tau)$ e continuação de $(\varepsilon, p)$.
- [ ] `modules/elasticity.py` resolve elasticidade linear *matrix-free* com suporte a `design_mask` (regiões fixas sólidas/vazias).
- [ ] Teste adjunto vs. diferenças finitas da elasticidade em `float64` passa com erro relativo $< 10^{-4}$.
- [ ] `examples/ex02_mbb_beam_2d.py` satisfaz restrição de massa ($< 1\%$ de violação) e gera treliça lisa sem artefatos de tabuleiro.

### Fase 3 — Plugin de Fluidos (Brinkman) e Orquestrador Multifísico
- [ ] `modules/fluid_brinkman.py` resolve escoamento laminar estacionário com penalização de Brinkman $+\alpha(\rho)\mathbf{v}$.
- [ ] `coupler.py` suporta composição de 2 ou mais `PhysicsModule` com passagem de campos acoplados e diferenciação adjunta acoplada.
- [ ] Teste adjunto acoplado vs. diferenças finitas passa com erro relativo $< 10^{-3}$.
- [ ] `examples/ex03_fluid_obstacle_2d.py` e `examples/ex04_multiphysics_2d.py` convergem satisfazendo todas as restrições do Lagrangiano Aumentado.

### Fase 4 — Generalização 3D, Escalamento Colab e Exportação CAD
- [ ] Solvers *matrix-free* com pré-condicionador diagonal rodam em grades 3D ($32^3$ a $64^3$) dentro de 16 GB de VRAM (Colab T4).
- [ ] `src/tecton/geom/export.py` extrai isossuperfície $\phi_\theta = 0$ via Marching Cubes para `.stl`/`.obj` fechado.
- [ ] `examples/ex05_3d_showcase.py` e `notebooks/colab_runner.ipynb` executam de ponta a ponta sem intervenção manual.