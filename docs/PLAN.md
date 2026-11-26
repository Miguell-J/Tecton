# Plano de Execução, Arquitetura e Fases
**Projeto:** Motor de Otimização Geométrica Multifísica (Neural SDF + Curvatura Média + Solvers Diferenciáveis)  
**Stack:** Python + JAX + Equinox + Optax (execução em GPU no Google Colab)  
**Escopo Dimensional:** Arquitetura geral $d \in \{2, 3\}$ — validação inicial em 2D, escalamento para 3D na Fase 4  
**Fonte de Verdade Matemática:** `docs/SPEC_MATH.tex`

---

## 1. Visão Geral da Arquitetura

O sistema separa completamente **geometria**, **física** e **otimização**. Nenhum componente do núcleo conhece o domínio específico de engenharia (aeroespacial, térmico, estrutural, acústico, etc.): novos fenômenos físicos entram como *plugins* que implementam um contrato matemático único.

| Camada | Pacote | Responsabilidade |
| :--- | :--- | :--- |
| **1. Núcleo Geométrico** | `src/geom/` | Rede Neural Implícita ($\phi_\theta(\mathbf{x})$ com *Fourier Features* / SIREN), projeção de fase $\rho_\theta = H_\varepsilon(-\phi_\theta)$, operadores diferenciais exatos via JAX AD ($\nabla \phi_\theta$, Eikonal, curvatura média $H$) e exportação de contornos/malhas (2D/3D). |
| **2. Contrato Físico & Adjunto** | `src/physics/` | Protocolo abstrato `PhysicsModule`, leis universais de interpolação material (SIMP, RAMP, Brinkman), diferenciador implícito genérico via `jax.lax.custom_vjp` (método adjunto *matrix-free*) e orquestrador de acoplamento multifísico. |
| **3. Plugins Físicos** | `src/physics/modules/` | Implementações independentes e combináveis de EDPs (ex.: Difusão Elíptica Genérica, Elasticidade Linear, Navier-Stokes-Brinkman, Helmholtz/Ondas). |
| **4. Otimizador** | `src/optim/` | Lagrangiano Aumentado para múltiplos objetivos e restrições arbitrárias ($g_i \le 0, h_j = 0$), agendador de continuação ($\varepsilon, p, \tau$) e loop de treinamento com logging/checkpointing para Colab. |

---

## 2. Estrutura do Repositório

    neural-geom-opt/
    |-- docs/
    |   |-- SPEC_MATH.tex                 # Contrato matemático imutável
    |   |-- PLAN.md                       # Este documento
    |-- src/
    |   |-- geom/
    |   |   |-- sdf.py                    # Neural SDF (MLP + Fourier Features / SIREN), d in {2, 3}
    |   |   |-- differential.py           # Gradiente, normal, Eikonal, curvatura média H via AD
    |   |   |-- projection.py             # Heaviside suave H_eps, delta_eps, máscaras fixas (design/non-design)
    |   |   |-- export.py                 # Marching Squares (2D) / Marching Cubes (3D -> STL/OBJ)
    |   |-- physics/
    |   |   |-- base.py                   # Protocolo PhysicsModule, estruturas State/Objective/Constraint
    |   |   |-- materials.py              # Interpolações universais: SIMP, RAMP, Brinkman, harmônica
    |   |   |-- adjoint.py                # Wrapper genérico jax.lax.custom_vjp (CG / BiCGSTAB / GMRES)
    |   |   |-- coupler.py                # Orquestrador multifísico (cascata unidirecional e ponto fixo)
    |   |   |-- modules/
    |   |       |-- diffusion.py          # Plugin 1: Difusão elíptica genérica (térmico/químico/eletrostático)
    |   |       |-- elasticity.py         # Plugin 2: Elasticidade linear (2D/3D)
    |   |       |-- fluid_brinkman.py     # Plugin 3: Navier-Stokes / Stokes com penalização de Brinkman
    |   |-- optim/
    |   |   |-- augmented_lagrangian.py   # Lagrangiano Aumentado (igualdades + desigualdades)
    |   |   |-- continuation.py           # Agendador de continuação (eps, p, tau)
    |   |   |-- trainer.py                # Loop interno/externo, métricas, checkpoints no Drive/disco
    |   |-- utils/
    |       |-- grid.py                   # Malha estruturada agnóstica à dimensão d in {2, 3}
    |       |-- viz.py                    # Plotagem 2D (contorno SDF, campos, convergência) e slices 3D
    |-- examples/
    |   |-- ex01_thermal_sink_2d.py       # Difusão/condução térmica 2D (volume fixo + curvatura)
    |   |-- ex02_mbb_beam_2d.py           # Elasticidade linear 2D (rigidez máxima sob restrição de massa)
    |   |-- ex03_fluid_obstacle_2d.py     # Escoamento Brinkman 2D (arrasto mínimo sob área/força alvo)
    |   |-- ex04_multiphysics_2d.py       # Acoplamento multifísico (Termo-Mecânico e Fluido-Estrutura)
    |   |-- ex05_3d_showcase.py           # Validação 3D com exportação STL
    |-- notebooks/
    |   |-- colab_runner.ipynb            # Notebook pronto para Google Colab (GPU T4/L4)
    |-- tests/
    |   |-- test_geom_differential.py     # Validação analítica de gradiente e curvatura média (2D/3D)
    |   |-- test_adjoint_gradients.py     # Teste adjunto vs. diferenças finitas em float64
    |   |-- test_augmented_lagrangian.py  # Convergência de restrições analíticas
    |   |-- test_multiphysics.py          # Consistência de acoplamento e balanço de energia/massa
    |-- pyproject.toml
    |-- Makefile                          # test, lint, typecheck, format

---

## 3. Plano de Execução por Fases

### Fase 0 — Fundação & Núcleo Geométrico (2D/3D)
* **Objetivo:** Estruturar o repositório JAX/Equinox/Optax e validar o motor geométrico implícito com curvatura média exata via diferenciação automática.
* **Entregáveis:**
  * Estrutura de pacotes, `pyproject.toml`, `Makefile` e suporte a `jax_enable_x64` nos testes numéricos.
  * `src/utils/grid.py`: grade cartesiana genérica suportando `ndim=2` e `ndim=3`.
  * `src/geom/sdf.py`, `projection.py` e `differential.py`: Neural SDF com *Fourier Features*, projeção $H_\varepsilon(-\phi_\theta)$, perda Eikonal ($\|\nabla\phi_\theta\| = 1$), perímetro/área e curvatura média exata $H(\mathbf{x})$ via `jax.grad` + `jax.vmap`.
  * Demonstração geométrica pura: evoluir uma forma 2D irregular sob fluxo por curvatura média com conservação de área (convergindo suavemente para um círculo) e validar em 3D (esfera).
* **Critério de Aceite (*Definition of Done*):**
  * `pytest` valida que a curvatura média $H$ calculada por AD em um círculo de raio $R$ (2D) e em uma esfera de raio $R$ (3D) coincide com $1/R$ com erro relativo $< 10^{-5}$.
  * A perda Eikonal estabiliza $\|\nabla\phi_\theta\|_2 \approx 1 \pm 0.05$ em todo o domínio.

### Fase 1 — Contrato Universal de Física, Método Adjunto e Plugin de Difusão
* **Objetivo:** Implementar a abstração genérica de módulos físicos (`PhysicsModule`), a diferenciação implícita (`custom_vjp`) e validá-la em uma EDP elíptica canônica (difusão/condução).
* **Entregáveis:**
  * `src/physics/base.py` e `materials.py`: contrato `PhysicsModule`, leis SIMP, RAMP e Brinkman.
  * `src/physics/adjoint.py`: diferenciador implícito *matrix-free* com `jax.lax.custom_vjp` usando Gradientes Conjugados (CG) para operadores simétricos e BiCGSTAB/GMRES para operadores gerais.
  * `src/physics/modules/diffusion.py`: solver de difusão escalar $-\nabla \cdot (k(\rho)\nabla T) = q(\rho)$ com condições de contorno de Dirichlet e Neumann configuráveis (aplicável a condução térmica, difusão química ou eletrostática).
  * `examples/ex01_thermal_sink_2d.py`: problema clássico de otimização de dissipação térmica 2D (árvore condutora sob restrição de volume).
* **Critério de Aceite:**
  * Teste em `float64`: o gradiente $\frac{dJ}{d\rho}$ retornado pelo método adjunto coincide com diferenças finitas centrais com erro relativo $< 10^{-4}$ em pontos aleatórios da grade.
  * O exemplo 2D converge para canais condutores suaves e conectados em menos de 2 minutos na GPU T4 do Colab, com uso constante de VRAM ($O(1)$ em relação às iterações do solver).

### Fase 2 — Otimizador com Lagrangiano Aumentado e Plugin de Elasticidade Linear
* **Objetivo:** Introduzir o otimizador formal para múltiplas restrições e validar o segundo domínio físico (mecânica dos sólidos).
* **Entregáveis:**
  * `src/optim/augmented_lagrangian.py`, `continuation.py` e `trainer.py`: Lagrangiano Aumentado completo (igualdades e desigualdades), continuação de $\varepsilon$ e $p$, salvamento de histórico e checkpoints.
  * `src/physics/modules/elasticity.py`: solver *matrix-free* de elasticidade linear (tensão plana / deformação plana em 2D, 3D completo) com penalização SIMP e restrição de complacência / tensão agregada ($p$-norma de von Mises).
  * Suporte a regiões fixas (`design_mask`, regiões sempre sólidas para apoios/cargas e regiões sempre vazias).
  * `examples/ex02_mbb_beam_2d.py`: benchmark clássico da viga MBB sob restrição rígida de fração de volume e regularização por curvatura média.
* **Critério de Aceite:**
  * Teste de gradiente adjunto da elasticidade passa com erro relativo $< 10^{-4}$ em `float64`.
  * Na viga MBB 2D, o Lagrangiano Aumentado satisfaz a restrição de massa com violação $< 1\%$ e produz uma treliça ótima lisa, livre de artefatos de tabuleiro.

### Fase 3 — Plugin de Fluidos (Brinkman) e Orquestrador Multifísico Genérico
* **Objetivo:** Habilitar o acoplamento entre quaisquer módulos físicos e validar tanto problemas de fluidos quanto sistemas multifísicos acoplados.
* **Entregáveis:**
  * `src/physics/modules/fluid_brinkman.py`: solver de Stokes / Navier-Stokes laminar estacionário com penalização de Brinkman $+\alpha(\rho)\mathbf{v}$ (cálculo de dissipação viscosa, arrasto e força transversal).
  * `src/physics/coupler.py`: orquestrador genérico que compõe uma lista arbitrária de `PhysicsModule` e mapas de acoplamento (ex.: `Thermal -> Elasticity` via deformação térmica; `Fluid -> Elasticity` via força de corpo de Brinkman $\alpha(\rho)\mathbf{v}$; `Fluid -> Thermal` via advecção-difusão).
  * Adjunto acoplado (encadeamento reverso no caso unidirecional e sistema adjunto iterativo no caso bidirecional).
  * `examples/ex03_fluid_obstacle_2d.py` e `examples/ex04_multiphysics_2d.py`.
* **Critério de Aceite:**
  * Teste de gradiente adjunto acoplado passa com erro relativo $< 10^{-3}$ contra diferenças finitas.
  * `ex03` produz um perfil hidrodinâmico/aerodinâmico suave que reduz a potência dissipada mantendo área fixa.
  * `ex04` demonstra convergência simultânea de dois módulos físicos acoplados (ex.: termo-mecânico e fluido-estrutura) respeitando todas as restrições do Lagrangiano Aumentado.

### Fase 4 — Generalização 3D, Escalamento para Colab e Exportação CAD
* **Objetivo:** Ativar a execução plena em $d = 3$ dentro do orçamento de VRAM do Google Colab (16 GB) e exportar geometrias fabricáveis.
* **Entregáveis:**
  * Validação dos solvers *matrix-free* e da Neural SDF em grades 3D ($32^3$ a $64^3$) com pré-condicionamento diagonal (Jacobi) nos solvers de Krylov.
  * `src/geom/export.py`: extração de isossuperfície $\phi_\theta(\mathbf{x}) = 0$ via Marching Cubes exportando arquivos `.stl` / `.obj` fechados (*watertight*).
  * `examples/ex05_3d_showcase.py` e `notebooks/colab_runner.ipynb` documentado de ponta a ponta.
* **Critério de Aceite:**
  * Otimização 3D (difusão 3D ou elasticidade 3D em grade $48^3$) executa sem estouro de VRAM na GPU T4 do Colab.
  * Malha `.stl` gerada abre limpa em visualizadores CAD/3D sem faces degeneradas ou buracos na superfície.

---

## 4. Prompt Inicial Sugerido para o Claude

> Leia `docs/SPEC_MATH.tex`, `docs/PLAN.md` e `CLAUDE.md`. Implemente **exclusivamente a Fase 0**, mantendo o código 100% agnóstico ao domínio de engenharia e compatível com `ndim in {2, 3}`. Antes de escrever código, confirme a estrutura de arquivos e os testes analíticos de curvatura média (círculo 2D e esfera 3D) e perda Eikonal que serão executados para validar a entrega.