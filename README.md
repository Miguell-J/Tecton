# Tecton — Motor de Otimização Geométrica Multifísica

Neural SDF (Fourier Features / SIREN) + curvatura média exata por AD + solvers de EDP
*matrix-free* diferenciáveis pelo método adjunto (`jax.custom_vjp`) + Lagrangiano Aumentado,
em Python/JAX/Equinox/Optax. Agnóstico ao domínio e à dimensão (`ndim ∈ {2, 3}`).

Fontes de verdade: [`docs/SPEC_MATH.tex`](docs/SPEC_MATH.tex) (contrato matemático),
[`docs/PLAN.md`](docs/PLAN.md) (arquitetura e fases), [`CLAUDE.md`](CLAUDE.md) (guardrails),
[`docs/ERRATA.md`](docs/ERRATA.md) (inconsistências da especificação, correções e verificação
formal em Lean 4 — [`lean/SpecVerification.lean`](lean/SpecVerification.lean), 33 teoremas).

## Estado das fases

| Fase | Conteúdo | Estado |
| :--- | :--- | :--- |
| 0 | grade, Neural SDF, projeção, operadores diferenciais, fluxo por curvatura (ex00) | concluída |
| 1 | `PhysicsModule`, materiais, adjunto (CG/MINRES/COCR/BiCGSTAB/GMRES), difusão, ex01 | concluída |
| 2 | Lagrangiano Aumentado, continuação, trainer, elasticidade, ex02 | concluída |
| 3 | Stokes/Navier–Stokes–Brinkman (MAC), acoplador multifísico, ex03, ex04 | concluída |
| 4 | Marching Squares/Cubes → STL/OBJ fechado, escala 3D, ex05, notebook Colab | concluída |

Os testes incluem os exemplos em miniatura. A rodada completa em CPU verificou o fluxo por curvatura em 2D e 3D e os quatro critérios de aceite do obstáculo de Stokes. A documentação reúne as restrições finais, os casos interrompidos e as medições de cobertura. [Resultados dos exemplos completos](docs/VALIDACAO_LOCAL.md)

## Instalação

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"            # CPU
pip install -e ".[dev,gpu]"        # GPU NVIDIA (CUDA 12), ex.: Colab
```

## Executar os exemplos

Requisitos de memória (RAM livre): `--smoke` ~0,6 GB; `--quick` ~1 GB; completa ~1,5–3 GB
(medido: sem crescimento de memória entre iterações). Em GPU use `pip install -e ".[gpu]"`.

```bash
python examples/ex00_mean_curvature_flow.py --ndim 2       # fluxo por curvatura (círculo); --ndim 3 (esfera)
python examples/ex01_thermal_sink_2d.py                    # árvore condutora (difusão, V* = 0.3)
python examples/ex02_mbb_beam_2d.py                        # viga MBB (elasticidade, V* = 0.5)
python examples/ex03_fluid_obstacle_2d.py                  # obstáculo de arrasto mínimo (Stokes–Brinkman)
python examples/ex03_fluid_obstacle_2d.py --navier-stokes  # idem com convecção (Re = 20)
python examples/ex04_multiphysics_2d.py --case thermo      # termo-mecânico acoplado
python examples/ex04_multiphysics_2d.py --case fsi         # fluido-estrutura acoplado
python examples/ex05_3d_showcase.py                        # viga em balanço 3D + STL fechado
python examples/ex06_vibration.py                          # frequência natural máxima; --dim 3 para 3D
python examples/ex06_vibration.py --objective response     # menor vibração sob uma força harmônica; --damping para amortecimento
# acrescente --quick (reduzida) ou --smoke (miniatura, valida o pipeline em segundos)
```

Para executar o ex05 3D, os testes pesados e o ex03 Navier–Stokes em GPU, use [Abrir a rodada de GPU no Colab](https://colab.research.google.com/github/Miguell-J/Tecton/blob/main/notebooks/colab_gpu_pesados.ipynb). Escolha GPU, execute todas as células e autorize o Drive. Os checkpoints, logs e o ZIP ficam em `Meu Drive/Tecton-Colab`.

Notebook geral para o Google Colab: [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb)
(instala, verifica a GPU, roda testes e todos os exemplos, mostra as figuras e baixa o STL).

Cada execução grava em `outputs/ex0N/`:

* `ex0N_result.png` — **geometria convergida** (ρ com o contorno φ = 0; cortes em 3D), campo
  físico (temperatura / von Mises / |v|), **curva de perda** (L_A por passo e objetivo por
  iteração externa) e **curvas de restrição** (violação v_k em escala log e volume vs. alvo);
* `ex05_design.stl` / `.obj` — malha da isossuperfície φ = 0 (fechada, orientada);
* `ex0N_summary.json` — métricas finais e o veredito de cada critério de aceite;
* `ex0N_history.json` — histórico completo (λ, μ, τ, ε, p, métricas por iteração).

Ao final é impresso um quadro **PASS/FAIL** com os critérios do `CLAUDE.md` §5:

* ex01: violação de volume < 1%, condutor conexo e ligado ao sumidouro, sem tabuleiro,
  complacência térmica reduzida;
* ex02: violação de massa < 1%, sem tabuleiro, treliça conexa, complacência reduzida;
* ex03: área fixa (erro < 1%), potência dissipada reduzida, corpo alongado, obstáculo único;
* ex04: restrição de material < 1%, dois módulos convergidos, objetivo acoplado reduzido;
* ex05: violação de volume < 1%, complacência reduzida, STL fechado e sem faces degeneradas;
* ex06: violação de volume < 1%, peça conexa, resultado modal válido (nenhum modo do material residual),
  frequência aumentada ou amplitude reduzida, força longe de ressonância.

### Ajuste sem editar código

Todos os exemplos aceitam: `--resolution`, `--outer`, `--inner`, `--lr`, `--volume-fraction`,
`--beta-eik`, `--beta-area`, `--beta-curv`, `--seed`, `--out` e a **continuação da largura de
interface ε** (`--eps0-cells`, `--eps-min-cells`, `--eps-decay`; ε em múltiplos do espaçamento
h, padrão 3h → h com fator 0.85 por iteração externa). Se a Neural SDF "travar" (perda
estagnada com projeto cinza), aumente `--eps0-cells` (ex.: 5) e/ou desacelere a continuação
(`--eps-decay 0.9`) e aumente `--outer`.

Observação: o objetivo J pode **subir** ao longo das iterações externas — é o efeito esperado da
continuação de p (SIMP 1 → 3 penaliza densidades intermediárias) e de τ; a convergência é
avaliada pela violação v_k e pelos critérios finais.

### Conectividade e PyVista

Para controlar a robustez de uma ligação, use `--lambda2-min 0.10` nos exemplos ex01 a ex05. O limite é uma fração do segundo autovalor da caixa cheia. O resumo registra a medida no sólido binarizado e o valor suavizado durante a otimização. [Método espectral e teste das pontes](docs/CONECTIVIDADE_ESPECTRAL.md)

Os exemplos ex01 a ex05 aceitam `--connected` para incluir uma restrição de persistência H₀ no treinamento. O aceite final usa a contagem das componentes sólidas por faces. Instale `pip install -e ".[dev,pyvista]"` e acrescente `--pyvista` para exportar densidade, etiquetas das componentes e campos físicos em VTK. [Formulação, limitações e visualização interativa](docs/CONECTIVIDADE_PYVISTA.md)

## Arquivo de estudo e linha de comando

Um estudo de elasticidade linear pode ser escrito como dados, em unidades SI, e executado por um comando:

```bash
tecton check examples/studies/mbb-beam.yaml   # valida e mostra o estudo e as escalas de referência
tecton run examples/studies/mbb-beam.yaml     # executa; resultados em outputs/mbb-beam/
```

O Tecton tira as escalas de referência do próprio estudo, resolve o problema adimensional e devolve os resultados em SI, com as escalas e um manifesto de reprodução no resumo. Formato e limites: [`se/icd/ICD-003-study-file.md`](se/icd/ICD-003-study-file.md).

## Exportação CAD e escala 3D

`tecton/geom/export.py` extrai φ = 0 por Marching Squares (2D → OBJ/SVG) e Marching Cubes (3D →
STL/OBJ) com **tabelas geradas algoritmicamente** e regra de separação nas faces ambíguas
consistente entre vizinhos; laços com mais de 3 vértices são triangulados a partir de um vértice
central. Verificado nos testes: malhas sempre **fechadas, orientadas (normais exteriores) e sem
faces degeneradas** — inclusive para campos aleatórios e φ = 0 exatamente nos nós; esfera com
χ = 2 e volume a 1%, toro com χ = 0.

Memória do gradiente adjunto completo estimada pelo XLA (solves em float64): elasticidade 3D
48³ (353 mil gdl) ≈ 155 MiB; difusão 48³ ≈ 52 MiB — ~1% dos 16 GB de uma T4, linear no número
de graus de liberdade e **independente do número de iterações** do solver (testado).

## Limitações conhecidas

* O pré-condicionador do escoamento é diagonal por blocos (Jacobi na velocidade, diagonal do
  complemento de Schur na pressão): as iterações crescem com a malha. Stokes usa MINRES
  (robusto); **Navier–Stokes** usa GMRES com reinício grande e é **experimental em malhas
  finas** com o pré-condicionador padrão. O ex03 aceita `--multigrid` para aplicar um ciclo V no bloco de velocidade. [Validação e próximos passos](docs/MULTIGRID.md)
* O termo advectivo da difusão é Galerkin padrão (adequado para Péclet de célula moderado).
* A configuração completa do exemplo térmico com o CG corrigido satisfez o limite de volume e reduziu a complacência, mas gerou 21 componentes sólidos. [Critérios de aceite por caso](docs/VALIDACAO_LOCAL.md)

## Política de precisão

Rede neural e termos geométricos em **float32** (limitados por computação; FP64 é ~32× mais
lento em GPUs como a T4). Solves de EDP em **float64** (Krylov é limitado por banda de memória:
custo ~2×). Em float32 o CG estaciona no piso κ·ε_máq (medido: resíduo verdadeiro 1.8e-3 na
MBB 60×20) e o motor, por segurança, **envenena com NaN** estados não convergidos — o
`Trainer` aborta com mensagem informativa em vez de usar um estado errado. `PhysicsModule.solve`
computa no tipo promovido entre ρ e as constantes do módulo (`dtype=` no construtor); os
exemplos ativam `jax_enable_x64`.

O CG recalcula o resíduo verdadeiro quando a recorrência indica convergência e reinicia a direção se ainda houver erro acima da tolerância. [Diagnóstico e validação por diferenças finitas](docs/RESIDUO_CG.md)

## Testes e qualidade

```bash
python -m pytest                 # suíte completa (warnings = erro; float64 nos testes numéricos)
python -m pytest -m "not slow"   # sem os experimentos longos
python -m ruff check src tests examples
python -m mypy
```

Em máquinas com pouca RAM, rode um arquivo de teste por processo
(`for f in tests/test_*.py; do python -m pytest "$f"; done`).

## Licença

MIT — ver [`LICENSE`](LICENSE).
