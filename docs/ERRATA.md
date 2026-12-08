# Errata e Verificação Formal da Especificação (`docs/SPEC_MATH.tex`)

`SPEC_MATH.tex` é o contrato matemático do projeto e **não foi editado**. Este documento
registra as inconsistências encontradas, a correção adotada no código e a prova formal em
Lean 4 + Mathlib de cada afirmação (guardrail §1.3: nenhuma alteração silenciosa da matemática).

## Registro da verificação

| Item | Valor |
| :--- | :--- |
| Arquivo verificado | `lean/SpecVerification.lean` (5 seções, 33 teoremas) |
| Toolchain | `Lean v4.37.0-rc1` + Mathlib (versão "Latest Mathlib" do editor oficial `live.lean-lang.org`) |
| Data | 2026-11-26 |
| Resultado | 0 erros, 0 avisos; todo teorema depende **apenas** de `[propext, Classical.choice, Quot.sound]` (nenhum `sorry`/`axiom` novo) |
| SHA-256 do arquivo verificado | `17247475f144c12abc2d9bec1e31303970678abe61f23dbaf21932a8551508b0` |

Reprodução: `cd lean && lake exe cache get && lake build` (exige ~6 GB para a Mathlib), ou
colar o arquivo em <https://live.lean-lang.org> com o projeto "Latest Mathlib". O hash permite
conferir que o arquivo versionado é idêntico ao verificado
(`python -c "import hashlib;print(hashlib.sha256(open('lean/SpecVerification.lean','rb').read()).hexdigest())"`).

---

## E1 — Lei de penalização de Brinkman (inconsistência → corrigida)

**Especificação (§3, item 1):** `α(ρ) = α_max · q_α ρ / (1 + q_α(1 − ρ))`, com `α_max` descrito
como o valor máximo da penalização.

**Problema (provado):**
- `alphaSpec_one`: `α(1) = q_α · α_max` — o valor no sólido **não** é `α_max` quando `q_α ≠ 1`
  (`alphaSpec_one_ne`);
- `alphaSpec_q_zero`: para `q_α = 0` a penalização se anula **identicamente** (o sólido
  deixaria de bloquear o escoamento).

**Correção adotada:** `α(ρ) = α_max · ρ / (1 + q_α(1 − ρ))`. Propriedades provadas:
- `alphaCorr_zero`, `alphaCorr_one`: `α(0) = 0`, `α(1) = α_max`;
- `alphaCorr_eq_alphaSpec_div`: para `q_α ≠ 0` é exatamente a lei da especificação dividida por
  `q_α` — **mesma forma/convexidade**, apenas normalizada;
- `alphaCorr_eq_ramp`: coincide com a interpolação RAMP da própria especificação com
  `χ_min = 0`, `χ_max = α_max`;
- `one_le_denom`, `alphaCorr_strictMonoOn`, `alphaCorr_mem_Icc`: denominador ≥ 1, lei
  estritamente crescente em `[0, 1]` e limitada a `[0, α_max]`.

**No código:** `tecton/physics/materials.py::Brinkman` usa a forma corrigida por padrão
(`normalized=True`); a forma literal da especificação permanece disponível com
`normalized=False` para reprodutibilidade.

## E2 — Critério de aceite Eikonal "‖∇φ‖ ≈ 1 ± 0,05 em todo o domínio" (impossível → restrito à banda)

**Problema (provado, `exists_fderiv_eq_zero_of_neg_inside`, `not_forall_eikonal_band`):** se
`K` é compacto, `φ` é diferenciável, `φ < 0` em algum ponto de `K` e `φ ≥ 0` na fronteira de
`K`, então existe `x` no interior de `K` com `∇φ(x) = 0`. Logo nenhuma `φ` diferenciável com
região sólida limitada satisfaz `‖∇φ‖ ∈ [0,95; 1,05]` em todo o domínio (vale em qualquer
espaço normado real, em particular `ℝ²`, `ℝ³`).

**Correção adotada:** o critério é avaliado numa **banda tubular** `{|φ| < b}` em torno de
`Γ = {φ = 0}` (que evita o eixo medial), reportando também a fração de `Ω` dentro da tolerância.
`norm_fderiv_sdf_ball` prova que o critério corrigido é satisfazível: a SDF exata da bola,
`φ(y) = ‖y‖ − R`, tem `‖∇φ‖ = 1` em todo `y ≠ 0`.

**No código:** `tecton/geom/differential.py::eikonal_diagnostics` (desvio máximo/médio na banda e
fração do domínio). Observado no experimento Ex00: mínimo de `‖∇φ_θ‖` em Ω ≈ 0,1 (ponto
crítico interior previsto pelo teorema) com desvio na banda < 0,05.

## Verificações de consistência (especificação correta, formalizada)

| Afirmação da especificação | Teoremas |
| :--- | :--- |
| `δ_ε(φ) = dH_ε/ds|_{s=−φ} = ρ(1 − ρ)/ε` (Eq. delta) | `hasDerivAt_heav`, `delta_eq` |
| Forma estável `ρ(1−ρ) = σ(z)σ(−z)`, `z = φ/ε` (usada em `tecton/geom/projection.py`) | `one_sub_inv_one_add_exp`, `rho_mul_one_sub_rho` |
| `0 < H_ε < 1`, `δ_ε ≤ 1/(4ε)` | `heav_pos`, `heav_lt_one`, `delta_le` |
| Sistema adjunto `(∂R/∂U)ᵀΨ = −(∂L/∂U)ᵀ` e `dL/dρ = ∂L/∂ρ + Ψᵀ∂R/∂ρ` (Eqs. adjoint_sys/adjoint_grad) | `mul_dU`, `transpose_mulVec_psi`, `direct_eq_adjoint` |
| Termo PHR do Lagrangiano Aumentado (Eq. aug_lag): ramos ativo/inativo | `phr_of_nonneg`, `phr_of_nonpos` |
| O termo PHR é C¹ e sua derivada é a atualização `μ⁺ = max(0, μ + τg)` | `hasDerivAt_max_zero_sq`, `hasDerivAt_phr`, `deriv_phr`, `contDiff_one_phr` |
| A derivada do termo de igualdade é a atualização `λ⁺ = λ + τh` | `hasDerivAt_eq_term` |

## Achados de engenharia (não alteram a formulação)

- **Fronteira de Ω "molhável"**: o perímetro da Eq. (geom_reg) é integrado apenas em Ω, de
  modo que encostar em ∂Ω reduz |Γ| (um quarto de disco no canto tem metade do perímetro do
  disco de mesma área). No experimento de fluxo por curvatura (Ex00) observou-se em 3D a
  migração da forma para um canto (octante de esfera); o experimento fixa o centroide
  (restrição de igualdade adicional). Nos problemas físicos o contato com ∂Ω é legítimo
  (apoios, sumidouros) e nenhuma restrição é imposta.
- **Viés do perímetro suavizado sobre |∇φ|**: `∫ δ_ε(φ) |∇φ| dx`
  favorece |∇φ| > 1 fora e < 1 dentro de Γ (os conjuntos de nível interiores de uma forma
  convexa são menores), com intensidade ∝ (d−1)ε/R. Mantê-lo na banda ±0,05 exigiu
  β_eik = 10 em 2D e 40 em 3D (Ex00).
- **Viés analítico O(ε²) das medidas suavizadas** (logística, variância π²ε²/3): área do disco
  πR² + π³ε²/3; volume da bola (4/3)πR³ + 4πR·π²ε²/3; área da esfera 4πR² + 4π·π²ε²/3.
  Consequência: no ótimo do Ex00 em 3D o multiplicador obedece
  λ_ef = −(d−1)H̄A₀ /(1 + π²ε²/(3R²)) (Young–Laplace corrigido); em 2D a correção é nula.
- **Precisão**: em float32 o CG estaciona no piso κ·ε_máq (MBB 60×20: resíduo verdadeiro
  1,8·10⁻³ ≫ 10⁻⁵). Política adotada: rede neural em float32 e EDPs em float64
  (``PhysicsModule.solve`` computa no tipo promovido entre ρ e o ``dtype`` do módulo).

- **Solver do escoamento**: o Jacobiano de Stokes–Brinkman (fixação simétrica da pressão) é
  simétrico indefinido; o GMRES(m) reiniciado estagnou (cavidade 3D 6³: sem convergência em 20
  mil iterações) — adotado **MINRES** pré-condicionado (converge em segundos). Com convecção
  (não simétrico) usa-se GMRES com reinício grande (Kovasznay validado em malhas pequenas).
- **Marching Cubes**: a triangulação em leque a partir de um vértice do laço gera diagonais sobre
  faces ambíguas que o cubo vizinho pode repetir (aresta com 4 triângulos, observado em campos
  aleatórios); a triangulação a partir de um vértice central garante malha fechada.
- **Acoplamento bidirecional não contrativo**: com realimentação forte (energia de deformação →
  fonte de calor → dilatação) o ponto fixo diverge ("thermal runaway" físico); o motor sinaliza
  não-convergência e envenena o estado com NaN (testado), nunca devolve um resultado plausível.

## Decisões numéricas documentadas (não alteram a formulação)

- `‖∇φ‖₂` nos termos Eikonal/perímetro é avaliada como `‖∇φ‖_δ = √(‖∇φ‖² + δ²)`,
  `δ = 10⁻⁶` (diferença `O(δ²)`; evita gradiente indefinido em `∇φ = 0`).
- `∫_Ω` é discretizada pela regra do ponto médio nos centros das células (a especificação
  não fixa a quadratura); a quadratura estratificada (não viesada) é usada nos termos
  geométricos da Neural SDF para evitar *aliasing*.
- `jax.lax.custom_vjp` (citado nos guardrails) não existe; usa-se `jax.custom_vjp` com
  `jax.closure_convert`.
- Atualização de `τ` no laço externo `k = 0`: adota-se `v₋₁ = +∞` (não há violação anterior).
- As medidas suavizadas têm viés analítico `O(ε²)` (ex.: área de um disco
  `πR² + π³ε²/3`; área de superfície da esfera `4πR² + 4π·π²ε²/3`), verificado nos testes.
