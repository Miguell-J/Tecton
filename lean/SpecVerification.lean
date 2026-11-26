import Mathlib

-- ===== Brinkman.lean =====
/-!
# Penalização de Brinkman: inconsistência da especificação e lei corrigida

Notação da especificação: campo de fase `ρ ∈ [0,1]` (`ρ = 1` no sólido), parâmetro de
convexidade `q ≥ 0` e coeficiente máximo de penalização `α_max`.

A especificação define a penalização de Brinkman por
`α(ρ) = α_max · (q ρ) / (1 + q (1 - ρ))`
e afirma que o seu valor máximo é `α_max`. Mostramos que:

* (a) a lei da especificação vale `q · α_max` em `ρ = 1` (portanto **não** atinge `α_max`
  quando `q ≠ 1`) e se anula identicamente quando `q = 0`;
* (b) a lei normalizada `α(ρ) = α_max · ρ / (1 + q (1 - ρ))` é apenas um reescalonamento da
  lei da especificação, coincide com a interpolação RAMP da própria especificação com
  `χ_min = 0`, `χ_max = α_max`, é estritamente crescente em `[0,1]`, vale `0` em `ρ = 0`,
  `α_max` em `ρ = 1`, e fica entre `0` e `α_max`.
-/

noncomputable section

namespace SpecVerification.Brinkman

/-- Lei de penalização de Brinkman **tal como escrita na especificação**:
`α(ρ) = α_max · (q ρ) / (1 + q (1 - ρ))`. -/
def alphaSpec (αmax q ρ : ℝ) : ℝ := αmax * (q * ρ) / (1 + q * (1 - ρ))

/-- Lei de penalização **corrigida** (mesma forma, normalizada):
`α(ρ) = α_max · ρ / (1 + q (1 - ρ))`. -/
def alphaCorr (αmax q ρ : ℝ) : ℝ := αmax * ρ / (1 + q * (1 - ρ))

/-- Interpolação RAMP da especificação:
`χ(ρ) = χ_min + ρ / (1 + q (1 - ρ)) · (χ_max - χ_min)`. -/
def ramp (χmin χmax q ρ : ℝ) : ℝ := χmin + ρ / (1 + q * (1 - ρ)) * (χmax - χmin)

/-! ## (a) Inconsistência da lei da especificação -/

/-- No sólido (`ρ = 1`) a lei da especificação vale `q · α_max`, e não `α_max`. -/
theorem alphaSpec_one (αmax q : ℝ) : alphaSpec αmax q 1 = q * αmax := by
  simp only [alphaSpec, sub_self, mul_zero, add_zero, div_one, mul_one]
  ring

/-- Para `q ≠ 1` e `α_max ≠ 0`, o valor no sólido é diferente de `α_max`:
a afirmação "máximo `α_max`" da especificação é falsa. -/
theorem alphaSpec_one_ne (αmax q : ℝ) (hq : q ≠ 1) (hα : αmax ≠ 0) :
    alphaSpec αmax q 1 ≠ αmax := by
  rw [alphaSpec_one]
  intro h
  have h' : (q - 1) * αmax = 0 := by linarith
  rcases mul_eq_zero.mp h' with h1 | h1
  · exact hq (by linarith)
  · exact hα h1

/-- Para `q = 0` a penalização da especificação se anula para todo `ρ`
(o sólido deixa de ser penalizado). -/
theorem alphaSpec_q_zero (αmax ρ : ℝ) : alphaSpec αmax 0 ρ = 0 := by
  simp [alphaSpec]

/-! ## (b) Lei corrigida -/

/-- A lei corrigida se anula no fluido (`ρ = 0`). (Vale para todo `q`.) -/
theorem alphaCorr_zero (αmax q : ℝ) : alphaCorr αmax q 0 = 0 := by
  simp [alphaCorr]

/-- A lei corrigida vale exatamente `α_max` no sólido (`ρ = 1`). (Vale para todo `q`.) -/
theorem alphaCorr_one (αmax q : ℝ) : alphaCorr αmax q 1 = αmax := by
  simp [alphaCorr]

/-- Para `q ≠ 0`, a lei corrigida é apenas a lei da especificação dividida por `q`. -/
theorem alphaCorr_eq_alphaSpec_div (αmax q ρ : ℝ) (hq : q ≠ 0) :
    alphaCorr αmax q ρ = alphaSpec αmax q ρ / q := by
  rw [alphaCorr, alphaSpec, eq_div_iff hq]
  ring

/-- A lei corrigida é a interpolação RAMP da especificação com `χ_min = 0`, `χ_max = α_max`. -/
theorem alphaCorr_eq_ramp (αmax q ρ : ℝ) : alphaCorr αmax q ρ = ramp 0 αmax q ρ := by
  rw [alphaCorr, ramp]
  ring

/-- O denominador `1 + q (1 - ρ)` é `≥ 1` em `ρ ∈ [0,1]` quando `q ≥ 0`
(em particular nunca se anula). -/
theorem one_le_denom (q ρ : ℝ) (hq : 0 ≤ q) (hρ : ρ ∈ Set.Icc (0 : ℝ) 1) :
    1 ≤ 1 + q * (1 - ρ) := by
  have : 0 ≤ q * (1 - ρ) := mul_nonneg hq (by linarith [hρ.2])
  linarith

/-- Para `α_max > 0` e `q ≥ 0`, a lei corrigida é estritamente crescente em `[0,1]`. -/
theorem alphaCorr_strictMonoOn (αmax q : ℝ) (hα : 0 < αmax) (hq : 0 ≤ q) :
    StrictMonoOn (alphaCorr αmax q) (Set.Icc 0 1) := by
  intro x hx y hy hxy
  have hdx : 0 < 1 + q * (1 - x) := by linarith [one_le_denom q x hq hx]
  have hdy : 0 < 1 + q * (1 - y) := by linarith [one_le_denom q y hq hy]
  simp only [alphaCorr]
  rw [div_lt_div_iff₀ hdx hdy]
  -- `α x (1 + q (1-y)) < α y (1 + q (1-x))` ⇔ `α (1+q) x < α (1+q) y`
  have key : αmax * y * (1 + q * (1 - x)) - αmax * x * (1 + q * (1 - y))
      = αmax * (1 + q) * (y - x) := by ring
  have hpos : 0 < αmax * (1 + q) * (y - x) := by
    apply mul_pos (mul_pos hα (by linarith)) (by linarith)
  linarith

/-- Para `α_max > 0` e `q ≥ 0`, a lei corrigida fica entre `0` e `α_max` em `[0,1]`. -/
theorem alphaCorr_mem_Icc (αmax q ρ : ℝ) (hα : 0 < αmax) (hq : 0 ≤ q)
    (hρ : ρ ∈ Set.Icc (0 : ℝ) 1) :
    0 ≤ alphaCorr αmax q ρ ∧ alphaCorr αmax q ρ ≤ αmax := by
  have hd1 : 1 ≤ 1 + q * (1 - ρ) := one_le_denom q ρ hq hρ
  have hd : 0 < 1 + q * (1 - ρ) := by linarith
  refine ⟨?_, ?_⟩
  · exact div_nonneg (mul_nonneg hα.le hρ.1) hd.le
  · simp only [alphaCorr]
    rw [div_le_iff₀ hd]
    nlinarith [hρ.2]

end SpecVerification.Brinkman

end

#print axioms SpecVerification.Brinkman.alphaSpec_one
#print axioms SpecVerification.Brinkman.alphaSpec_one_ne
#print axioms SpecVerification.Brinkman.alphaSpec_q_zero
#print axioms SpecVerification.Brinkman.alphaCorr_zero
#print axioms SpecVerification.Brinkman.alphaCorr_one
#print axioms SpecVerification.Brinkman.alphaCorr_eq_alphaSpec_div
#print axioms SpecVerification.Brinkman.alphaCorr_eq_ramp
#print axioms SpecVerification.Brinkman.one_le_denom
#print axioms SpecVerification.Brinkman.alphaCorr_strictMonoOn
#print axioms SpecVerification.Brinkman.alphaCorr_mem_Icc

-- ===== Heaviside.lean =====
/-!
# Heaviside suavizada e delta de Dirac regularizada

Notação da especificação: função de nível `φ` (`φ < 0` no sólido), largura `ε > 0` e campo de
fase `ρ = H_ε(-φ) = 1 / (1 + exp(φ/ε))`.

Definimos `H_ε(s) = 1 / (1 + exp(-s/ε))` e verificamos:

* a derivada `dH_ε/ds = (1/ε) · H_ε(s) · (1 - H_ε(s))`; em `s = -φ` isto dá exatamente a
  fórmula da especificação `δ_ε(φ) = ρ (1 - ρ) / ε`;
* a identidade `1 - 1/(1 + exp z) = 1/(1 + exp(-z))` usada pela implementação numericamente
  estável, e daí `ρ (1 - ρ) = σ(z) σ(-z)` com `σ(z) = 1/(1 + exp(-z))` e `z = φ/ε`;
* as cotas `0 < H_ε < 1` e `δ_ε ≤ 1/(4ε)`.
-/

noncomputable section

namespace SpecVerification.Heaviside

open Real

/-- Heaviside suavizada (logística) de largura `ε`: `H_ε(s) = 1 / (1 + exp(-s/ε))`. -/
def heav (ε s : ℝ) : ℝ := 1 / (1 + Real.exp (-s / ε))

/-- Sigmoide logística `σ(z) = 1 / (1 + exp(-z))`. -/
def sigmoid (z : ℝ) : ℝ := 1 / (1 + Real.exp (-z))

/-- O campo de fase da especificação: `ρ = H_ε(-φ) = 1/(1 + exp(φ/ε))`. -/
theorem heav_neg (ε φ : ℝ) : heav ε (-φ) = 1 / (1 + Real.exp (φ / ε)) := by
  simp [heav]

/-- Derivada da Heaviside suavizada: `H_ε'(s) = (1/ε) · H_ε(s) · (1 - H_ε(s))`, para `ε ≠ 0`. -/
theorem hasDerivAt_heav (ε s : ℝ) (hε : ε ≠ 0) :
    HasDerivAt (heav ε) ((1 / ε) * heav ε s * (1 - heav ε s)) s := by
  have h1 : HasDerivAt (fun x : ℝ => -x / ε) (-1 / ε) s :=
    (hasDerivAt_neg s).div_const ε
  have h2 : HasDerivAt (fun x : ℝ => 1 + Real.exp (-x / ε)) (Real.exp (-s / ε) * (-1 / ε)) s :=
    h1.exp.const_add 1
  have hpos : (1 : ℝ) + Real.exp (-s / ε) ≠ 0 := by positivity
  have h3 := (hasDerivAt_const s (1 : ℝ)).div h2 hpos
  have key : (1 / ε) * heav ε s * (1 - heav ε s)
      = (0 * (1 + Real.exp (-s / ε)) - 1 * (Real.exp (-s / ε) * (-1 / ε)))
        / (1 + Real.exp (-s / ε)) ^ 2 := by
    unfold heav
    field_simp
    ring
  rw [key]
  exact h3

/-- Fórmula da delta regularizada da especificação: a derivada de `H_ε` em `s = -φ` é
`δ_ε(φ) = ρ (1 - ρ) / ε` com `ρ = H_ε(-φ)`. -/
theorem delta_eq (ε φ : ℝ) (hε : ε ≠ 0) :
    HasDerivAt (heav ε) (heav ε (-φ) * (1 - heav ε (-φ)) / ε) (-φ) := by
  convert hasDerivAt_heav ε (-φ) hε using 1
  ring

/-- Identidade da implementação estável: `1 - 1/(1 + exp z) = 1/(1 + exp(-z))`. -/
theorem one_sub_inv_one_add_exp (z : ℝ) :
    1 - 1 / (1 + Real.exp z) = 1 / (1 + Real.exp (-z)) := by
  have hz : 0 < Real.exp z := Real.exp_pos z
  rw [Real.exp_neg]
  field_simp
  ring

/-- Consequência: `ρ (1 - ρ) = σ(z) σ(-z)` com `z = φ/ε`, onde `ρ = H_ε(-φ)`. -/
theorem rho_mul_one_sub_rho (ε φ : ℝ) :
    heav ε (-φ) * (1 - heav ε (-φ)) = sigmoid (φ / ε) * sigmoid (-(φ / ε)) := by
  rw [heav_neg, one_sub_inv_one_add_exp, sigmoid, sigmoid, neg_neg]
  ring

/-- Cota: `0 < H_ε(s)`. -/
theorem heav_pos (ε s : ℝ) : 0 < heav ε s := by
  unfold heav
  positivity

/-- Cota: `H_ε(s) < 1`. -/
theorem heav_lt_one (ε s : ℝ) : heav ε s < 1 := by
  unfold heav
  rw [div_lt_one (by positivity)]
  linarith [Real.exp_pos (-s / ε)]

/-- Cota da delta regularizada: para `ε > 0`, `(1/ε) H_ε (1 - H_ε) ≤ 1/(4ε)`. -/
theorem delta_le (ε s : ℝ) (hε : 0 < ε) :
    (1 / ε) * heav ε s * (1 - heav ε s) ≤ 1 / (4 * ε) := by
  have hh : heav ε s * (1 - heav ε s) ≤ 1 / 4 := by
    nlinarith [sq_nonneg (heav ε s - 1 / 2)]
  have hε' : 0 < 1 / ε := by positivity
  calc (1 / ε) * heav ε s * (1 - heav ε s) = (1 / ε) * (heav ε s * (1 - heav ε s)) := by ring
    _ ≤ (1 / ε) * (1 / 4) := mul_le_mul_of_nonneg_left hh hε'.le
    _ = 1 / (4 * ε) := by field_simp

end SpecVerification.Heaviside

end

#print axioms SpecVerification.Heaviside.heav_neg
#print axioms SpecVerification.Heaviside.hasDerivAt_heav
#print axioms SpecVerification.Heaviside.delta_eq
#print axioms SpecVerification.Heaviside.one_sub_inv_one_add_exp
#print axioms SpecVerification.Heaviside.rho_mul_one_sub_rho
#print axioms SpecVerification.Heaviside.heav_pos
#print axioms SpecVerification.Heaviside.heav_lt_one
#print axioms SpecVerification.Heaviside.delta_le

-- ===== Eikonal.lean =====
/-!
# O critério de aceitação Eikonal global é impossível

A especificação exige, como critério de aceitação, `‖∇φ‖ ∈ [0.95, 1.05]` **em todo o domínio**.
Mostramos que isto é impossível para qualquer `φ` diferenciável cuja região sólida `{φ < 0}`
seja não vazia e não toque a fronteira do domínio compacto `K`: o mínimo de `φ` em `K` é
atingido num ponto interior, que é ponto crítico (`∇φ = 0`).

Versão corrigida do critério (opcional, provada abaixo): avaliar a cota Eikonal apenas numa
faixa tubular em torno de `{φ = 0}` que evite o eixo medial; ela é satisfeita pela função
distância com sinal exata de uma bola, `φ(y) = ‖y‖ - R`, cujo gradiente tem norma `1` em
todo `y ≠ 0` (o único ponto do eixo medial da bola é o centro).
-/

noncomputable section

namespace SpecVerification.Eikonal

open Filter Topology

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- **Existência de ponto crítico interior.** Se `K` é compacto, `φ` é diferenciável, `φ` toma
um valor negativo em `K` e `φ ≥ 0` na fronteira de `K`, então `∇φ` se anula em algum ponto
do interior de `K`.

(Não é necessária a hipótese de dimensão finita: a compacidade de `K` basta.) -/
theorem exists_fderiv_eq_zero_of_neg_inside {K : Set E} (hK : IsCompact K) {φ : E → ℝ}
    (hφ : Differentiable ℝ φ) (hneg : ∃ x₀ ∈ K, φ x₀ < 0)
    (hbd : ∀ x ∈ frontier K, 0 ≤ φ x) :
    ∃ x ∈ interior K, fderiv ℝ φ x = 0 := by
  obtain ⟨x₀, hx₀K, hx₀⟩ := hneg
  -- mínimo de `φ` no compacto `K`
  obtain ⟨xm, hxmK, hmin⟩ :=
    hK.exists_isMinOn ⟨x₀, hx₀K⟩ hφ.continuous.continuousOn
  have hxm_neg : φ xm < 0 := lt_of_le_of_lt (hmin hx₀K) hx₀
  -- o minimizador está no interior, pois na fronteira `φ ≥ 0`
  have hxm_int : xm ∈ interior K := by
    by_contra hnot
    have hfr : xm ∈ frontier K := by
      rw [frontier, hK.isClosed.closure_eq]
      exact ⟨hxmK, hnot⟩
    exact absurd (hbd xm hfr) (not_le.mpr hxm_neg)
  refine ⟨xm, hxm_int, ?_⟩
  have hloc : IsLocalMin φ xm := hmin.isLocalMin (mem_interior_iff_mem_nhds.mp hxm_int)
  exact hloc.fderiv_eq_zero

/-- **Corolário (critério da especificação impossível).** Nas mesmas hipóteses, não é verdade
que `‖∇φ‖ ≥ 0.95` em todo o domínio `K`; em particular `‖∇φ‖ ∈ [0.95, 1.05]` em todo `K`
é impossível. -/
theorem not_forall_eikonal_lower {K : Set E} (hK : IsCompact K) {φ : E → ℝ}
    (hφ : Differentiable ℝ φ) (hneg : ∃ x₀ ∈ K, φ x₀ < 0)
    (hbd : ∀ x ∈ frontier K, 0 ≤ φ x) :
    ¬ ∀ x ∈ K, (0.95 : ℝ) ≤ ‖fderiv ℝ φ x‖ := by
  intro h
  obtain ⟨x, hxint, hx⟩ := exists_fderiv_eq_zero_of_neg_inside hK hφ hneg hbd
  have := h x (interior_subset hxint)
  rw [hx, norm_zero] at this
  norm_num at this

/-- Versão literal do critério da especificação (`‖∇φ‖ ∈ [0.95, 1.05]` em todo `K`). -/
theorem not_forall_eikonal_band {K : Set E} (hK : IsCompact K) {φ : E → ℝ}
    (hφ : Differentiable ℝ φ) (hneg : ∃ x₀ ∈ K, φ x₀ < 0)
    (hbd : ∀ x ∈ frontier K, 0 ≤ φ x) :
    ¬ ∀ x ∈ K, ‖fderiv ℝ φ x‖ ∈ Set.Icc (0.95 : ℝ) 1.05 := fun h =>
  not_forall_eikonal_lower hK hφ hneg hbd fun x hx => (h x hx).1

/-- Caso concreto em `ℝ^d` (`EuclideanSpace ℝ (Fin d)`). -/
theorem not_forall_eikonal_euclidean {d : ℕ} {K : Set (EuclideanSpace ℝ (Fin d))}
    (hK : IsCompact K) {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hφ : Differentiable ℝ φ) (hneg : ∃ x₀ ∈ K, φ x₀ < 0)
    (hbd : ∀ x ∈ frontier K, 0 ≤ φ x) :
    ¬ ∀ x ∈ K, (0.95 : ℝ) ≤ ‖fderiv ℝ φ x‖ :=
  not_forall_eikonal_lower hK hφ hneg hbd

/-! ## Critério corrigido: a SDF exata de uma bola satisfaz `‖∇φ‖ = 1` fora do centro -/

section Ball

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- A função distância com sinal de uma bola de raio `R`, `φ(y) = ‖y‖ - R`, satisfaz
`‖∇φ(x)‖ = 1` em todo `x ≠ 0`. Assim, o critério Eikonal restrito a uma faixa em torno de
`{φ = 0}` que evite o eixo medial (o centro) é satisfazível. -/
theorem norm_fderiv_sdf_ball (R : ℝ) {x : F} (hx : x ≠ 0) :
    ‖fderiv ℝ (fun y : F => ‖y‖ - R) x‖ = 1 := by
  have hxpos : 0 < ‖x‖ := norm_pos_iff.mpr hx
  -- derivada de `‖y‖²` e, por composição com `√`, derivada de `‖y‖` em `x ≠ 0`
  have hsq : HasFDerivAt (fun y : F => ‖y‖ ^ 2) (2 • innerSL ℝ x) x :=
    (hasStrictFDerivAt_norm_sq x).hasFDerivAt
  have hsqrt := hsq.sqrt (pow_ne_zero 2 hxpos.ne')
  have hfun : (fun y : F => √(‖y‖ ^ 2)) = fun y => ‖y‖ :=
    funext fun y => Real.sqrt_sq (norm_nonneg y)
  rw [hfun, Real.sqrt_sq (norm_nonneg x)] at hsqrt
  have e2 : (2 • innerSL ℝ x : F →L[ℝ] ℝ) = (2 : ℝ) • innerSL ℝ x := by
    rw [two_smul, two_smul]
  -- `∇φ(x) = x/‖x‖`, de norma `1`
  rw [fderiv_sub_const, hsqrt.fderiv, e2, smul_smul, norm_smul, innerSL_apply_norm,
    Real.norm_eq_abs, abs_of_pos (by positivity)]
  field_simp

end Ball

end SpecVerification.Eikonal

end

#print axioms SpecVerification.Eikonal.exists_fderiv_eq_zero_of_neg_inside
#print axioms SpecVerification.Eikonal.not_forall_eikonal_lower
#print axioms SpecVerification.Eikonal.not_forall_eikonal_band
#print axioms SpecVerification.Eikonal.not_forall_eikonal_euclidean
#print axioms SpecVerification.Eikonal.norm_fderiv_sdf_ball

-- ===== Adjoint.lean =====
/-!
# Consistência da fórmula do gradiente adjunto

Notação da especificação (problema discretizado): resíduo `R(U, ρ) = 0`, funcional `L(U, ρ)`.

* `A = ∂R/∂U` (matriz `n × n`, invertível),
* `C = ∂R/∂ρ` (matriz `n × m`),
* `b = (∂L/∂U)ᵀ` (vetor de tamanho `n`),
* `a = (∂L/∂ρ)ᵀ` (vetor de tamanho `m`).

Derivada implícita do estado: `dU/dρ = -A⁻¹ C`. Estado adjunto: `Ψ = -(Aᵀ)⁻¹ b`.
Verificamos que `Ψ` resolve o sistema transposto `Aᵀ Ψ = -(∂L/∂U)ᵀ` da especificação e que a
sensibilidade direta `∂L/∂ρ + (∂L/∂U)(dU/dρ)` coincide com a sensibilidade adjunta
`dL/dρ = ∂L/∂ρ + Ψᵀ ∂R/∂ρ`.
-/

namespace SpecVerification.Adjoint

open Matrix

variable {n m : Type*} [Fintype n] [DecidableEq n]

/-- Derivada implícita do estado em relação ao projeto: `dU/dρ = -A⁻¹ C`. -/
noncomputable def dU (A : Matrix n n ℝ) (C : Matrix n m ℝ) : Matrix n m ℝ := -(A⁻¹ * C)

/-- Estado adjunto: `Ψ = -(Aᵀ)⁻¹ b`. -/
noncomputable def psi (A : Matrix n n ℝ) (b : n → ℝ) : n → ℝ := -((Aᵀ)⁻¹ *ᵥ b)

/-- `dU/dρ` resolve a equação linearizada do resíduo: `A (dU/dρ) = -C`. -/
theorem mul_dU (A : Matrix n n ℝ) (hA : IsUnit A.det) (C : Matrix n m ℝ) :
    A * dU A C = -C := by
  rw [dU, Matrix.mul_neg, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv A hA, Matrix.one_mul]

/-- O estado adjunto resolve o sistema transposto da especificação: `Aᵀ Ψ = -b`. -/
theorem transpose_mulVec_psi (A : Matrix n n ℝ) (hA : IsUnit A.det) (b : n → ℝ) :
    Aᵀ *ᵥ psi A b = -b := by
  have hAT : IsUnit Aᵀ.det := by rwa [Matrix.det_transpose]
  rw [psi, Matrix.mulVec_neg, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hAT,
    Matrix.one_mulVec]

/-- **Sensibilidade direta = sensibilidade adjunta:**
`a + (dU/dρ)ᵀ b = a + Cᵀ Ψ`, i.e. `dL/dρ = ∂L/∂ρ + Ψᵀ ∂R/∂ρ`.

(A identidade é puramente algébrica e vale para qualquer `A`, com `A⁻¹` a inversa de
Mathlib; a invertibilidade só é necessária para que `dU` e `Ψ` sejam de fato as soluções
dos sistemas lineares, ver `mul_dU` e `transpose_mulVec_psi`.) -/
theorem direct_eq_adjoint (A : Matrix n n ℝ) (C : Matrix n m ℝ) (a : m → ℝ) (b : n → ℝ) :
    a + (dU A C)ᵀ *ᵥ b = a + Cᵀ *ᵥ psi A b := by
  congr 1
  rw [dU, psi, Matrix.transpose_neg, Matrix.transpose_mul, Matrix.transpose_nonsing_inv,
    Matrix.neg_mulVec, Matrix.mulVec_neg, Matrix.mulVec_mulVec]

end SpecVerification.Adjoint

#print axioms SpecVerification.Adjoint.mul_dU
#print axioms SpecVerification.Adjoint.transpose_mulVec_psi
#print axioms SpecVerification.Adjoint.direct_eq_adjoint

-- ===== AugmentedLagrangian.lean =====
/-!
# Lagrangiano aumentado (PHR): termo de desigualdade e termo de igualdade

Para uma restrição de desigualdade `g ≤ 0`, multiplicador `μ` e penalidade `τ > 0`, o termo
de Powell–Hestenes–Rockafellar da especificação é
`P(g) = (1/(2τ)) · (max(0, μ + τ g)² - μ²)`.

Verificamos:

* as duas expressões por ramos (`μ + τ g ≥ 0` e `μ + τ g ≤ 0`);
* que `P` é derivável em todo `g` (de fato `C¹`) com `P'(g) = max(0, μ + τ g)`, que é
  exatamente a atualização do multiplicador da especificação `μ⁺ = max(0, μ + τ g)`;
* que o termo de igualdade `λ h + (τ/2) h²` tem derivada `λ + τ h`, a atualização
  `λ⁺ = λ + τ h` da especificação.
-/

noncomputable section

namespace SpecVerification.AugmentedLagrangian

open Filter Topology

/-- Termo PHR de desigualdade: `(1/(2τ)) · (max(0, μ + τ g)² - μ²)`. -/
def phr (μ τ g : ℝ) : ℝ := (1 / (2 * τ)) * ((max 0 (μ + τ * g)) ^ 2 - μ ^ 2)

/-- Ramo ativo (`μ + τ g ≥ 0`): `P(g) = μ g + (τ/2) g²`. -/
theorem phr_of_nonneg (μ τ g : ℝ) (hτ : 0 < τ) (h : 0 ≤ μ + τ * g) :
    phr μ τ g = μ * g + τ / 2 * g ^ 2 := by
  rw [phr, max_eq_right h]
  field_simp
  ring

/-- Ramo inativo (`μ + τ g ≤ 0`): `P(g) = -μ²/(2τ)` (constante em `g`).
(Não é necessária a hipótese `τ > 0` aqui.) -/
theorem phr_of_nonpos (μ τ g : ℝ) (h : μ + τ * g ≤ 0) :
    phr μ τ g = -μ ^ 2 / (2 * τ) := by
  rw [phr, max_eq_left h]
  ring

/-- Lema auxiliar: `x ↦ max(0, x)²` é derivável em todo ponto com derivada `2 max(0, x)`. -/
theorem hasDerivAt_max_zero_sq (x : ℝ) :
    HasDerivAt (fun y : ℝ => (max 0 y) ^ 2) (2 * max 0 x) x := by
  -- fora da origem a função é localmente `0` (para `x < 0`) ou `y²` (para `x > 0`)
  have hne : ∀ x : ℝ, x ≠ 0 → HasDerivAt (fun y : ℝ => (max 0 y) ^ 2) (2 * max 0 x) x := by
    intro x hx
    rcases lt_or_gt_of_ne hx with hlt | hgt
    · have hev : (fun y : ℝ => (max 0 y) ^ 2) =ᶠ[𝓝 x] fun _ => (0 : ℝ) := by
        filter_upwards [Iio_mem_nhds hlt] with y hy
        rw [max_eq_left (le_of_lt hy)]
        ring
      rw [max_eq_left hlt.le, mul_zero]
      exact (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq hev
    · have hev : (fun y : ℝ => (max 0 y) ^ 2) =ᶠ[𝓝 x] fun y => y ^ 2 := by
        filter_upwards [Ioi_mem_nhds hgt] with y hy
        rw [max_eq_right (le_of_lt hy)]
      rw [max_eq_right hgt.le]
      have hp : HasDerivAt (fun y : ℝ => y ^ 2) (2 * x) x := by
        simpa using hasDerivAt_pow 2 x
      exact hp.congr_of_eventuallyEq hev
  rcases eq_or_ne x 0 with rfl | hx
  · -- na origem: extensão por continuidade da derivada (teorema do valor médio)
    exact hasDerivAt_of_hasDerivAt_of_ne (f := fun y : ℝ => (max 0 y) ^ 2)
      (g := fun y : ℝ => 2 * max 0 y) (fun y hy => hne y hy)
      (by fun_prop) (by fun_prop)
  · exact hne x hx

/-- **Derivada do termo PHR:** `P'(g) = max(0, μ + τ g)` para todo `g` (atualização do
multiplicador `μ⁺` da especificação). -/
theorem hasDerivAt_phr (μ τ g : ℝ) (hτ : 0 < τ) :
    HasDerivAt (phr μ τ) (max 0 (μ + τ * g)) g := by
  have hin : HasDerivAt (fun x : ℝ => μ + τ * x) τ g := by
    simpa using ((hasDerivAt_id g).const_mul τ).const_add μ
  have hsq := (hasDerivAt_max_zero_sq (μ + τ * g)).comp g hin
  have h := (hsq.sub_const (μ ^ 2)).const_mul (1 / (2 * τ))
  have hτ0 : τ ≠ 0 := hτ.ne'
  have hval : 1 / (2 * τ) * (2 * max 0 (μ + τ * g) * τ) = max 0 (μ + τ * g) := by
    field_simp
  exact h.congr_deriv hval

/-- O termo PHR é continuamente derivável (`C¹`): sua derivada é `g ↦ max(0, μ + τ g)`,
que é contínua. -/
theorem deriv_phr (μ τ : ℝ) (hτ : 0 < τ) :
    deriv (phr μ τ) = fun g => max 0 (μ + τ * g) :=
  funext fun g => (hasDerivAt_phr μ τ g hτ).deriv

theorem contDiff_one_phr (μ τ : ℝ) (hτ : 0 < τ) : ContDiff ℝ 1 (phr μ τ) := by
  rw [contDiff_one_iff_deriv]
  refine ⟨fun g => (hasDerivAt_phr μ τ g hτ).differentiableAt, ?_⟩
  rw [deriv_phr μ τ hτ]
  fun_prop

/-- Termo de igualdade `λ h + (τ/2) h²`: derivada `λ + τ h` (atualização `λ⁺` da
especificação). O multiplicador é chamado `lam` pois `λ` é palavra reservada em Lean. -/
theorem hasDerivAt_eq_term (lam τ h : ℝ) :
    HasDerivAt (fun x : ℝ => lam * x + τ / 2 * x ^ 2) (lam + τ * h) h := by
  have h1 : HasDerivAt (fun x : ℝ => lam * x) lam h := by
    simpa using (hasDerivAt_id h).const_mul lam
  have h2 : HasDerivAt (fun x : ℝ => τ / 2 * x ^ 2) (τ / 2 * (2 * h)) h := by
    simpa using (hasDerivAt_pow 2 h).const_mul (τ / 2)
  convert h1.add h2 using 1
  ring

end SpecVerification.AugmentedLagrangian

end

#print axioms SpecVerification.AugmentedLagrangian.phr_of_nonneg
#print axioms SpecVerification.AugmentedLagrangian.phr_of_nonpos
#print axioms SpecVerification.AugmentedLagrangian.hasDerivAt_max_zero_sq
#print axioms SpecVerification.AugmentedLagrangian.hasDerivAt_phr
#print axioms SpecVerification.AugmentedLagrangian.deriv_phr
#print axioms SpecVerification.AugmentedLagrangian.contDiff_one_phr
#print axioms SpecVerification.AugmentedLagrangian.hasDerivAt_eq_term

