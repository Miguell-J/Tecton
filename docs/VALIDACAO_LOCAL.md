# Verificação dos exemplos completos e das restrições

Rodada local iniciada em 26 de novembro de 2026 em CPU Intel i5-1235U, com Python 3.14.3, JAX e jaxlib 0.12.1. Foram usados os parâmetros completos de cada exemplo, incluindo a semente padrão. As métricas de aceite vêm dos arquivos de resultado gerados pelos scripts.

## Versão original e testes de geometria

| Caso | Resultado final | Evidência |
|---|---|---|
| ex00_2d | Erro de área de 0.334%, dispersão radial de 0.695%. | [Métricas](resultados/original_ex00_2d.json) |
| ex00_3d | Erro de volume de 0.071%, dispersão radial de 0.909%. | [Métricas](resultados/original_ex00_3d.json) |
| ex01 | Treinamento interrompido em k=0, i=8 por valor não finito. | [Diagnóstico do CG](RESIDUO_CG.md) |
| ex02 | Treinamento interrompido em k=0, i=12 por valor não finito. | [Diagnóstico do CG](RESIDUO_CG.md) |
| ex03 | Violação de 0.181%. Todos os critérios satisfeitos. | [Métricas](resultados/original_ex03.json) · [Figura](resultados/original_ex03.png) |
| ex03_ns | Sem resultado final registrado nesta revisão. | — |
| ex04_thermo | Treinamento interrompido em k=4, i=4 por valor não finito. | [Diagnóstico do CG](RESIDUO_CG.md) |
| ex04_fsi | Violação de 0.232%. Todos os critérios satisfeitos. | [Métricas](resultados/original_ex04_fsi.json) · [Figura](resultados/original_ex04_fsi.png) |
| ex05 | Sem resultado final registrado nesta revisão. | — |

## Reexecuções com o CG corrigido

| Caso | Resultado final | Evidência |
|---|---|---|
| ex01 | Violação de 0.223%. Critérios reprovados — condutor conexo (1 componente). | [Métricas](resultados/cg_ex01.json) · [Figura](resultados/cg_ex01.png) |
| ex02 | Violação de 0.000%. Todos os critérios satisfeitos. | [Métricas](resultados/cg_ex02.json) · [Figura](resultados/cg_ex02.png) |
| ex04 | Violação de 0.217%. Critérios reprovados — estrutura conexa (1 componente). | [Métricas](resultados/cg_ex04.json) · [Figura](resultados/cg_ex04.png) |

## ex01 com restrição de conectividade

Configuração completa e mesma semente nas duas execuções, ambas com CG corrigido.

| Medida | Sem restrição topológica | Com restrição topológica |
|---|---:|---:|
| Componentes sólidas | 21 | 1 |
| Violação de volume | 0.223% | 0.000% |
| Complacência térmica final | 2.166 | 2.369 |

Passou em todos os critérios. [Métricas](resultados/conexo_ex01.json) · [Figura](resultados/conexo_ex01.png)

## ex01 com restrição espectral

No caso completo, para um limite de 0.10, o λ₂ relativo foi de 0.39009 no campo suave e 0 no sólido final. A contagem foi de 11 componente(s), com violação de volume de 0.468% e complacência final de 2.15.

Critérios reprovados — condutor conexo (1 componente), conectividade algébrica do sólido acima do mínimo. [Métricas](resultados/espectral_ex01.json) · [Figura](resultados/espectral_ex01.png) · [Grade VTK](resultados/espectral_ex01_fields.vti)

## Testes e cobertura

A suíte original passou em 232 de 232 testes. A ampliação com o anel em 2D, a casca esférica em 3D e a difusão em 48³ passou em 235 de 235. A cobertura nessa rodada foi de 3.197/3.379 linhas (94,6%) e 508/610 ramos (83,3%) em `src/` e `examples/`. Os testes de memória do adjunto usam estimativas do compilador XLA. O teste adicional de difusão resolveu a EDP na grade 48³ e comparou os valores nodais com a solução analítica de duas camadas.

A rodada com o multigrid opcional passou em 238/238 testes. A cobertura de linhas foi de 94.7% e a de ramos foi de 83.9%.

A rodada com o CG corrigido passou em 233/233 testes. A cobertura de linhas foi de 94.6% e a de ramos foi de 83.4%.

A rodada de integração do CG e multigrid passou em 242/242 testes. A cobertura de linhas foi de 94.8% e a de ramos foi de 84.0%.

A rodada de integração com persistência, conectividade espectral e PyVista passou em 256/256 testes. A cobertura de linhas foi de 94.4% e a de ramos foi de 83.2%.

Para reproduzir com o ambiente de desenvolvimento instalado, execute:

```bash
python -m pip install coverage
python -m coverage run --branch --source=src,examples -m pytest
python -m coverage report -m
python -m coverage html
```

A configuração Lean compilou os 33 teoremas com Lean 4.37.0-rc1 e a revisão de Mathlib registrada em `lean/lake-manifest.json`. O compilador emitiu um aviso recomendando a declaração `module` no arquivo de provas.
