# Conectividade algébrica do material

O segundo menor autovalor do Laplaciano mede quão facilmente duas regiões do sólido podem assumir valores diferentes de um campo escalar. Uma ponte estreita permite que um lado fique quase constante e o outro quase constante em outro valor, com pouca energia de difusão. Isso produz um λ₂ pequeno. Para um grafo não dirigido com pelo menos dois vértices e pesos positivos nas arestas presentes, λ₂ é positivo se e somente se o grafo é conexo. [Fiedler, 1973](https://snap.stanford.edu/class/cs224w-readings/fiedler73connectivity.pdf)

## Uso

```bash
python examples/ex01_thermal_sink_2d.py --lambda2-min 0.10 --pyvista --out outputs/ex01_espectral
```

O valor 0,10 serve como limite experimental. Ele significa 10% do λ₂ da caixa de projeto inteiramente sólida na mesma grade. O quociente pode ultrapassar 1, por exemplo em um corpo compacto que ocupa uma parte pequena da caixa. A escolha do limite deve considerar a forma desejada, o alongamento, o volume e a resolução de uma ponte. Um componente único pode estar solto do apoio. Os critérios físicos de cada exemplo continuam necessários.

A opção está disponível do ex01 ao ex05. O histórico registra `lambda2_relative` para a densidade suavizada. O resumo registra `lambda2_relaxed_relative`, `lambda2_solid_relative` e o limite solicitado. O aceite espectral compara esse limite com a medida na geometria sólida final. A opção `--connected` reproduz os ensaios anteriores com persistência H₀.

## Operador e gradiente

- **Verificação final.** Cada célula com densidade maior que 0,5 é um vértice. Células que compartilham uma face recebem uma aresta de peso $1/h_a^2$, com espaçamento $h_a$ na direção da face. Usamos fronteira de Neumann. Uma busca pelos componentes identifica os grafos desconexos, para os quais retornamos zero. Adotamos zero também para sólidos vazios ou unitários, nos quais o segundo autovalor inexiste.
- **Treinamento.** Resolvemos $L u=\lambda M u$ em todas as células. Com $s_i=\operatorname{sigmoid}(24(\rho_i-0.5))$ e $e=10^{-4}$, usamos condutividade $k_i=e+(1-e)s_i$ e massa $M_{ii}=e^2+(1-e^2)s_i$. Cada face recebe a média harmônica das condutividades dividida por $h_a^2$. A massa pequena no vazio reduz a influência dos modos concentrados nessa região. A difusividade residual permite calcular um modo mesmo antes de uma ponte aparecer. Também exigimos que existam ao menos duas células com densidade de 0,52 ou mais. O modelo contínuo de Donoso et al. fundamenta o uso de um problema auxiliar generalizado. Os pesos e a projeção aqui descrevem a implementação do Tecton. [Donoso et al.](https://doi.org/10.1007/s00158-023-03526-8)
- **Escala.** Dividimos o autovalor por $\lambda_{\rm ref}=\min_{a:n_a>1}4\sin^2(\pi/(2n_a))/h_a^2$, o primeiro modo não constante da mesma caixa. A restrição vale $1-(\lambda_2/\lambda_{\rm ref})/\mathrm{alvo}\le 0$.
- **Sensibilidade.** Para um autovalor simples e $u^TMu=1$, vale $d\lambda=u^T(dL-\lambda\,dM)u$. O solver esparso calcula o modo na CPU em precisão dupla e o JAX diferencia seu quociente de Rayleigh. Isso inclui a derivada da massa. Em um autovalor múltiplo, a sensibilidade depende do modo selecionado e pode mudar de ramo. [Ghosh e Boyd](https://stanford.edu/~boyd/papers/pdf/growing_fast_graphs.pdf)

A suavização pode dar λ₂ positivo a ilhas separadas. Também pode atribuir um valor alto a material cinzento que desaparece ao aplicar o limiar. Por isso o teste de aceite usa o grafo do sólido binarizado. A sensibilidade ao gargalo descreve difusão pelo material. A rigidez, a tensão e a ligação aos apoios são avaliadas pelas equações físicas do exemplo. O custo inclui uma solução espectral com fatoração esparsa por avaliação, inclusive nas grades 3D.

## Ensaio controlado das pontes

Dois blocos de material ocupam as cinco primeiras e as cinco últimas posições do eixo longo de uma grade de 15 × 7 células em 2D ou 15 × 7 × 3 em 3D. As cinco camadas intermediárias contêm a ponte. Em 3D a seção da ponte é quadrada. Alargar a ponte também aumenta o volume de material neste ensaio.

| Dimensão | Seção da ponte em células | λ₂ relativo sólido | λ₂ relativo suavizado |
|---|---:|---:|---:|
| 2D | 0 | 0.000000 | 0.000194 |
| 2D | 1 | 0.182392 | 0.182553 |
| 2D | 3 | 0.471200 | 0.471308 |
| 3D | 0 | 0.000000 | 0.000194 |
| 3D | 1 × 1 | 0.064359 | 0.064542 |
| 3D | 3 × 3 | 0.471200 | 0.471308 |

O teste também compara o gradiente direcional com diferenças finitas em uma ponte de densidade 0,35. O aumento da densidade de cada célula da seção elevou o autovalor.

Na miniatura do ex01, após três ciclos externos, o valor suavizado chegou a 0,695. O limiar de densidade revelou dez componentes, com λ₂ sólido igual a zero. O teste final reprovou o projeto para o alvo de 0,10. [Métricas da miniatura](resultados/espectral_ex01_smoke.json)

A miniatura 3D do ex05 terminou com 17 componentes na grade. O λ₂ relativo suavizado foi 0.9455, e o sólido binarizado teve λ₂ igual a 0. A exportação PyVista e a extração da superfície terminaram. [Métricas da miniatura 3D](resultados/espectral_ex05_smoke.json)
