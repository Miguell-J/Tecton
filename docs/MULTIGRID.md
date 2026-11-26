# Multigrid geométrico no bloco de velocidade MAC

Para usar o ciclo V, passe `multigrid=True` ao construtor de `BrinkmanFlow` ou execute `python examples/ex03_fluid_obstacle_2d.py --multigrid`. O mesmo argumento funciona com `--navier-stokes`. Jacobi continua disponível como referência no modo padrão.

## Operador e transferências

Cada componente de velocidade resolve aproximadamente o bloco viscoso com reação de Brinkman. As incógnitas do ciclo são as correções nas faces normais interiores. As faces normais prescritas têm bloco identidade. Nas paredes tangenciais, a extensão ímpar da correção reproduz a condição homogênea de Dirichlet do problema de erro. O bloco de pressão usa a diagonal do complemento de Schur do projeto, incluindo a célula de pressão fixada.

A hierarquia divide por dois o número de células em cada dimensão enquanto todas são pares e a menor dimensão tem pelo menos quatro células. O nível terminal aplica a inversa da diagonal. Uma dimensão ímpar no nível inicial produz um único nível. A reação no nível grosso usa as faces coincidentes na direção normal e uma média nas direções tangenciais. O operador de cada nível usa o espaçamento físico daquele nível.

A prolongação linear tensorial é nodal na direção normal e centrada nas direções tangenciais. A restrição é a transposta da prolongação multiplicada pela razão dos volumes das células, $2^{-d}$. Cada ciclo aplica Jacobi com peso 2/3 antes e depois da correção grossa. Essa escolha mantém a simetria exigida pelo MINRES. A hierarquia depende da densidade atual e é construída fora das iterações de Krylov. O adjunto resolve o sistema transposto com o mesmo pré-condicionador simétrico. No caso convectivo o GMRES usa o Jacobiano completo e o ciclo aproxima sua parte viscosa com reação.

## Verificação e evolução

Execute `python -m pytest -q tests/test_mac_multigrid.py tests/test_fluid.py tests/test_adjoint_gradients.py`. Os testes específicos verificam simetria, positividade e igualdade com o estêncil MAC do módulo em 2D e 3D. Incluem uma grade ímpar, uma de espessura unitária e uma comparação de gradiente direcional com diferenças finitas nos modos Stokes e Navier–Stokes.

### Medição local em CPU

Stokes–Brinkman com viscosidade 0,1, densidade uniforme 0,02 e velocidade de contorno $u_x=y$ em domínio unitário. Os dois métodos usaram MINRES em float64 e a mesma tolerância. Os tempos são medianas de três solves compilados em um i5-1235U, durante a rodada de testes do projeto. A concorrência da máquina limita a comparação de tempo.

| Grade | Método | Iterações | Resíduo verdadeiro | Primeira execução com compilação (s) | Solve aquecido (ms) |
|---|---|---:|---:|---:|---:|
| 16 × 8 | Jacobi | 396 | 3.17e-13 | 2.74 | 7.76 |
| 16 × 8 | Ciclo V | 212 | 2.53e-13 | 10.52 | 2.72 |
| 32 × 16 | Jacobi | 921 | 2.51e-12 | 3.57 | 30.45 |
| 32 × 16 | Ciclo V | 294 | 1.62e-12 | 34.69 | 59.25 |
| 8 × 8 × 8 | Jacobi | 167 | 1.13e-08 | 5.36 | 6.14 |
| 8 × 8 × 8 | Ciclo V | 104 | 1.65e-08 | 54.89 | 65.27 |

Para avaliar a próxima etapa, compare Jacobi e ciclo V sobre a mesma densidade congelada em várias resoluções do ex03. Registre o resíduo verdadeiro, a divergência máxima, as iterações, a memória da base GMRES, o tempo de compilação e o tempo por solve já compilado. Repita em densidades salvas no começo e no fim da continuação. O tempo por iteração do ciclo V inclui transferências e aplicações adicionais do bloco de velocidade.

A próxima decisão é se o bloco de pressão limita a convergência nas malhas finas. Meça separadamente os resíduos de momento e continuidade. Se predominar o erro de pressão em baixas frequências, experimente uma aproximação multigrid do complemento de Schur com a mesma fixação de pressão e verifique novamente a simetria do pré-condicionador composto. Para grades alongadas ou ímpares, avalie semiengrossamento por eixo. Antes de adotar um novo padrão, compare o tempo total e os critérios físicos nas rodadas completas do ex03 e do acoplamento fluido–estrutura do ex04.
