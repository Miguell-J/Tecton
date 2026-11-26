# Recuperação do gradiente adjunto com resíduo verdadeiro

A versão `e6ceaac` interrompeu o treinamento em três exemplos completos com perda finita e norma do gradiente `NaN`. No térmico, o CG do adjunto parou após 395 iterações com resíduo verdadeiro de 5,7780 × 10⁻¹³ para um limite de 5,7716 × 10⁻¹³. Na viga MBB, foram 816 iterações, resíduo de 4,2675 × 10⁻¹³ e limite de 4,2291 × 10⁻¹³. O adjunto recusou ambos os resultados e propagou o indicador de falha.

O CG atualiza o resíduo por recorrência. Em ponto flutuante, essa sequência pode se afastar de `b − A x`. A substituição ocasional do resíduo é uma técnica estudada para controlar essa diferença. [Greenbaum, 1997](https://doi.org/10.1137/S0895479895284944) · [Van der Vorst e Ye, 2001](https://doi.org/10.1137/S1064827599353865)

A adaptação em `bed2240` usa a primeira indicação de convergência como ocasião para recalcular o resíduo. Se a tolerância ainda não foi atingida, o CG continua a partir do iterado atual, com o resíduo recalculado e a direção reiniciada pelo pré-condicionador. Contam-se todas as iterações no mesmo orçamento. A verificação final usa o resíduo verdadeiro.

## Comparação no estado que falhou

Cada comparação reutilizou o modelo, o estado do Adam, os parâmetros de continuação, os multiplicadores e a chave de quadratura do passo que abortou na versão original. A diferença central foi avaliada no Lagrangiano Aumentado na direção do gradiente normalizado. O passo de comparação abaixo é 0,001 em todos os casos. A referência por diferenças finitas testa uma direção no espaço de parâmetros.

| Exemplo completo | Passo externo, interno | Norma do gradiente recuperado | Derivada por diferença central | Erro relativo |
|---|---|---:|---:|---:|
| Ex01 térmico | 0, 8 | 3,417287 | 3,417451 | 0,00479% |
| Ex02 viga MBB | 0, 12 | 0,507551 | 0,507512 | 0,00768% |
| Ex04 termo-mecânico | 4, 4 | 10,811976 | 10,812054 | 0,000721% |

Os dados sustentam a recuperação do gradiente nesses três estados. A qualidade final da geometria depende também da evolução da restrição e do objetivo durante o treinamento. Em diferenciação implícita, a sensibilidade ao erro do estado depende, entre outras hipóteses, do condicionamento do Jacobiano do resíduo. [Blondel et al., NeurIPS 2022, seção 3](https://papers.nips.cc/paper_files/paper/2022/file/228b9279ecf9bbafe582406850c57115-Paper-Conference.pdf)

Para executar os testes específicos, use `python -m pytest -q tests/test_krylov_implicit.py tests/test_adjoint_gradients.py`. Passaram 36 testes na CPU, incluindo o caso de regressão em precisão simples.
