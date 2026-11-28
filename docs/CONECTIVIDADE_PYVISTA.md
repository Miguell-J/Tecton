# Conectividade do sólido e inspeção com PyVista

O aceite usa $\beta_0$, o número de componentes do conjunto $\rho>0{,}5$, com células adjacentes quando compartilham uma face. Um anel tem $\beta_0=1$ e $\beta_1=1$. A presença do furo é compatível com um único componente de material.

Também é possível exigir uma conectividade algébrica mínima e medir a robustez de um gargalo por λ₂. [Restrição espectral](CONECTIVIDADE_ESPECTRAL.md)

## Restrição no treinamento

Os exemplos ex01 a ex05 aceitam `--connected`. A opção acrescenta uma desigualdade ao Lagrangiano Aumentado, sobre a densidade efetiva após as máscaras fixas. O histórico registra `connectivity` e a contagem discreta `beta0`. O resumo final registra `solid_components`. A contagem refere-se às células de projeto. Componentes de uma isossuperfície amostrada em outra resolução podem diferir.

As células entram em ordem decrescente de densidade. Uma estrutura de união e busca registra o nascimento $b$ de cada componente e a densidade $d$ da célula na qual ela se junta a outra mais antiga. A barra sobrevivente representa a primeira componente. O uso de persistência para construir perdas topológicas diferenciáveis por partes é descrito por Clough et al. e Gabrielsson et al. A expressão abaixo é a aproximação usada pelo Tecton. [Clough et al.](https://arxiv.org/abs/1910.01877) · [Gabrielsson et al.](https://proceedings.mlr.press/v108/gabrielsson20a.html)

Para limiar $t=0{,}5$, margem $m=0{,}02$ e $[x]_+=\max(x,0)$, a restrição é $g\leq0$, com

$$
g=[t+m-\max\rho]_+ +
  \sum_{(b,d)\,\text{finitos}} [\min(b-d,\;b-t+m,\;t+m-d)]_+.
$$

O primeiro termo penaliza o desaparecimento de todo o sólido. O segundo permite remover um pico secundário ou elevar a densidade da ponte por onde duas regiões se unem. Quando $g=0$, existe exatamente uma componente em $\rho>t$. Uma forma já conexa no limiar pode ainda receber penalidade se sua conexão for frágil dentro da margem. O otimizador pode acabar com $g>0$ e a contagem final deve ser conferida. A conexão a um sumidouro ou apoio exige o critério físico específico do exemplo.

O pareamento usa a CPU, com tempo $O(N\log N)$ para ordenar as células e memória $O(N)$. O JAX propaga as derivadas pelos valores de nascimento e morte. Empates usam a ordem linear da grade. O gradiente pode mudar na troca de ordem de duas células ou de ramo do mínimo. Uma execução em GPU envolve transferência do campo para o pareamento a cada avaliação.

## Visualização

```bash
python -m pip install -e ".[dev,pyvista]"
python examples/ex01_thermal_sink_2d.py --connected --pyvista --out outputs/ex01_conexo
python examples/ex05_3d_showcase.py --smoke --connected --pyvista --out outputs/ex05_vtk
```

O arquivo `*_fields.vti` contém a geometria da grade, a densidade e a etiqueta inteira `component_id` em cada célula. O valor zero indica o vazio. Em 2D também são gravados a SDF e o campo físico mostrado pelo exemplo. Em 3D o deslocamento vetorial é nodal e a tensão de von Mises relaxada é celular. O `ex05` exporta ainda a superfície triangulada em `.vtp` e uma vista isométrica PNG. A tensão exibida na superfície é interpolada a partir do volume, e os pontos do fechamento fora do domínio recebem o valor da parede mais próxima.

Para inspecionar cada ilha em PyVista, abra o VTI e filtre o sólido. O mesmo arquivo pode ser aberto no ParaView.

```python
import pyvista as pv

grid = pv.read("outputs/ex05_vtk/ex05_fields.vti")
solid = grid.threshold(value=0.5, scalars="component_id", preference="cell")
solid.plot(scalars="component_id", categories=True, cmap="tab20", show_edges=True)

surface = pv.read("outputs/ex05_vtk/ex05_design.vtp")
surface.plot(scalars="von_mises", cmap="viridis", smooth_shading=True)
```

Os testes conferem ilhas, contatos diagonais, anel, ponte fraca, campo vazio e gradiente direcional. A releitura dos arquivos VTK verifica posições de nós e células, vetores de deslocamento, topologia da malha e capacidade de renderizar fora de tela. [Grade uniforme no PyVista](https://docs.pyvista.org/examples/00-load/create_uniform_grid.html)

### Arquivos para inspeção

A miniatura térmica 2D terminou com uma componente ligada ao sumidouro e excedeu a fração de volume solicitada. A miniatura mecânica 3D terminou com 13 componentes após três ciclos externos. As etiquetas nas células permitem inspecionar cada ilha. [Campo térmico 2D](resultados/pyvista/ex01_fields.vti) · [Campos e componentes 3D](resultados/pyvista/ex05_fields.vti) · [Superfície 3D](resultados/pyvista/ex05_design.vtp)

![Tensão de von Mises na superfície da miniatura 3D, após três ciclos](resultados/pyvista/ex05_pyvista.png)
