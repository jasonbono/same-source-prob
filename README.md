# same-source-prob

Paper and code: *Estimating Same-Source Probabilities from Value Collisions with Unknown Latent Emission Graphs* ([main.pdf](main.pdf)).

Two observations share a value. How likely is it that they came from the same underlying entity? If entities and values are linked by a bipartite multigraph with known value counts $o_a$ but unknown entity side, the configuration-model mean of that probability is

$$
\mathbb{E}\big[P(\text{same source}\mid\text{collision})\big] = \frac{T + M_2\,p_2}{D},
\qquad
p_2=\frac{D-T}{T(T-1)},
\qquad
M_2 = \frac{T^2}{n} + n\sigma^2 - T,
$$

with $T=\sum_a o_a$, $D=\sum_a o_a^2$, $n$ the number of entities and $\sigma^2$ the variance of the entity degrees. The entity side enters only through $\sigma^2$. The paper also gives the ensemble variance and checks both formulas by exact enumeration and simulation.

## Contents

- `main.tex`, `main.pdf`: the paper.
- `code/`: scripts that produce the figures (`numpy`, `matplotlib`).

## Reproduce

```
cd code
pip install -r requirements.txt
python fig_toyA_histograms.py   # likewise for the other fig_*.py scripts
cd ..
pdflatex main.tex && pdflatex main.tex
```
