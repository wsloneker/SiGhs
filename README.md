# SiGhs

We present SiGhs (SIgnificance of GrapH DifferenceS), a pipeline that allows users to determine whether the difference between two input networks is significant. Users are able to incorporate their own difference metrics, with Bagrow & Bollt's difference method [Network Portrait Divergence](https://appliednetsci.springeropen.com/articles/10.1007/s41109-019-0156-x) as the default, as this is a method that does not require node correspondence and has the most consistently high power and low false positive rates of metrics tested on graphs considered.

We take advantage of the non-parametric randomization test to determine the significance: determining whether the difference between the input networks is larger than (1 - n)% of differences between randomized networks where n is the chosen significance level (i. e. 0.05). We allow users to chose from a set of configuration models to randomize graphs (Chung-Lu, LRA, Stubmatching, Curveball, and Maximum Entropy based methods). The default randomization method chosen is Chung-Lu, as this method has the best tradeoff on power and false positive rates on our experiments.

Currently, this implementation focuses on undirected, unweighted graphs.

This work has been accepted to the Asilomar Conference on Signals, Systems, and Computers.

To install this package please visit [the PyPi installation page](https://pypi.org/project/SiGhs/), [GitHub Page](https://github.com/wsloneker/SiGhs), or use the following command:
```python
pip install SiGhS
```

To determine whether your graphs G1 and G2 in networkx format are significantly different, run the following:
```python
from SiGhs import SiGhs
s = SiGhs(G1, G2)
res = s.results()
pval = res[0]
difference = res[1]
```
The returned value pval will indicate significance.
