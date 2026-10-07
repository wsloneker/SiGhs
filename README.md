# SiGhs

We present SiGhs (SIgnificance of GrapH DifferenceS), a pipeline that allows users to determine whether the difference between two input networks is significant. Users are able to incorporate their own difference metrics, but we use Bagrow & Bollt's difference method [Network Portrait Divergence](https://appliednetsci.springeropen.com/articles/10.1007/s41109-019-0156-x) if no other method is defined, as this is a method that does not require node correspondence.

We take advantage of the non-parametric permutation test to determine the significance: determining whether the difference between the input networks is larger than (1 - n)% of differences between randomized networks where n is the chosen significance level (i. e. 0.05). We allow users to chose from a set of configuration models to randomize graphs (ChungLu, LRA, Stubmatching, Curveball, and Maximum Entropy based methods).

Currently, this implementation focuses on undirected, unweighted graphs.

This work has been accepted to the Asilomar Conference on Signals, Systems, and Computers.
