# Hitchin's conjecture for the exceptional Lie algebras and congruences in the classical types

Qian Peng and Peiwei Wu · December 28, 2026  
Correspondence — qianpeng@student.unimelb.edu.au

The preprint proves that every nonzero primitive alternating form on an exceptional complex simple Lie algebra restricts nontrivially to the principal summand of the same dimension. It also gives sufficient conditions in the four classical series.

## Reproduce the calculations

From the directory containing `deliverable/`, run

```sh
OMP_NUM_THREADS=1 python3 -IB -W error deliverable/verify.py
```

Inside the distribution directory, use

```sh
OMP_NUM_THREADS=1 python3 -IB -W error verify.py
```

Use 64-bit Python 3.9 or later with assertions enabled. The program uses only the standard library. It reads no data files and requires no network access, compiler or computer algebra system. It constructs the matrices, checks the intermediate identities and compares the resulting residues with the printed certificates. It can run from any working directory.

Allow several minutes and a few gigabytes of available memory. The degree-27 subset calculation reserves a list with 67,108,864 slots. Some stages run for several minutes between progress messages. A successful run exits with status zero and ends in `PASS`. Optimized Python modes that disable assertions are rejected.

## Read the exceptional certificates

The last 27 numerical lines give one nonzero witness for each pair. In the table below the values follow the degrees from left to right. An integer without a modulus is the cubic trace on the ordered triple. In higher prime degrees the modulus is the degree itself. Composite entries give the normalized alternating-line trace with the modulus shown explicitly.

| Type | Primitive degrees | Witnesses in the same order |
| --- | --- | --- |
| G₂ | 3, 11 | 672, 1 |
| F₄ | 3, 11, 15, 23 | 1872, 7, 24 mod 43, 5 |
| E₆ | 3, 9, 11, 15, 17, 23 | 1872, 37 mod 43, 7, 24 mod 43, 10, 5 |
| E₇ | 3, 11, 15, 19, 23, 27, 35 | 9576, 4, 9 mod 43, 13, 10, 28 mod 29, 35 mod 37 |
| E₈ | 3, 15, 23, 27, 35, 39, 47, 59 | 148800, 42 mod 43, 16, 28 mod 29, 41 mod 43, 5 mod 47, 38, 22 |

Sections 2–6 give the proof and specify the root ordering, integral bases, tensor products, pivots and signs. The intermediate output for a composite degree lists the retained string lengths, the diagonal scalars and their weighted sum. For example, the E₈ degree-39 sum is 2073, which reduces to 5 modulo 47.

Section 7 gives a second calculation in degree 27. In the E₇ representation of dimension 56, the content-one cyclic trace is 783 modulo 841. Its reduction modulo 29 is zero. The adjoint trace in dimension 133 detects the primitive modulo 29, and the E₈ calculation uses the grade-zero projection. The two bases and the alternating-line orientation have different scale factors.

## Classical scope

Theorem 2 lists the sufficient conditions, including five composite degrees in all admissible ranks, prime-power valuations and signed residue classes. Sections 8–15 prove the extensions to unbounded dimensions and treat the repeated exponent of even type D. In particular, the paper gives congruence classes in degrees 33, 35 and 39. The classical result does not cover every dimension in arbitrary degree.

The program recomputes the all-rank residue tables and checks the classical identities on the finite ranges specified in Section 16. These checks complement the mathematical arguments for general parameters.

## Compile and cite

Run `tectonic main.tex` inside the distribution directory. The bibliography and all mathematical tables are in the source. No external figures, bibliography processor or generated data files are needed. Tectonic may need to fetch its TeX bundle on first use.

`CITATION.cff` gives the preferred preprint citation and repository address. `.zenodo.json` contains the preprint deposit metadata.
