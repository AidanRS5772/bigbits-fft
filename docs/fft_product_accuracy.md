# FFT product accuracy and opt-in residue verification

This analysis covers the standalone [`bigbits-fft` product implementation at `2668b8b`](https://github.com/AidanRS5772/bigbits-fft/tree/2668b8b55841ef55a1ae7a8b697ba266e98bbf42). Sizes are **64-bit limbs per input**. BigBits’ separate `rustfft` implementation has its own [precision limits](fft_precision.md).

Use the existing per-input rounding certificate wherever it succeeds. When the FFT can safely produce a candidate but cannot certify its rounding, an opt-in mode can check the complete product with fresh random primes. The caller selects a bound on the probability of accepting a wrong result and can retry with the NTT if verification fails.

## What the current FFT proves

Each operand is decomposed into four base-$2^{16}$ digits per limb. The ordinary digits are balanced, and the highest digit absorbs the final carry. Each operand gets its own complex buffer, with adjacent digits packed as $z_j=d_{2j}+i d_{2j+1}$. A linear product reserves space for the full digit convolution and packs two real slots per complex point. A whole multiplication therefore uses two half-length forward transforms and one backward transform. A square uses one of each. Rounded coefficients are carried back into integer limbs. [Digit packing](https://github.com/AidanRS5772/bigbits-fft/blob/2668b8b55841ef55a1ae7a8b697ba266e98bbf42/src/product.rs#L163) · [Product transform](https://github.com/AidanRS5772/bigbits-fft/blob/2668b8b55841ef55a1ae7a8b697ba266e98bbf42/src/product.rs#L1001)

For equal lengths, every product through **4,096 limbs** is guaranteed by the plan. From **4,097 through 15,809**, a call either proves its result or returns an error. Above that, the planner refuses equal lengths. Lopsided operands can go much further because the proof depends on both digit norms. [Planner limits](https://github.com/AidanRS5772/bigbits-fft/blob/2668b8b55841ef55a1ae7a8b697ba266e98bbf42/src/product.rs#L1177)

The proof bounds the absolute error in every recovered coefficient by $E=K(m)\,2^{-53}\lVert a\rVert_2\lVert b\rVert_2$, where $m$ is the packed transform length and $a,b$ are the digit vectors. If $E<1/2$, rounding recovers every coefficient. When $1/2\le E<1$, let $d$ be the largest observed distance to the nearest integer. If $E+d<1$, the rounded integer and the true coefficient are less than one apart and must agree. If $E\ge1$, the code can reject before running the transform. [Bound and rounding test](https://github.com/AidanRS5772/bigbits-fft/blob/2668b8b55841ef55a1ae7a8b697ba266e98bbf42/src/bound.rs#L81)

Rounding distance alone cannot certify a product. An approximation can land close to a different integer. A probabilistic path still needs to establish where the FFT can safely produce a candidate. Buffer sizes, finite intermediate values, and the rounding and carry routines’ coefficient-magnitude limit of $2^{50}$ constrain that range. [Carry implementation](https://github.com/AidanRS5772/bigbits-fft/blob/2668b8b55841ef55a1ae7a8b697ba266e98bbf42/src/product.rs#L539)

## An opt-in probabilistic product

Let $C$ be the complete carried candidate, including the separately returned top limb when the output buffer has minimum length. Check $C\bmod p=(A\bmod p)(B\bmod p)\bmod p$. A correct product passes every check. A wrong product passes exactly when $p$ divides $D=C-AB$.

BigBits already has a fast linear verifier with three fixed primes. If their product is $P$, it catches every error $D=2^s e$ with $0<|e|<P$. That is useful deterministic coverage for a localized error. A difference divisible by $P$ passes all three. A worst-case probability tier needs fresh random challenges independent of the candidate. The existing segmented Montgomery folds are a starting point for implementing those checks. [BigBits residue verifier](../src/utils/verify.rs)

### What a risk tier guarantees

Use the pool of $S$ primes in $[2^{62},2^{63})$. For a **fixed wrong candidate**, let $r$ be the number of pool primes dividing $D$. With $k$ uniform independent draws with replacement, its probability of passing is **exactly $(r/S)^k$**. If the inputs have $n_A,n_B$ limbs, both the true product and the candidate fit in $L=64(n_A+n_B)$ bits. Since $0<|D|<2^L$, at most $\lfloor L/62\rfloor$ distinct primes from the pool can divide it. Hence

$$
\Pr[\text{accept a fixed wrong candidate}]
\le \left(\frac{\min\{S,\lfloor L/62\rfloor\}}{S}\right)^k.
$$

Increasing $k$ reduces risk whenever some pool prime can detect the error. Increasing $L$ permits errors with more prime factors, so the *worst-case* bound can grow. With a toy pool of $\{3,5,7\}$, the wrong difference 3 passes one draw with probability $1/3$, 15 with probability $2/3$, and 105 on every draw. Padding a fixed difference to a larger width leaves its actual probability unchanged.

Explicit prime-count bounds give $S>2^{56}$. At **65,536 limbs per operand**, $L=2^{23}$ and one draw gives at least **38.95 bits** of protection. The round count should be derived from the actual lengths and the requested tier. Doubling $L$ costs roughly one bit of worst-case protection per draw. At enormous lengths, around $62\cdot2^{56}$ bits, the conservative pool-size estimate reaches the cap of 1 and ceases to give a useful guarantee. The guarantee bounds the probability of *accepting a wrong candidate* over verifier randomness. Estimating how often the FFT produces a wrong candidate is a separate workload measurement. [Rosser and Schoenfeld, Corollary 1](https://denisevellachemla.eu/Rosser-Schoenfeld-1962.pdf#page=6)

| Maximum false-accept probability | Sufficient independent primes at 65,536 limbs per input |
|---|---:|
| $2^{-64}$ | 2 |
| $2^{-128}$ | 4 |
| $2^{-192}$ | 5 |

### Verification and fallback

1. Produce the FFT candidate within the supported arithmetic range. Select the number of prime checks from the operand lengths and the caller’s risk tier.
2. Draw each prime uniformly and independently from the stated pool. One implementation samples odd integers uniformly from the interval and rejects composites with a primality test that is deterministic for 64-bit integers.
3. Compute the residues of both inputs and the entire carried output, including the top limb. The limb scans are linear and can be segmented or run concurrently across primes.
4. Return a verification error on the first mismatch so the caller can retry with the exact NTT. If all checks pass, return the candidate under the selected risk bound. Callers requiring a guarantee use the NTT when the FFT’s existing certificate cannot prove the result.

A prototype using the existing packed FFT and a coefficient-range guard matched the NTT on one pseudorandom operand pair and six structured cases at each of 16,384 and 65,536 limbs per input. These checks exercised the implementation. The probability guarantee comes from the prime-sampling bound above.
