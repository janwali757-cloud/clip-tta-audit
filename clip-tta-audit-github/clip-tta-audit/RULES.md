# Pre-registered hypotheses and decision rules

Each rule below was written before the runs of its stage. Thresholds were never moved after the results
were seen, and every outcome is reported. The results of each rule are in
`results/MASTER_RAW_RESULTS.json` under `analysis.hypotheses`.

**Statistics.** Mean and standard deviation over seeds; 95 % t-interval of the paired differences over seeds.

**Methods.** ZS = zero-shot CLIP; LMR = official LMR; LMR+P = LMR with exponential forgetting of the class prior,
rho 0.99 (the one-line change); LMR+B = leaky bias only; SS-LMR = P + leaky bias (lambda 0.01) + weight
ensembling (0.99); ROID64 = official ROID without consistency loss, batch 64; LMR-RDumb = LMR reset to source
every 1,000 updates. G = LMR reset value of the LMR paper minus the seed mean of LMR in the continual stream.

- **H1 collapse.** Official LMR is below ZS in continual and mixed streams on CIFAR-10-C and CIFAR-100-C in at least
  4 of 5 seeds per cell (BATCLIP: at least 2 of 3 seeds).
- **H2 cause and fix.** LMR+P minus LMR is at least 0.6 G in the continual stream on both datasets and at least +10 in
  the mixed stream on both, and the 95 % CI of the difference excludes 0.
- **H3 the bias is not the cause.** LMR+B minus LMR is below 0.2 G (continual, both datasets) and
  |LMR+PB minus LMR+P| is below 1.0.
- **H4 comparison with ROID.** SS-LMR minus ROID64 is reported per cell with its CI. "Comparable" only if the CI of the
  four-cell mean lies inside [-2, +2]; "better" in a cell only if its CI is above 0; no overall superiority claim.
- **H5 order robustness.** H1 and H2 hold in at least 4 of 5 random domain orders (each dataset separately).
- **H6 stability.** In the three-pass stream, the mean of pass 3 is at least the mean of pass 1 minus 2.0 for LMR+P and
  SS-LMR; otherwise the paper says that forgetting delays the collapse but does not prevent it.
- **H7 correlated labels.** Flag (and report as a limitation) if LMR+P under correlated labels is more than 5.0 below
  LMR in `reset_each_shift_correlated`, or below ZS.
- **H8 periodic reset.** LMR+P versus LMR-RDumb per cell with CI, descriptive; "forgetting beats periodic reset" only
  where the CI is above 0.
- **H9 ImageNet-C.** Gate: LMR with reset reproduces within ±1.0 of the paper value 36.08. Then H1 and H2 are evaluated
  on ImageNet-C and reported as pass or fail.
- **H10 sensitivity.** The curve over rho is reported; the reported setting stays rho = 0.99 whatever the curve shows.
- **H11 rho 0.95 follow-up** (written after S7 and before any S8 run). LMR+P with rho 0.95, nothing else changed.
  H11.1: per cell, LMR+P(0.95) minus LMR+P(0.99), paired over seeds 2 to 5; "faster forgetting is better" only where the
  CI is above 0, "worse" where it is below 0. H11.2: the H2 rule with rho 0.95 over seeds 2 to 5. H11.3: the H5 rule with
  rho 0.95 on the five orders. H11.4: the H7 rule with rho 0.95 (seeds 1 to 3). H11.5: the H6 rule with rho 0.95, plus
  the lowest domain accuracy in passes 2 and 3 (descriptive). The main results stay at rho 0.99; no other rho is tested.

## Fixed random domain orders (S2)

`np.random.default_rng(k).permutation(15)` over the standard order
gau sho imp def gla mot zoo sno fro fog bri con ela pix jpg:

1. sho ela sno bri jpg gla mot fro gau fog imp pix con zoo def
2. fog sno zoo pix imp gau ela jpg con bri mot def gla fro sho
3. con fog jpg imp pix gau bri sho gla sno zoo ela mot def fro
4. ela sho bri gau imp sno fog fro pix zoo gla def mot con jpg
5. sno def con sho jpg fog bri imp gla ela zoo gau pix mot fro

## Outcomes in short

Passed: H1, H2 (CIFAR), H3 (single seed), H4 ("comparable"), H5 (CIFAR-100-C), H6, H8 (CIFAR-100-C), H9 gate.
Failed or flagged and reported: H5 on CIFAR-10-C (3 of 5 orders), H7 on CIFAR-10-C (below ZS), H8 not shown on
CIFAR-10-C, H1 and H2 on ImageNet-C (LMR does not collapse there), H11.1 on CIFAR-10-C (no difference shown) and
H11.4 on CIFAR-10-C (flag).
