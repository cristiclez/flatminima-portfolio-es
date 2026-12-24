# Adam vs SAM: design and checks

Background for the result in the [README](../README.md#adam-vs-sam); the full report is
[portfolio_specB.md](portfolio_specB.md).

**What exists.** A PyTorch allocator that minimises in-sample CVaR at 97.5% (Rockafellar-Uryasev form, checked against the cvxpy optimum), in two versions: free logits per asset ("direct") and a small network shared across assets that maps past features (21/63-day volatility, 21/126-day return, cross-sectionally standardised) to weights ("policy"). Weights come from a softmax with a per-asset cap. Both are trained with Adam and with SAM (Foret et al., 2021), with the same number of gradient evaluations. Curvature at the trained point is measured with Hessian-vector products (double backprop): Lanczos for the top eigenvalues, Hutchinson for the trace, and a one-step sharpness.

**What has been verified (tests).** SAM's update matches the closed-form formula; SAM with rho = 0 equals Adam; on a toy problem with a continuum of minima of different curvature SGD ends at lambda_max 9.2 and SAM(0.2) at 2.0; Lanczos, Hutchinson and the Hessian-vector product agree with dense linear algebra; the capped softmax sums to one and respects the cap; the features use only past data; the CVaR loss matches the cvxpy solution.

**Specification B is post hoc.** Specification A ([portfolio_baselines.md](portfolio_baselines.md)) degenerated: the minimum-variance portfolio held about 97% in a short Treasury ETF, and Sharpe ratios had no risk-free rate. Specification B (excess returns over the 3-month T-bill, 10% cap per asset, 756-day estimation window) was defined after seeing that, so it is a post hoc design and the report says so; A is left unchanged. The daily risk-free rate is DTB3/100/252, an approximation. Hyperparameters (learning rate, gradient budget, network size, cap) were fixed on synthetic data only; SAM's rho is limited to {0.05, 0.2}.
