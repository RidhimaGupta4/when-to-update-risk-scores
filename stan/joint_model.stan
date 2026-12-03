// Bayesian shared-random-effects joint model -- identical to dynpred.joint.joint_model (NumPyro).
//
// Longitudinal: y_ij ~ N(m_i(t_ij), sigma_e),  m_i(t) = beta0 + betaX*X_i + b0_i + (beta_t + b1_i) * t
// Survival:     h_i(t) = lambda * kappa * t^(kappa-1) * exp(gX*X_i + gG*G_i + alpha * m_i(t))   (Weibull)
// Cumulative hazard by 15-point Gauss-Legendre quadrature.
//
// Correctly specified in the "linear" scenarios; MIS-specified in the "non-linear" scenarios
// (true state has OU drift) and whenever visits are informative (the visit process is ignored).
data {
  int<lower=1> N;
  int<lower=1> M;
  array[M] int<lower=1, upper=N> id;
  vector[M] t_obs;
  vector[M] y;
  vector[N] X;
  vector[N] G;
  vector<lower=0>[N] T;
  vector<lower=0, upper=1>[N] delta;
  int<lower=1> K;
  vector[K] gl_x;
  vector[K] gl_w;
}
parameters {
  real beta0;
  real betaX;
  real beta_t;
  real<lower=0> sigma_e;
  vector<lower=0>[2] sigma_b;
  cholesky_factor_corr[2] L_b;
  matrix[N, 2] z_b;                 // non-centred random effects
  real log_lambda;
  real<lower=0> kappa;
  real gX;
  real gG;
  real alpha;
}
transformed parameters {
  matrix[2, 2] A = diag_pre_multiply(sigma_b, L_b);
  matrix[N, 2] b = z_b * A';
}
model {
  beta0 ~ normal(0, 2);
  betaX ~ normal(0, 2);
  beta_t ~ normal(0, 1);
  sigma_e ~ normal(0, 1);
  sigma_b ~ normal(0, 1);
  L_b ~ lkj_corr_cholesky(2);
  to_vector(z_b) ~ std_normal();
  log_lambda ~ normal(-3, 2);
  kappa ~ lognormal(0, 0.5);
  gX ~ normal(0, 1);
  gG ~ normal(0, 1);
  alpha ~ normal(0, 1);

  y ~ normal(beta0 + betaX * X[id] + b[id, 1] + (beta_t + b[id, 2]) .* t_obs, sigma_e);

  {
    vector[N] lin = gX * X + gG * G;
    vector[N] int0 = beta0 + betaX * X + b[, 1];
    vector[N] slope = beta_t + b[, 2];
    vector[N] cumhaz = rep_vector(0, N);
    for (k in 1:K) {
      vector[N] tk = fmax(0.5 * T * (gl_x[k] + 1), 1e-10);
      cumhaz += gl_w[k] * exp(log_lambda + log(kappa) + (kappa - 1) * log(tk) + lin
                              + alpha * (int0 + slope .* tk));
    }
    cumhaz = 0.5 * T .* cumhaz;
    vector[N] log_h_T = log_lambda + log(kappa) + (kappa - 1) * log(T) + lin + alpha * (int0 + slope .* T);
    target += dot_product(delta, log_h_T) - sum(cumhaz);
  }
}
generated quantities {
  matrix[2, 2] Sigma_b = A * A';
}
