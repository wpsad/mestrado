# ============================================================
# PIPELINE MHB MULTIVARIADO HIERARQUICO BAYESIANO
# Base: database_ia.xlsx | aba: dados
# R + cmdstanr + Stan
# Unidade de análise: ocupação (uma linha por onet_soc_code)
# ============================================================

# INSTALAÇÃO (executar uma única vez, se necessário):
# install.packages(c("readxl", "dplyr", "tidyr", "ggplot2", "posterior", "bayesplot", "loo", "cmdstanr"))
# cmdstanr::install_cmdstan()

suppressPackageStartupMessages({
  library(readxl)
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(posterior)
  library(bayesplot)
  library(loo)
  library(cmdstanr)
})

set.seed(20261205)

# 1. IMPORTAÇÃO ----------------------------------------------------------
arquivo <- "database_ia.xlsx"  # ajuste para o caminho completo, se necessário
aba <- "dados"
if (!file.exists(arquivo)) stop("Não encontrei database_ia.xlsx no diretório de trabalho.")
dados <- read_excel(arquivo, sheet = aba) |> as.data.frame()

# 2. VARIÁVEIS -----------------------------------------------------------
id_var <- "onet_soc_code"
perfil_vars <- c("abilities", "work_styles", "interests")
comunidades <- c(
  "technical_operational", "human_development", "technical_scientific",
  "resource_management", "cognitive_communicative"
)
indicadores_ia <- c(
  "language_modeling_exposure", "image_generation_exposure",
  "robot_exposure", "observed_exposure"
)
necessarias <- c(id_var, perfil_vars, comunidades, indicadores_ia)
faltantes <- setdiff(necessarias, names(dados))
if (length(faltantes)) stop("Variáveis ausentes: ", paste(faltantes, collapse = ", "))

# A planilha atual tem occupational_profile com 29 níveis. O modelo abaixo
# NÃO usa essa coluna: usa abilities, work_styles e interests como três
# dimensões categóricas distintas. Se a intenção for uma variável integrada
# com exatamente três macroperfis, será necessário fornecer o mapeamento
# dos 29 perfis para esses três grupos; ele não existe nesta planilha.

# 3. CONTROLE DE QUALIDADE -----------------------------------------------
if (anyDuplicated(dados[[id_var]]) > 0) {
  print(dados |> count(.data[[id_var]]) |> filter(n > 1))
  stop("Há códigos ocupacionais duplicados.")
}
if (anyNA(dados[, necessarias])) {
  print(colSums(is.na(dados[, necessarias])))
  stop("Há valores ausentes. Defina como tratá-los antes da estimação.")
}

# Preservar níveis ambíguos como categorias próprias.
dados <- dados |>
  mutate(
    onet_soc_code = as.character(.data[[id_var]]),
    abilities = factor(abilities),
    work_styles = factor(work_styles),
    interests = factor(interests)
  )

# Categorias de referência (quando presentes)
if ("cognitive_communicative" %in% levels(dados$abilities))
  dados$abilities <- relevel(dados$abilities, "cognitive_communicative")
if ("relational_leadership_adaptation" %in% levels(dados$work_styles))
  dados$work_styles <- relevel(dados$work_styles, "relational_leadership_adaptation")
if ("realistic_conventional" %in% levels(dados$interests))
  dados$interests <- relevel(dados$interests, "realistic_conventional")

for (v in perfil_vars) {
  cat("\nDistribuição de", v, "\n")
  print(table(dados[[v]], useNA = "ifany"))
}
cat("\nN ocupações:", nrow(dados), " | códigos únicos:", dplyr::n_distinct(dados[[id_var]]), "\n")

# 4. EXPLORAÇÃO DOS DADOS -----------------------------------------------
print(summary(dados[, c(comunidades, indicadores_ia)]))
mat_cor <- cor(dados[, c(comunidades, indicadores_ia)], use = "pairwise.complete.obs")
print(round(mat_cor, 3))
cat("\nProporção de zeros em observed_exposure:",
    mean(dados$observed_exposure == 0), "\n")
write.csv(round(mat_cor, 4), "matriz_correlacoes_MHB.csv")

# 5. PADRONIZAÇÃO --------------------------------------------------------
# Desfechos padronizados separadamente por comunidade. Assim, coeficientes
# representam diferenças em desvios-padrão dentro de cada comunidade.
Y <- scale(as.matrix(dados[, comunidades]))
colnames(Y) <- comunidades

# Preditores tecnológicos padronizados individualmente.
for (v in indicadores_ia) {
  dados[[paste0(v, "_z")]] <- as.numeric(scale(dados[[v]]))
}

# 6. MODELO STAN ---------------------------------------------------------
# Hierarquia: para cada preditor k, os cinco coeficientes (um por comunidade)
# são parcialmente agrupados em torno de uma média comum mu_beta[k], com
# dispersão tau_beta[k]. A matriz residual multivariada Sigma representa as
# correlações remanescentes entre as cinco comunidades.

stan_code <- '
data {
  int<lower=1> N;
  int<lower=2> C;
  int<lower=1> K;
  matrix[N, C] Y;
  matrix[N, K] X;                 // primeira coluna = intercepto
  vector<lower=0>[K] prior_scale;
  int<lower=1> N_ppc;
  array[N_ppc] int<lower=1, upper=N> ppc_idx;
}
parameters {
  vector[C] alpha;
  matrix[K - 1, C] beta;
  vector[K - 1] mu_beta;
  vector<lower=0>[K - 1] tau_beta;
  vector<lower=0>[C] sigma;
  cholesky_factor_corr[C] L_Omega;
}
transformed parameters {
  matrix[C, C] L_Sigma;
  L_Sigma = diag_pre_multiply(sigma, L_Omega);
}
model {
  alpha ~ normal(0, 1);
  mu_beta ~ normal(0, prior_scale[2:K]);
  tau_beta ~ normal(0, prior_scale[2:K]);
  to_vector(beta) ~ normal(to_vector(rep_matrix(mu_beta, C)),
                           to_vector(rep_matrix(tau_beta, C)));
  sigma ~ normal(0, 1);
  L_Omega ~ lkj_corr_cholesky(2);

  for (n in 1:N) {
    vector[C] mu_n;
    mu_n = alpha + beta\' * X[n, 2:K]\';
    Y[n]\' ~ multi_normal_cholesky(mu_n, L_Sigma);
  }
}
generated quantities {
  corr_matrix[C] Omega;
  cov_matrix[C] Sigma;
  vector[N] log_lik;
  matrix[N_ppc, C] Y_rep;
  Omega = multiply_lower_tri_self_transpose(L_Omega);
  Sigma = quad_form_diag(Omega, sigma);
  for (n in 1:N) {
    vector[C] mu_n;
    mu_n = alpha + beta\' * X[n, 2:K]\';
    log_lik[n] = multi_normal_cholesky_lpdf(Y[n]\' | mu_n, L_Sigma);
  }
  for (i in 1:N_ppc) {
    int n;
    vector[C] mu_n;
    n = ppc_idx[i];
    mu_n = alpha + beta\' * X[n, 2:K]\';
    Y_rep[i] = multi_normal_cholesky_rng(mu_n, L_Sigma)\';
  }
}
'

stan_file <- write_stan_file(stan_code)
stan_model <- cmdstan_model(stan_file)
ppc_indices <- list()

# 7. MATRIZ DE PREDITORES E ESPECIFICAÇÕES -------------------------------
# M0: dimensões humanas.
# M1: dimensões humanas + efeito principal de um indicador de IA.
# M2: dimensões humanas + IA + interações entre cada dimensão humana e IA.

montar_X <- function(tipo = c("M0", "M1", "M2"), ia = NULL) {
  tipo <- match.arg(tipo)
  if (tipo == "M0") {
    f <- ~ abilities + work_styles + interests
  } else if (tipo == "M1") {
    if (is.null(ia)) stop("Informe o indicador tecnológico para M1.")
    f <- as.formula(paste("~ abilities + work_styles + interests +", ia))
  } else {
    if (is.null(ia)) stop("Informe o indicador tecnológico para M2.")
    f <- as.formula(paste(
      "~ abilities + work_styles + interests +", ia,
      "+ abilities:", ia,
      "+ work_styles:", ia,
      "+ interests:", ia
    ))
  }
  X <- model.matrix(f, data = dados)
  storage.mode(X) <- "double"
  X
}

# 8. FUNÇÃO DE AJUSTE -----------------------------------------------------
ajustar_modelo <- function(X, nome, iter_warmup = 2000, iter_sampling = 2000) {
  # Priors mais concentrados para termos de interação.
  termos <- colnames(X)
  escala <- rep(0.5, ncol(X))
  escala[grepl(":", termos)] <- 0.3
  escala[1] <- 1.0  # interceptos não recebem prior_scale hierárquico

  ppc_idx <- sample(seq_len(nrow(Y)), min(50, nrow(Y)))
  ppc_indices[[nome]] <<- ppc_idx
  stan_data <- list(
    N = nrow(Y), C = ncol(Y), K = ncol(X),
    Y = Y, X = X, prior_scale = escala,
    N_ppc = length(ppc_idx), ppc_idx = ppc_idx
  )

  cat("\nAjustando", nome, "| N =", nrow(Y), "| K =", ncol(X), "\n")
  fit <- stan_model$sample(
    data = stan_data,
    seed = 20261205,
    chains = 4,
    parallel_chains = 4,
    iter_warmup = iter_warmup,
    iter_sampling = iter_sampling,
    adapt_delta = 0.99,
    max_treedepth = 15,
    refresh = 500
  )
  fit$save_object(file = paste0(nome, ".rds"))
  write.csv(data.frame(beta_index = seq_len(ncol(X) - 1), predictor = colnames(X)[-1]),
            paste0(nome, "_mapeamento_preditores.csv"), row.names = FALSE)
  write.csv(data.frame(outcome_index = seq_along(comunidades), community = comunidades),
            paste0(nome, "_mapeamento_desfechos.csv"), row.names = FALSE)
  saveRDS(list(fit = fit, X_names = colnames(X), ppc_idx = ppc_idx), paste0(nome, "_com_metadados.rds"))
  fit
}

# 9. AJUSTE DOS NOVE MODELOS ---------------------------------------------
# Modelo de referência
X_M0 <- montar_X("M0")
fit_M0 <- ajustar_modelo(X_M0, "MHB_M0_perfis")

# Quatro modelos com efeito principal de exposição
fits_M1 <- list()
for (ia in indicadores_ia) {
  ia_z <- paste0(ia, "_z")
  X <- montar_X("M1", ia_z)
  fits_M1[[ia]] <- ajustar_modelo(X, paste0("MHB_M1_", ia))
}

# Quatro modelos com interações
fits_M2 <- list()
for (ia in indicadores_ia) {
  ia_z <- paste0(ia, "_z")
  X <- montar_X("M2", ia_z)
  fits_M2[[ia]] <- ajustar_modelo(X, paste0("MHB_M2_", ia, "_interacoes"))
}

# 10. DIAGNÓSTICOS --------------------------------------------------------
fits <- c(list(MHB_M0 = fit_M0),
          setNames(fits_M1, paste0("MHB_M1_", names(fits_M1))),
          setNames(fits_M2, paste0("MHB_M2_", names(fits_M2))))

resumo_diagnosticos <- lapply(names(fits), function(nm) {
  fit <- fits[[nm]]
  s <- fit$summary()
  np <- fit$sampler_diagnostics(format = "draws_array")
  div <- sum(np[, , "divergent__"])
  td <- sum(np[, , "treedepth__"] >= 15)
  data.frame(
    modelo = nm,
    rhat_max = max(s$rhat, na.rm = TRUE),
    ess_bulk_min = min(s$ess_bulk, na.rm = TRUE),
    ess_tail_min = min(s$ess_tail, na.rm = TRUE),
    divergencias = div,
    treedepth_15 = td
  )
}) |> bind_rows()
print(resumo_diagnosticos)
write.csv(resumo_diagnosticos, "diagnosticos_MHB.csv", row.names = FALSE)

# 11. POSTERIOR PREDICTIVE CHECKS ----------------------------------------
# O Stan gera réplicas para uma amostra aleatória de até 50 ocupações.
for (nm in names(fits)) {
  fit <- fits[[nm]]
  yrep <- as_draws_matrix(fit$draws("Y_rep"))
  ij <- strcapture("Y_rep\\[(\\d+),(\\d+)\\]", colnames(yrep),
                   proto = list(i = integer(), c = integer()))
  ppc <- data.frame(
    i = ij$i, c = ij$c,
    median = apply(yrep, 2, median),
    lower = apply(yrep, 2, quantile, probs = 0.05),
    upper = apply(yrep, 2, quantile, probs = 0.95)
  )
  ppc$community <- comunidades[ppc$c]
  ppc$observed <- Y[ppc_indices[[nm]][ppc$i], ppc$c]
  write.csv(ppc, paste0("PPC_", nm, ".csv"), row.names = FALSE)
}

# 12. LOO MULTIVARIADO POR OCUPAÇÃO --------------------------------------
# Cada log_lik[n] corresponde ao vetor conjunto dos cinco desfechos de uma
# ocupação. Portanto, a unidade de validação é a ocupação, não uma linha
# comunidade-ocupação replicada.
extrair_loglik <- function(fit) {
  dr <- as_draws_matrix(fit$draws("log_lik"))
  dr[, grep("^log_lik\\[", colnames(dr)), drop = FALSE]
}

loos <- lapply(fits, function(fit) loo(extrair_loglik(fit)))
loo_comparacao <- loo_compare(loos)
print(loo_comparacao)
write.csv(as.data.frame(loo_comparacao), "comparacao_LOO_MHB.csv")

# 13. EXTRAÇÃO DOS PARÂMETROS --------------------------------------------
# beta[k,c] representa o coeficiente do preditor k na comunidade c.
# mu_beta[k] e tau_beta[k] representam a média e a heterogeneidade hierárquica
# do coeficiente k entre as cinco comunidades.
for (nm in names(fits)) {
  sumario <- fits[[nm]]$summary()
  write.csv(sumario, paste0("posterior_", nm, ".csv"), row.names = FALSE)
}

saveRDS(fits, "todos_modelos_MHB.rds")
write.csv(dados, "base_ocupacional_preparada_MHB.csv", row.names = FALSE)
cat("\nPipeline concluída. Consulte os arquivos CSV e RDS gerados.\n")

# ============================================================
# OBSERVAÇÕES PARA A ANÁLISE
# - observed_exposure tem limite inferior zero e pode ter muitos zeros.
#   O modelo principal o trata como preditor contínuo padronizado; faça uma
#   análise de sensibilidade com spline ou indicador (zero vs. positivo).
# - Não inserir os quatro indicadores simultaneamente no mesmo modelo:
#   as correlações entre eles justificam as quatro especificações separadas.
# - Não interpretar coeficientes como efeitos causais.
# - As categorias ambíguas permanecem como níveis dos fatores. Como robustez,
#   repetir os modelos sem ocupações ambíguas e comparar os resultados.
# - A padronização dos desfechos permite comparar efeitos em SD, mas elimina
#   diferenças de nível médio entre comunidades. Para preservar a escala
#   original, refaça Y sem scale() e ajuste priors às unidades observadas.
# - Prior predictive checks: antes da análise final, acrescente Y_rep no Stan
#   e examine se os priors geram dados plausíveis na escala padronizada.
# ============================================================
