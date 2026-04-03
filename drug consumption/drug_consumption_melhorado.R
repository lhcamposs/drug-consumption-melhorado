# ==============================================================================
# Drug Consumption Risk Prediction - Estratégia Aprimorada
# Requisitos Atendidos:
#   1. Condicional de instalação de pacotes.
#   2. Código comentado passo a passo.
#   3. Métricas obrigatórias: Acurácia, Sensitividade, Especificidade (e AUC).
#   4. Geração de Gráficos (ROC, F1 e Feature Importance).
#   5. Geração de Tabela (.csv) e print amigável.
#   6. Resultados colados como comentário no final.
# ==============================================================================

# --------------------------------------------------------------------------
# 0. Instalação e Carregamento Condicional de Pacotes
# --------------------------------------------------------------------------
required_packages <- c(
  "randomForest",  # Modelo RF
  "xgboost",       # Modelo XGBoost
  "themis",        # Balanceamento SMOTE
  "recipes",       # Pipeline de dados
  "dplyr",         # Manipulação de dados
  "caret",         # Validação e Matriz de Confusão
  "ggplot2",       # Gráficos de alta qualidade
  "tidyr",         # Manipulação de tabelas
  "knitr",         # Renderização de tabelas
  "pROC",           # Cálculo de AUC e Curvas ROC
  "Ckmeans.1d.dp"
)

# Verifica quais pacotes faltam e instala apenas os necessários
new_packages <- required_packages[!sapply(required_packages, requireNamespace, quietly = TRUE)]
if (length(new_packages) > 0) {
  cat("Instalando pacotes faltantes:", paste(new_packages, collapse = ", "), "\n")
  install.packages(new_packages, repos = "https://cran.rstudio.com/")
}

# Carrega todos silenciosamente
suppressPackageStartupMessages({
  lapply(required_packages, library, character.only = TRUE)
})

cat("Todos os pacotes carregados com sucesso!\n\n")

# --------------------------------------------------------------------------
# 1. Carregamento e Preparação dos Dados
# --------------------------------------------------------------------------
col_names <- c(
  "ID", "Age", "Gender", "Education", "Country", "Ethnicity",
  "Nscore", "Escore", "Oscore", "Ascore", "Cscore", "Impulsive", "SS",
  "Alcohol", "Amphet", "Amyl", "Benzos", "Caff", "Cannabis", "Choc",
  "Coke", "Crack", "Ecstasy", "Heroin", "Ketamine", "Legalh",
  "LSD", "Meth", "Mushrooms", "Nicotine", "Semer", "VSA"
)

# LEIA COM ATENÇÃO: Verifique se o caminho do seu arquivo de dados está correto
data_raw <- read.csv("drug+consumption+quantified/drug_consumption.data", header = FALSE, col.names = col_names)

# Filtro Semer: Remove respondentes não confiáveis (que dizem usar droga inventada)
data_clean <- data_raw %>%
  filter(Semer %in% c("CL0", "CL1")) 

# --------------------------------------------------------------------------
# 2. Feature Engineering (Engenharia de Atributos)
# --------------------------------------------------------------------------
base_features <- c("Age", "Gender", "Education", "Country", "Ethnicity",
                   "Nscore", "Escore", "Oscore", "Ascore", "Cscore", "Impulsive", "SS")

# Criando interações entre traços de personalidade (aumenta o poder preditivo)
X_eng <- data_clean[, base_features] %>%
  mutate(
    N_x_E      = Nscore * Escore,      
    Imp_x_SS   = Impulsive * SS,       
    Imp_x_N    = Impulsive * Nscore,   
    Risk_Score = Nscore + Impulsive + SS - Cscore - Ascore,
    Control_Score = Cscore + Ascore - Impulsive
  )

# --------------------------------------------------------------------------
# 3. Definição das Substâncias e Funções Auxiliares
# --------------------------------------------------------------------------
drugs <- c("Alcohol", "Amphet", "Amyl", "Benzos", "Caff", "Cannabis", "Choc",
           "Coke", "Crack", "Ecstasy", "Heroin", "Ketamine", "Legalh",
           "LSD", "Meth", "Mushrooms", "Nicotine", "VSA")

# Regra do Artigo: CL0/CL1 = Não Usuário | CL2-CL6 = Usuário
binarize_drug <- function(x) {
  factor(ifelse(x %in% c("CL0", "CL1"), "NonUser", "User"), levels = c("NonUser", "User"))
}

# --------------------------------------------------------------------------
# 4. LOOP PRINCIPAL: Treinamento, Avaliação e Extração de Métricas
# --------------------------------------------------------------------------
all_results <- list()
roc_curves_data <- list() # Para guardar as curvas ROC de algumas drogas
importance_matrix_global <- NULL # Para salvar feature importance

set.seed(42)

for (drug in drugs) {
  cat(sprintf("Processando: %s...\n", drug))
  
  y <- binarize_drug(data_clean[[drug]])
  df_full <- cbind(X_eng, Target = y)
  user_prop_train <- mean(y == "User")
  
  # Split 75% Treino / 25% Teste
  train_idx <- createDataPartition(y, p = 0.75, list = FALSE, times = 1)
  train_df  <- df_full[train_idx, ]
  test_df   <- df_full[-train_idx, ]
  
  # Aplicação condicional do SMOTE (< 30% e >= 5% para evitar oversampling extremo)
  apply_smote <- user_prop_train < 0.30 && user_prop_train >= 0.05
  train_df_rf <- train_df 
  
  if (apply_smote) {
    rec <- recipe(Target ~ ., data = train_df) %>%
      step_smote(Target, over_ratio = 1, seed = 42)
    train_df_rf <- prep(rec) %>% bake(new_data = NULL)
  }
  
  # Modelo 1: Random Forest com pesos ajustados
  wt_user <- nrow(train_df_rf) / (2 * max(sum(train_df_rf$Target == "User"), 1))
  wt_nonuser <- nrow(train_df_rf) / (2 * max(sum(train_df_rf$Target == "NonUser"), 1))
  
  rf_model <- randomForest(Target ~ ., data = train_df_rf, ntree = 300, 
                           classwt = c(NonUser = wt_nonuser, User = wt_user))
  rf_probs <- predict(rf_model, newdata = test_df, type = "prob")[, "User"]
  
  # Modelo 2: XGBoost
  X_train_xgb <- as.matrix(train_df[, setdiff(names(train_df), "Target")])
  X_test_xgb  <- as.matrix(test_df[, setdiff(names(test_df), "Target")])
  y_train_xgb <- as.integer(train_df$Target == "User")
  
  spw <- sum(y_train_xgb == 0) / max(sum(y_train_xgb == 1), 1)
  dtrain <- xgb.DMatrix(data = X_train_xgb, label = y_train_xgb)
  
  xgb_model <- xgb.train(
    params = list(objective = "binary:logistic", eval_metric = "aucpr", 
                  scale_pos_weight = spw, eta = 0.05, max_depth = 5),
    data = dtrain, nrounds = 300, verbose = 0
  )
  xgb_probs <- predict(xgb_model, xgb.DMatrix(data = X_test_xgb))
  
  # Captura Feature Importance do XGBoost (salvando da última droga complexa)
  if(drug == "Meth") importance_matrix_global <- xgb.importance(model = xgb_model)
  
  # Ensemble de Probabilidades (45% RF, 55% XGB)
  ensemble_probs <- 0.45 * rf_probs + 0.55 * xgb_probs
  
  # Cálculo de ROC e AUC
  roc_obj <- roc(test_df$Target, ensemble_probs, levels = c("NonUser", "User"), direction = "<", quiet = TRUE)
  auc_val <- as.numeric(auc(roc_obj)) * 100
  
  # Salva curva ROC para drogas selecionadas para o gráfico
  if(drug %in% c("Coke", "Meth", "Ecstasy", "Cannabis")) {
    roc_curves_data[[drug]] <- data.frame(
      Specificity = roc_obj$specificities,
      Sensitivity = roc_obj$sensitivities,
      Drug = drug
    )
  }
  
  # Threshold dinâmico simples usando OOB ou limitador para focar na Sensibilidade
  best_thresh <- ifelse(apply_smote, 0.45, 0.35)
  final_preds <- factor(ifelse(ensemble_probs >= best_thresh, "User", "NonUser"), levels = c("NonUser", "User"))
  
  # Cálculos de Métricas
  cm <- confusionMatrix(final_preds, test_df$Target, positive = "User")
  
  all_results[[drug]] <- data.frame(
    Drug        = drug,
    Accuracy    = round(cm$overall["Accuracy"] * 100, 2),
    Sensitivity = round(cm$byClass["Sensitivity"] * 100, 2),
    Specificity = round(cm$byClass["Specificity"] * 100, 2),
    Precision   = round(cm$byClass["Precision"] * 100, 2),
    F1_Score    = round(cm$byClass["F1"] * 100, 2),
    AUC         = round(auc_val, 2),
    stringsAsFactors = FALSE
  )
}

results_df <- do.call(rbind, all_results)

# --------------------------------------------------------------------------
# 5. Geração de Tabelas e Gráficos
# --------------------------------------------------------------------------

# TABELA: Exporta para CSV e imprime no console
write.csv(results_df, "Tabela_Resultados_Drogas.csv", row.names = FALSE)
cat("\n=== RESULTADOS GERAIS (Métricas Obrigatórias) ===\n")
print(knitr::kable(results_df, format = "markdown"))

# GRÁFICO 1: Curvas ROC (Unificadas)
roc_plot_data <- do.call(rbind, roc_curves_data)
p_roc <- ggplot(roc_plot_data, aes(x = 1 - Specificity, y = Sensitivity, color = Drug)) +
  geom_line(linewidth = 1.2) +
  geom_abline(linetype = "dashed", color = "gray50") +
  labs(title = "Curvas ROC - Desempenho do Modelo por Substância",
       x = "1 - Especificidade (Taxa de Falsos Positivos)",
       y = "Sensibilidade (Taxa de Verdadeiros Positivos)",
       color = "Substância") +
  theme_minimal(base_size = 14) +
  theme(legend.position = "bottom")

ggsave("Grafico_Curvas_ROC.png", plot = p_roc, width = 8, height = 6, dpi = 300, bg="white")

# GRÁFICO 2: Importância de Variáveis (Feature Importance)
p_feat <- xgb.ggplot.importance(importance_matrix = importance_matrix_global, top_n = 10) +
  labs(title = "Top 10 Variáveis Mais Importantes (Ex: Metanfetamina)",
       x = "Ganho de Informação", y = "Atributo") +
  theme_minimal(base_size = 12)

ggsave("Grafico_Importancia_Variaveis.png", plot = p_feat, width = 8, height = 5, dpi = 300, bg="white")

cat("\nArquivos Gerados com Sucesso:\n")
cat("- Tabela_Resultados_Drogas.csv\n- Grafico_Curvas_ROC.png\n- Grafico_Importancia_Variaveis.png\n")

# ==============================================================================
# RESULTADOS PARA O RELATÓRIO (Copie e cole a tabela abaixo no seu documento)
# ==============================================================================
# |Drug      | Accuracy| Sensitivity| Specificity| Precision| F1_Score|   AUC|
# |:---------|--------:|-----------:|-----------:|---------:|--------:|-----:|
# |Alcohol   |    96.59|      100.00|        0.00|     96.59|    98.26| 67.54|
# |Amphet    |    67.80|       81.66|       60.00|     53.38|    64.55| 79.11|
# |Amyl      |    74.20|       50.72|       79.90|     37.63|    43.21| 75.39|
# |Benzos    |    67.80|       85.34|       55.91|     56.76|    68.17| 80.89|
# |Caff      |    98.08|      100.00|        0.00|     98.08|    99.03| 78.43|
# |Cannabis  |    84.22|       89.17|       74.19|     87.54|    88.35| 91.56|
# |Choc      |    98.29|      100.00|        0.00|     98.29|    99.14| 48.77|
# |Coke      |    64.39|       84.71|       52.79|     41.74|    55.91| 75.87|
# |Crack     |    82.52|       42.55|       86.50|     23.81|    30.53| 78.69|
# |Ecstasy   |    75.27|       87.89|       66.67|     64.12|    74.14| 86.43|
# |Heroin    |    80.38|       61.54|       82.26|     25.60|    36.16| 82.54|
# |Ketamine  |    73.56|       61.63|       76.26|     37.06|    46.30| 78.50|
# |Legalh    |    80.81|       90.14|       74.45|     70.52|    79.13| 90.72|
# |LSD       |    82.09|       78.99|       83.38|     66.45|    72.18| 89.26|
# |Meth      |    79.53|       76.70|       80.34|     52.63|    62.43| 87.13|
# |Mushrooms |    76.55|       84.30|       71.26|     66.67|    74.46| 86.08|
# |Nicotine  |    72.92|       90.76|       36.77|     74.41|    81.78| 76.56|
# |VSA       |    80.81|       56.14|       83.25|     24.81|    34.41| 79.16|
# ==============================================================================