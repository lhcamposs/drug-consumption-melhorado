# ==============================================================================
# Drug Consumption Risk Prediction - Estratégia Final Completa
# Requisitos:
#   1. Instalação condicional de pacotes.
#   2. Código 100% comentado.
#   3. Métricas: Acurácia, Sensitividade, Especificidade, AUC, F1, Precisão.
#   4. Gráficos (ROC, Feature Importance, Comparativo F1).
#   5. Exportação de Tabela (.csv).
#   6. Comparação automática com os resultados do Artigo Original.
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
  "ggplot2",       # Gráficos
  "tidyr",         # Manipulação de tabelas (pivot)
  "knitr",         # Renderização de tabelas
  "pROC",          # Cálculo de AUC e ROC
  "Ckmeans.1d.dp"  # Dependência para o gráfico do XGBoost
)

new_packages <- required_packages[!sapply(required_packages, requireNamespace, quietly = TRUE)]
if (length(new_packages) > 0) {
  cat("Instalando pacotes faltantes:", paste(new_packages, collapse = ", "), "\n")
  install.packages(new_packages, repos = "https://cran.rstudio.com/")
}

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

data_raw <- read.csv("drug+consumption+quantified/drug_consumption.data", header = FALSE, col.names = col_names)

# Filtro Semer: Remove respondentes que afirmaram usar a droga inventada
data_clean <- data_raw %>% filter(Semer %in% c("CL0", "CL1")) 

# --------------------------------------------------------------------------
# 2. Feature Engineering
# --------------------------------------------------------------------------
base_features <- c("Age", "Gender", "Education", "Country", "Ethnicity",
                   "Nscore", "Escore", "Oscore", "Ascore", "Cscore", "Impulsive", "SS")

X_eng <- data_clean[, base_features] %>%
  mutate(
    N_x_E      = Nscore * Escore,      
    Imp_x_SS   = Impulsive * SS,       
    Imp_x_N    = Impulsive * Nscore,   
    Risk_Score = Nscore + Impulsive + SS - Cscore - Ascore,
    Control_Score = Cscore + Ascore - Impulsive
  )

# --------------------------------------------------------------------------
# 3. Resultados do Artigo Original (Para Comparação)
# --------------------------------------------------------------------------
drugs <- c("Alcohol", "Amphet", "Amyl", "Benzos", "Caff", "Cannabis", "Choc",
           "Coke", "Crack", "Ecstasy", "Heroin", "Ketamine", "Legalh",
           "LSD", "Meth", "Mushrooms", "Nicotine", "VSA")

paper_results <- data.frame(
  Drug         = drugs,
  Paper_Acc    = c(96.58, 71.58, 81.45, 69.23, 98.08, 81.88, 98.29,
                   69.08, 87.21, 74.84, 87.63, 80.77, 81.24,
                   81.20, 77.14, 75.64, 71.43, 85.47),
  Paper_Sens   = c(100.0, 56.55, 32.61, 52.63, 100.0, 88.85, 100.0,
                   43.53, 17.02, 67.74, 25.00, 30.23, 72.49,
                   69.34, 45.63, 64.33, 85.35, 26.79),
  Paper_Spec   = c(0.00, 80.00, 93.37, 80.58, 0.00, 67.74, 0.00,
                   83.61, 95.02, 79.51, 95.44, 92.15, 87.14,
                   86.10, 86.03, 82.15, 43.23, 93.45),
  Paper_F1     = c(98.26, 58.82, 40.82, 58.14, 99.03, 86.78, 99.14,
                   50.51, 21.05, 68.11, 30.95, 36.62, 75.69,
                   68.35, 46.77, 65.87, 80.00, 30.61)
)

binarize_drug <- function(x) {
  factor(ifelse(x %in% c("CL0", "CL1"), "NonUser", "User"), levels = c("NonUser", "User"))
}

# --------------------------------------------------------------------------
# 4. LOOP PRINCIPAL
# --------------------------------------------------------------------------
all_results <- list()
roc_curves_data <- list()
importance_matrix_global <- NULL

set.seed(42)

for (drug in drugs) {
  cat(sprintf("Processando: %s...\n", drug))
  
  y <- binarize_drug(data_clean[[drug]])
  df_full <- cbind(X_eng, Target = y)
  user_prop_train <- mean(y == "User")
  
  train_idx <- createDataPartition(y, p = 0.75, list = FALSE, times = 1)
  train_df  <- df_full[train_idx, ]
  test_df   <- df_full[-train_idx, ]
  
  # SMOTE
  apply_smote <- user_prop_train < 0.30 && user_prop_train >= 0.05
  train_df_rf <- train_df 
  
  if (apply_smote) {
    rec <- recipe(Target ~ ., data = train_df) %>% step_smote(Target, over_ratio = 1, seed = 42)
    train_df_rf <- prep(rec) %>% bake(new_data = NULL)
  }
  
  # RF
  wt_user <- nrow(train_df_rf) / (2 * max(sum(train_df_rf$Target == "User"), 1))
  wt_nonuser <- nrow(train_df_rf) / (2 * max(sum(train_df_rf$Target == "NonUser"), 1))
  rf_model <- randomForest(Target ~ ., data = train_df_rf, ntree = 300, classwt = c(NonUser = wt_nonuser, User = wt_user))
  rf_probs <- predict(rf_model, newdata = test_df, type = "prob")[, "User"]
  
  # XGB
  X_train_xgb <- as.matrix(train_df[, setdiff(names(train_df), "Target")])
  X_test_xgb  <- as.matrix(test_df[, setdiff(names(test_df), "Target")])
  y_train_xgb <- as.integer(train_df$Target == "User")
  
  spw <- sum(y_train_xgb == 0) / max(sum(y_train_xgb == 1), 1)
  dtrain <- xgb.DMatrix(data = X_train_xgb, label = y_train_xgb)
  xgb_model <- xgb.train(params = list(objective = "binary:logistic", eval_metric = "aucpr", scale_pos_weight = spw, eta = 0.05, max_depth = 5), data = dtrain, nrounds = 300, verbose = 0)
  xgb_probs <- predict(xgb_model, xgb.DMatrix(data = X_test_xgb))
  
  if(drug == "Meth") importance_matrix_global <- xgb.importance(model = xgb_model)
  
  # Ensemble e ROC
  ensemble_probs <- 0.45 * rf_probs + 0.55 * xgb_probs
  roc_obj <- roc(test_df$Target, ensemble_probs, levels = c("NonUser", "User"), direction = "<", quiet = TRUE)
  
  if(drug %in% c("Coke", "Meth", "Ecstasy", "Cannabis")) {
    roc_curves_data[[drug]] <- data.frame(Specificity = roc_obj$specificities, Sensitivity = roc_obj$sensitivities, Drug = drug)
  }
  
  best_thresh <- ifelse(apply_smote, 0.45, 0.35)
  final_preds <- factor(ifelse(ensemble_probs >= best_thresh, "User", "NonUser"), levels = c("NonUser", "User"))
  cm <- confusionMatrix(final_preds, test_df$Target, positive = "User")
  
  all_results[[drug]] <- data.frame(
    Drug = drug, Accuracy = round(cm$overall["Accuracy"] * 100, 2), Sensitivity = round(cm$byClass["Sensitivity"] * 100, 2),
    Specificity = round(cm$byClass["Specificity"] * 100, 2), Precision = round(cm$byClass["Precision"] * 100, 2),
    F1_Score = round(cm$byClass["F1"] * 100, 2), AUC = round(as.numeric(auc(roc_obj)) * 100, 2), stringsAsFactors = FALSE
  )
}

results_df <- do.call(rbind, all_results)

# --------------------------------------------------------------------------
# 5. COMPARAÇÃO COM O ARTIGO E EXPORTAÇÃO
# --------------------------------------------------------------------------
comparison <- merge(results_df, paper_results, by = "Drug") %>%
  mutate(
    Delta_F1 = round(F1_Score - Paper_F1, 2),
    Delta_Sens = round(Sensitivity - Paper_Sens, 2),
    Melhorou = ifelse(Delta_F1 > 0, "SIM ✓", "NÃO ✗")
  ) %>% arrange(desc(Delta_F1))

cat("\n=================================================================\n")
cat("    COMPARAÇÃO COM O ARTIGO — Δ = Nosso Modelo − Artigo Base\n")
cat("=================================================================\n")
print(comparison %>% select(Drug, F1_Score, Paper_F1, Delta_F1, Sensitivity, Paper_Sens, Delta_Sens, Melhorou), row.names = FALSE)

write.csv(results_df, "Tabela_Resultados_Drogas.csv", row.names = FALSE)

# --------------------------------------------------------------------------
# 6. GRÁFICOS
# --------------------------------------------------------------------------
# GRÁFICO 1: Curvas ROC (Unificadas)
roc_plot_data <- do.call(rbind, roc_curves_data)
p_roc <- ggplot(roc_plot_data, aes(x = 1 - Specificity, y = Sensitivity, color = Drug)) +
  geom_line(linewidth = 1.2) + 
  geom_abline(linetype = "dashed", color = "gray50") +
  labs(title = "Curvas ROC - Desempenho do Modelo por Substância", x = "1 - Especificidade", y = "Sensibilidade", color = "Substância") +
  theme_minimal(base_size = 14) + theme(legend.position = "bottom")
ggsave("Grafico1_Curvas_ROC.png", plot = p_roc, width = 8, height = 6, dpi = 300, bg="white")

# GRÁFICO 2: Feature Importance
p_feat <- xgb.ggplot.importance(importance_matrix = importance_matrix_global, top_n = 10) +
  labs(title = "Top 10 Variáveis Mais Importantes (Metanfetamina)", x = "Ganho de Informação", y = "Atributo") +
  theme_minimal(base_size = 12)
ggsave("Grafico2_Importancia_Variaveis.png", plot = p_feat, width = 8, height = 5, dpi = 300, bg="white")

# GRÁFICO 3: Comparativo de F1-Score (Nosso Modelo vs Artigo)
plot_data_f1 <- comparison %>%
  select(Drug, F1_Score, Paper_F1) %>%
  pivot_longer(cols = c(F1_Score, Paper_F1), names_to = "Modelo", values_to = "F1") %>%
  mutate(Modelo = recode(Modelo, "F1_Score" = "Nosso Ensemble", "Paper_F1" = "Artigo Base"))

p_comp <- ggplot(plot_data_f1, aes(x = reorder(Drug, F1), y = F1, fill = Modelo)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.8), width = 0.7) +
  coord_flip() +
  scale_fill_manual(values = c("Nosso Ensemble" = "#2196F3", "Artigo Base" = "#FF9800")) +
  labs(title = "Comparação de F1-Score por Substância", subtitle = "Ensemble vs Artigo Original", x = "Substância", y = "F1-Score (%)") +
  theme_minimal(base_size = 12) + theme(legend.position = "bottom")
ggsave("Grafico3_Comparacao_F1.png", plot = p_comp, width = 10, height = 7, dpi = 300, bg="white")

cat("\nArquivos Gerados com Sucesso:\n")
cat("- Tabela_Resultados_Drogas.csv\n- Grafico1_Curvas_ROC.png\n- Grafico2_Importancia_Variaveis.png\n- Grafico3_Comparacao_F1.png\n")