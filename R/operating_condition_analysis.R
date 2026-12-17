# Compare out-of-fold prediction errors across operating conditions.

#### 1. Load libraries ####
library(readxl)
library(dplyr)
library(jsonlite)
library(ggplot2)


#### 2. Load datasets ####
data_combined <- read_excel("Data/combined_dataset_final.xlsx", na = c("", "NA"), guess_max = Inf)
data_p1 <- read_excel("Data/acta_fusion_d1_final.xlsx",   na = c("", "NA"))
data_p2 <- read_excel("Data/acta_fusion_d2_final.xlsx")


#### 3. Prepare operating-condition metadata ####

operating_metadata <- bind_rows(
  data_p1 %>%
    filter(Is_Control != 1) %>%
    transmute(
      Dataset = "D1",
      Recording,
      Operating_Condition
    ),

  data_p2 %>%
    filter(Is_Control != 1) %>%
    transmute(
      Dataset = "D2",
      Recording,
      Operating_Condition = `Operating Condition`
    )
) %>%
  distinct()

# Check for missing recording names or condition labels
stopifnot(
  !anyNA(operating_metadata$Recording),
  !anyNA(operating_metadata$Operating_Condition)
)

# Each recording must have exactly one operating-condition label
condition_conflicts <- operating_metadata %>%
  count(Dataset, Recording) %>%
  filter(n > 1)

stopifnot(nrow(condition_conflicts) == 0)

# Count stimulus filenames within each operating condition
operating_metadata %>%
  count(Dataset, Operating_Condition, name = "stimuli") %>%
  print(n = Inf)


#### 4. Attach operating conditions to combined data ####

data_operating <- data_combined %>%
  left_join(
    operating_metadata,
    by = c("Dataset", "Recording")
  )

# Verify that no rows were added or lost and every condition matched
stopifnot(
  nrow(data_operating) == nrow(data_combined),
  !anyNA(data_operating$Operating_Condition)
)

# Check response, participant, and stimulus counts
data_operating %>%
  group_by(Dataset, Operating_Condition) %>%
  summarise(
    responses = n(),
    participants = n_distinct(Universal_ID),
    stimuli = n_distinct(Recording),
    .groups = "drop"
  ) %>%
  print(n = Inf)


#### 5. Load saved neural-model predictions ####

results_root <- Sys.getenv("ASHP_NEURAL_RESULTS_PREFIX",
                           unset = "Results/Combined_D1_D2_EffAT_v4_mixup")
metrics_dir <- file.path(paste0(results_root, "_ALL_DEMOG_SITE"), "metrics")

pred_tabular <- fromJSON(
  file.path(metrics_dir, "tabular_only_combined_results.json")
)$predictions

pred_hybrid <- fromJSON(
  file.path(metrics_dir, "hybrid_concat_combined_results.json")
)$predictions

# Check prediction counts and agreement between saved target sequences
stopifnot(
  length(pred_tabular$preds) == nrow(data_operating),
  length(pred_hybrid$preds) == nrow(data_operating),
  identical(pred_tabular$targets, pred_hybrid$targets),
  identical(pred_tabular$datasets, pred_hybrid$datasets),
  all(is.finite(pred_tabular$preds)),
  all(is.finite(pred_hybrid$preds))
)

c(
  tabular_predictions = length(pred_tabular$preds),
  hybrid_predictions = length(pred_hybrid$preds)
)


#### 6. Align responses with saved predictions ####

fold_lookup <- read.csv(
  "Data/neural_cv_folds.csv",
  colClasses = c("character", "character", "integer")
)

# Each participant must have one fold assignment
stopifnot(
  !anyDuplicated(fold_lookup[c("Dataset", "Universal_ID")]),
  !anyNA(fold_lookup$Fold),
  all(fold_lookup$Fold %in% 1:5)
)

# Record workbook order, attach folds, then reproduce prediction order
data_prediction_order <- data_operating %>%
  mutate(Row_ID = row_number()) %>%
  select(-any_of("Fold")) %>%
  left_join(
    fold_lookup,
    by = c("Dataset", "Universal_ID")
  ) %>%
  arrange(Fold, Row_ID)

# Verify row counts, fold coverage, targets, and dataset sequence
stopifnot(
  nrow(data_prediction_order) == nrow(data_operating),
  !anyNA(data_prediction_order$Fold),
  !anyNA(data_prediction_order$Annoyance),
  all(abs(
    data_prediction_order$Annoyance - pred_tabular$targets
  ) < 1e-6),
  identical(
    as.character(data_prediction_order$Dataset),
    pred_tabular$datasets
  )
)

# Attach predictions only after alignment checks pass
data_predictions <- data_prediction_order %>%
  mutate(
    Pred_Tabular = pred_tabular$preds,
    Pred_Hybrid = pred_hybrid$preds
  )

message(
  "Alignment verified: ",
  nrow(data_predictions),
  " responses with paired model predictions."
)


#### 7. Compare performance by operating condition ####

condition_performance <- data_predictions %>%
  group_by(Dataset, Operating_Condition) %>%
  summarise(
    responses = n(),
    participants = n_distinct(Universal_ID),
    stimuli = n_distinct(Recording),

    RMSE_Tabular = sqrt(mean((Annoyance - Pred_Tabular)^2)),
    RMSE_Hybrid = sqrt(mean((Annoyance - Pred_Hybrid)^2)),

    MAE_Tabular = mean(abs(Annoyance - Pred_Tabular)),
    MAE_Hybrid = mean(abs(Annoyance - Pred_Hybrid)),

    .groups = "drop"
  ) %>%
  mutate(
    RMSE_reduction = RMSE_Tabular - RMSE_Hybrid,
    MAE_reduction = MAE_Tabular - MAE_Hybrid
  ) %>%
  arrange(Dataset, Operating_Condition)

print(condition_performance, n = Inf, width = Inf)


#### 8. Examine MAE differences for individual stimuli ####

stimulus_performance <- data_predictions %>%
  group_by(Dataset, Operating_Condition, Recording) %>%
  summarise(
    responses = n(),
    MAE_Tabular = mean(abs(Annoyance - Pred_Tabular)),
    MAE_Hybrid = mean(abs(Annoyance - Pred_Hybrid)),
    .groups = "drop"
  ) %>%
  mutate(
    MAE_reduction = MAE_Tabular - MAE_Hybrid
  )

# Summarise how consistently Hybrid Concat lowers stimulus-level MAE
condition_consistency <- stimulus_performance %>%
  group_by(Dataset, Operating_Condition) %>%
  summarise(
    stimuli = n(),
    lower_MAE = sum(MAE_reduction > 0),
    higher_MAE = sum(MAE_reduction < 0),
    equal_MAE = sum(MAE_reduction == 0),
    median_MAE_reduction = median(MAE_reduction),
    .groups = "drop"
  )

print(condition_consistency, n = Inf, width = Inf)


#### 9. Check consistency across participant folds ####

condition_fold_performance <- data_predictions %>%
  group_by(Dataset, Operating_Condition, Fold) %>%
  summarise(
    responses = n(),

    MAE_Tabular = mean(abs(Annoyance - Pred_Tabular)),
    MAE_Hybrid = mean(abs(Annoyance - Pred_Hybrid)),

    RMSE_Tabular = sqrt(mean((Annoyance - Pred_Tabular)^2)),
    RMSE_Hybrid = sqrt(mean((Annoyance - Pred_Hybrid)^2)),

    .groups = "drop"
  ) %>%
  mutate(
    MAE_reduction = MAE_Tabular - MAE_Hybrid,
    RMSE_reduction = RMSE_Tabular - RMSE_Hybrid
  )

condition_fold_consistency <- condition_fold_performance %>%
  group_by(Dataset, Operating_Condition) %>%
  summarise(
    folds = n(),
    folds_lower_MAE = sum(MAE_reduction > 0),
    folds_lower_RMSE = sum(RMSE_reduction > 0),
    min_MAE_reduction = min(MAE_reduction),
    max_MAE_reduction = max(MAE_reduction),
    .groups = "drop"
  )

print(condition_fold_consistency, n = Inf, width = Inf)


#### 10. Save analysis results ####

output_dir <- "Results/revision/R2_2"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

condition_summary <- condition_performance %>%
  left_join(
    condition_consistency %>% select(-stimuli),
    by = c("Dataset", "Operating_Condition")
  ) %>%
  left_join(
    condition_fold_consistency,
    by = c("Dataset", "Operating_Condition")
  )

write.csv(
  condition_summary,
  file.path(output_dir, "condition_summary.csv"),
  row.names = FALSE
)

write.csv(
  stimulus_performance,
  file.path(output_dir, "stimulus_performance.csv"),
  row.names = FALSE
)

write.csv(
  condition_fold_performance,
  file.path(output_dir, "condition_fold_performance.csv"),
  row.names = FALSE
)


#### 11. Plot MAE and RMSE reductions by operating condition ####

plot_data <- bind_rows(
  condition_performance %>%
    transmute(
      Dataset, Operating_Condition,
      Metric = "MAE",
      Reduction = MAE_reduction
    ),
  condition_performance %>%
    transmute(
      Dataset, Operating_Condition,
      Metric = "RMSE",
      Reduction = RMSE_reduction
    )
) %>%
  mutate(
    Operating_Condition = factor(
      Operating_Condition,
      levels = rev(unique(condition_performance$Operating_Condition))
    )
  )

condition_plot <- ggplot(
  plot_data,
  aes(
    x = Reduction,
    y = Operating_Condition,
    colour = Metric,
    shape = Metric
  )
) +
  geom_vline(
    xintercept = 0,
    linetype = "dashed",
    colour = "grey50"
  ) +
  geom_point(size = 3) +
  scale_colour_manual(
    values = c("MAE" = "#2166AC", "RMSE" = "#D95F02")
  ) +
  scale_shape_manual(
    values = c("MAE" = 16, "RMSE" = 17)
  ) +
  facet_grid(
    Dataset ~ .,
    scales = "free_y",
    space = "free_y"
  ) +
  labs(
    x = "Error reduction (Tabular-Only - Hybrid Concat), annoyance units",
    y = NULL,
    caption = paste(
      "Positive values favour Hybrid Concat.",
      "Errors calculated from pooled held-out responses."
    )
  ) +
  theme_bw(base_size = 11) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank(),
    plot.caption = element_text(hjust = 0)
  )

print(condition_plot)

ggsave(
  file.path(output_dir, "condition_error_reduction.png"),
  plot = condition_plot,
  width = 8, height = 6, dpi = 300
)

ggsave(
  file.path(output_dir, "condition_error_reduction.pdf"),
  plot = condition_plot,
  width = 8, height = 6
)
