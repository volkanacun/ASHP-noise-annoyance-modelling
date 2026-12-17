# Participant-grouped linear mixed-effects benchmark for the manuscript.


#### 1. Load libraries ####
library(readxl)
library(dplyr)
library(lme4)

#### 2. Load datasets ####
data_combined <- read_excel("Data/combined_dataset_final.xlsx", na = c("", "NA"), guess_max = Inf)


#### 3. Check combined dataset ####

data_combined %>%
  group_by(Dataset) %>%
  summarise(
    responses = n(),
    participants = n_distinct(Universal_ID),
    missing_arousal = sum(is.na(Arousal)),
    missing_valence = sum(is.na(Valence)),
    availability_mismatches = sum(
      is.na(Arousal) != is.na(Valence)
    ),
    .groups = "drop"
  )

#### 4. Create emotional availability indicators ####

data_lmm <- data_combined %>%
  mutate(
    Arousal_available = as.integer(!is.na(Arousal)),
    Valence_available = as.integer(!is.na(Valence))
  )

data_lmm %>%
  count(Dataset, Arousal_available, Valence_available)

#### 5. Prepare the variables to include in the LMM ####
# Predictors shared across D1 and D2
common_predictors <- c(
  "PA", "Ambient_Background_Level",
  "Age", "noiseq", "noise_problems",
  "Area_suburban", "Area_urban",
  "Dwelling_detached", "Dwelling_other",
  "Dwelling_semi-detached", "Dwelling_terraced",
  "Site_CETIM", "Site_HEAD", "Site_IBP",
  "Site_ISF", "Site_PEUTZ", "Site_PolyMi",
  "Site_RISE", "Site_RWTH", "Site_UniCampania"
)

# Check missing values in the outcome and shared predictors
colSums(is.na(data_lmm[c("Annoyance", common_predictors)]))

#### 6. Check participant grouping ####

# Check for missing participant IDs
sum(is.na(data_lmm$Universal_ID))

# Check how many datasets each participant ID belongs to
data_lmm %>%
  group_by(Universal_ID) %>%
  summarise(
    n_datasets = n_distinct(Dataset),
    .groups = "drop"
  ) %>%
  count(n_datasets, name = "participants")

#### 7. Attach neural-model validation folds ####
# Match the five-fold cross-validation used in the neural models.

fold_lookup <- read.csv(
  "Data/neural_cv_folds.csv",
  colClasses = c("character", "character", "integer")
)

data_lmm <- data_lmm %>%
  select(-any_of("Fold")) %>%
  left_join(
    fold_lookup,
    by = c("Dataset", "Universal_ID")
  )

# Confirm every row received a fold and none were added
stopifnot(
  !anyNA(data_lmm$Fold),
  nrow(data_lmm) == nrow(data_combined)
)

# Check response and participant counts
data_lmm %>%
  group_by(Fold, Dataset) %>%
  summarise(
    responses = n(),
    participants = n_distinct(Universal_ID),
    .groups = "drop"
  )


#### 8. Split training and validation data: fold 1 ####

validation_fold <- 1

train_data <- data_lmm %>%
  filter(Fold != validation_fold)

validation_data <- data_lmm %>%
  filter(Fold == validation_fold)

# Confirm no participant appears in both sets
stopifnot(
  length(intersect(
    train_data$Universal_ID,
    validation_data$Universal_ID
  )) == 0
)

# Check sample sizes
c(
  training_rows = nrow(train_data),
  validation_rows = nrow(validation_data),
  training_participants = n_distinct(train_data$Universal_ID),
  validation_participants = n_distinct(validation_data$Universal_ID)
)

#### 9. Calculate training scaling parameters ####

continuous_predictors <- c(
  "PA", "Ambient_Background_Level", "Age", "noiseq",
  "Arousal", "Valence"
)

training_means <- vapply(
  train_data[continuous_predictors],
  mean, numeric(1), na.rm = TRUE
)

training_sds <- vapply(
  train_data[continuous_predictors],
  function(x) {
    x <- x[!is.na(x)]
    sqrt(mean((x - mean(x))^2))
  },
  numeric(1)
)

# Check that all scaling parameters are usable
stopifnot(
  all(is.finite(training_means)),
  all(is.finite(training_sds)),
  all(training_sds > 0)
)

data.frame(
  predictor = continuous_predictors,
  training_mean = unname(training_means),
  training_sd = unname(training_sds)
)


#### 10. Scale predictors and encode missing emotions ####

train_scaled <- train_data
validation_scaled <- validation_data

# Apply training means and SDs to both sets
for (predictor in continuous_predictors) {
  train_scaled[[predictor]] <-
    (train_data[[predictor]] - training_means[predictor]) /
    training_sds[predictor]

  validation_scaled[[predictor]] <-
    (validation_data[[predictor]] - training_means[predictor]) /
    training_sds[predictor]
}

# Replace missing emotions with zero AFTER scaling
for (predictor in c("Arousal", "Valence")) {
  train_scaled[[predictor]][
    is.na(train_scaled[[predictor]])
  ] <- 0

  validation_scaled[[predictor]][
    is.na(validation_scaled[[predictor]])
  ] <- 0
}

# Confirm no missing values remain in these predictors
c(
  training_missing = sum(is.na(train_scaled[continuous_predictors])),
  validation_missing = sum(is.na(validation_scaled[continuous_predictors]))
)

#### 11. Define the LMM structure ####

fixed_predictors <- c(
  common_predictors,
  "Arousal", "Valence",
  "Arousal_available", "Valence_available"
)

# Identify stimuli uniquely across datasets
train_scaled <- train_scaled %>%
  mutate(Stimulus_ID = paste(Dataset, Recording, sep = "::"))

validation_scaled <- validation_scaled %>%
  mutate(Stimulus_ID = paste(Dataset, Recording, sep = "::"))

# Build the model formula
lmm_formula <- as.formula(
  paste(
    "Annoyance ~",
    paste(sprintf("`%s`", fixed_predictors), collapse = " + "),
    "+ (1 | Universal_ID) + (1 | Stimulus_ID)"
  )
)

lmm_formula

#### 12. Fit the LMM: fold 1 ####

lmm_fold1 <- lmer(
  formula = lmm_formula,
  data = train_scaled,
  REML = TRUE,
  na.action = na.fail
)

summary(lmm_fold1)

#### 13. Check model fitting diagnostics ####

list(
  optimizer_code = lmm_fold1@optinfo$conv$opt,
  convergence_messages = lmm_fold1@optinfo$conv$lme4$messages,
  singular_fit = isSingular(lmm_fold1)
)


#### 14. Predict validation annoyance: fold 1 ####

# Primary: predictions using fixed effects only
validation_scaled$pred_lmm_fixed <- predict(
  lmm_fold1,
  newdata = validation_scaled,
  re.form = NA
)

# Additional check: include training-estimated stimulus effects
validation_scaled$pred_lmm_stimulus <- predict(
  lmm_fold1,
  newdata = validation_scaled,
  re.form = ~(1 | Stimulus_ID),
  allow.new.levels = TRUE
)

# Check prediction completeness
c(
  missing_fixed_predictions =
    sum(is.na(validation_scaled$pred_lmm_fixed)),
  missing_stimulus_predictions =
    sum(is.na(validation_scaled$pred_lmm_stimulus))
)


#### 15. Calculate validation performance: fold 1 ####

prediction_metrics <- function(observed, predicted) {
  data.frame(
    R2 = 1 - sum((observed - predicted)^2) /
      sum((observed - mean(observed))^2),
    RMSE = sqrt(mean((observed - predicted)^2))
  )
}

fold1_metrics <- bind_rows(
  fixed_only = prediction_metrics(
    validation_scaled$Annoyance,
    validation_scaled$pred_lmm_fixed
  ),
  known_stimulus = prediction_metrics(
    validation_scaled$Annoyance,
    validation_scaled$pred_lmm_stimulus
  ),
  .id = "prediction_type"
)

fold1_metrics


#### 16. Check validation performance by dataset: fold 1 ####

fold1_by_dataset <- validation_scaled %>%
  group_by(Dataset) %>%
  group_modify(~ bind_rows(
    fixed_only = prediction_metrics(
      .x$Annoyance,
      .x$pred_lmm_fixed
    ),
    known_stimulus = prediction_metrics(
      .x$Annoyance,
      .x$pred_lmm_stimulus
    ),
    .id = "prediction_type"
  )) %>%
  ungroup()

fold1_by_dataset

#### 17. Create a reusable predictor-preparation function ####
# help me reuse the same preparation instructions across all five folds, supplying each fold’s own training means and SDs.
prepare_predictors <- function(data, means, sds) {

  for (predictor in continuous_predictors) {
    data[[predictor]] <-
      (data[[predictor]] - means[predictor]) / sds[predictor]
  }

  for (predictor in c("Arousal", "Valence")) {
    data[[predictor]][is.na(data[[predictor]])] <- 0
  }

  data$Stimulus_ID <- paste(
    data$Dataset, data$Recording, sep = "::"
  )

  data
}

# Check that this reproduces our manual preparation
validation_check <- prepare_predictors(
  validation_data,
  training_means,
  training_sds
)


#### 18. Prepare data for all five folds ####

fold_data <- vector("list", 5)

for (fold in 1:5) {

  train_fold <- data_lmm %>%
    filter(Fold != fold)

  validation_fold_data <- data_lmm %>%
    filter(Fold == fold)

  fold_means <- vapply(
    train_fold[continuous_predictors],
    mean, numeric(1), na.rm = TRUE
  )

  fold_sds <- vapply(
    train_fold[continuous_predictors],
    function(x) {
      x <- x[!is.na(x)]
      sqrt(mean((x - mean(x))^2))
    },
    numeric(1)
  )

  stopifnot(
    all(is.finite(fold_means)),
    all(is.finite(fold_sds)),
    all(fold_sds > 0)
  )

  fold_data[[fold]] <- list(
    train = prepare_predictors(train_fold, fold_means, fold_sds),
    validation = prepare_predictors(
      validation_fold_data, fold_means, fold_sds
    ),
    means = fold_means,
    sds = fold_sds
  )
}

# Check validation sample sizes
vapply(fold_data, function(x) nrow(x$validation), integer(1))

all.equal(
  validation_check[fixed_predictors],
  validation_scaled[fixed_predictors]
)


#### 19. Fit LMMs across all five folds ####

lmm_models <- vector("list", 5)
lmm_models[[1]] <- lmm_fold1

for (fold in 2:5) {
  message("Fitting fold ", fold)

  lmm_models[[fold]] <- lmer(
    formula = lmm_formula,
    data = fold_data[[fold]]$train,
    REML = TRUE,
    na.action = na.fail
  )
}

# Collect fitting diagnostics
fit_diagnostics <- bind_rows(
  lapply(1:5, function(fold) {
    model <- lmm_models[[fold]]

    data.frame(
      Fold = fold,
      observations = nobs(model),
      optimizer_code = model@optinfo$conv$opt,
      singular_fit = isSingular(model),
      dropped_coefficients = length(
        attr(getME(model, "X"), "col.dropped")
      ),
      convergence_messages = paste(
        model@optinfo$conv$lme4$messages,
        collapse = "; "
      )
    )
  })
)

fit_diagnostics

#### 20. Collect held-out predictions across all folds ####

fold_predictions <- vector("list", 5)

for (fold in 1:5) {

  validation <- fold_data[[fold]]$validation

  validation$pred_lmm_fixed <- predict(
    lmm_models[[fold]],
    newdata = validation,
    re.form = NA
  )

  validation$pred_lmm_stimulus <- predict(
    lmm_models[[fold]],
    newdata = validation,
    re.form = ~(1 | Stimulus_ID),
    allow.new.levels = TRUE
  )

  fold_predictions[[fold]] <- validation %>%
    select(
      Fold, Dataset, Universal_ID, Stimulus_ID, Annoyance,
      pred_lmm_fixed, pred_lmm_stimulus
    )
}

oof_predictions <- bind_rows(fold_predictions)

# Check completeness
c(
  predicted_rows = nrow(oof_predictions),
  invalid_fixed = sum(!is.finite(oof_predictions$pred_lmm_fixed)),
  invalid_stimulus = sum(!is.finite(oof_predictions$pred_lmm_stimulus))
)



#### 21. Summarise five-fold validation performance ####

fold_metrics <- oof_predictions %>%
  group_by(Fold) %>%
  group_modify(~ bind_rows(
    fixed_only = prediction_metrics(
      .x$Annoyance, .x$pred_lmm_fixed
    ),
    known_stimulus = prediction_metrics(
      .x$Annoyance, .x$pred_lmm_stimulus
    ),
    .id = "prediction_type"
  )) %>%
  ungroup()

fold_metrics

cv_summary <- fold_metrics %>%
  group_by(prediction_type) %>%
  summarise(
    mean_R2 = mean(R2),
    sd_R2 = sqrt(mean((R2 - mean(R2))^2)),
    mean_RMSE = mean(RMSE),
    sd_RMSE = sqrt(mean((RMSE - mean(RMSE))^2)),
    .groups = "drop"
  )

cv_summary


#### 22. Summarise held-out performance by dataset ####

dataset_metrics <- oof_predictions %>%
  group_by(Dataset) %>%
  group_modify(~ bind_rows(
    fixed_only = prediction_metrics(
      .x$Annoyance, .x$pred_lmm_fixed
    ),
    known_stimulus = prediction_metrics(
      .x$Annoyance, .x$pred_lmm_stimulus
    ),
    .id = "prediction_type"
  )) %>%
  ungroup()

dataset_metrics

#### 23. Save benchmark results ####

lmm_output_dir <- "Results/LMM_benchmark"

dir.create(
  lmm_output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

results_to_save <- list(
  fold_metrics = fold_metrics,
  cv_summary = cv_summary,
  dataset_metrics = dataset_metrics,
  fit_diagnostics = fit_diagnostics,
  oof_predictions = oof_predictions
)

for (result_name in names(results_to_save)) {
  write.csv(
    results_to_save[[result_name]],
    file.path(lmm_output_dir, paste0(result_name, ".csv")),
    row.names = FALSE
  )
}

saveRDS(
  lmm_models,
  file.path(lmm_output_dir, "lmm_models.rds")
)

saveRDS(
  lapply(fold_data, function(x) list(means = x$means, sds = x$sds)),
  file.path(lmm_output_dir, "fold_scaling_parameters.rds")
)

list.files(lmm_output_dir)
