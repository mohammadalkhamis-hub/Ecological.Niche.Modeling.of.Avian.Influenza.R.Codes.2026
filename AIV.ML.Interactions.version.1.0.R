# =============================================================================
# AIV – RF & XGB INTERACTIONS (hstats-style)
#   - H-stat bar charts (overall, per-feature, pairwise)
#   - Pairwise H-statistics plots
#   - Stratified PDP
#   - 2D PDP (heatmap + line)
#   - Centered ICE with colors
#   - Raw + normalized H² for top interaction pairs
# =============================================================================

rm(list = ls())

# ---- 0) Environment & threading ---------------------------------------------
nc <- max(1L, parallel::detectCores(logical = TRUE))
Sys.setenv(
  OMP_NUM_THREADS        = nc,
  MKL_NUM_THREADS        = nc,
  OPENBLAS_NUM_THREADS   = nc,
  VECLIB_MAXIMUM_THREADS = nc,
  NUMEXPR_NUM_THREADS    = nc
)

suppressPackageStartupMessages({
  library(tidyverse)
  library(magrittr)
  library(caret)
  library(ranger)
  library(xgboost)
  library(Boruta)
  library(raster)
  library(parallel)
  library(doParallel)
  library(Matrix)
  library(hstats)   # hstats(), partial_dep(), ice(), h2_pairwise()
})

doParallel::registerDoParallel(cores = nc)
set.seed(42)

# ---- 1) Paths ----------------------------------------------------------------
root_dir <- "/Users/malkhamis/Desktop/OneDrive2/AI_ENM"
f <- function(...) file.path(root_dir, ...)
dir.create(f("interactions"), showWarnings = FALSE, recursive = TRUE)

# ---- 2) Presence data --------------------------------------------------------
# Assumes wild.csv has columns: long, lat, ...
aiv_df <- readr::read_csv(f("wild.csv"), show_col_types = FALSE) %>%
  dplyr::distinct()
stopifnot(all(c("long", "lat") %in% names(aiv_df)))

coords <- aiv_df[, c("long", "lat")]

# ---- 3) Study grid & extent --------------------------------------------------
e <- raster::extent(-24.68365, 170.5431, -40.00, 74.91817)
param <- raster::raster(nrow = 1440, ncol = 2400, ext = e)
raster::crs(param) <- "+proj=longlat +datum=WGS84"

# ---- 4) Raster catalog -------------------------------------------------------
rasters_list <- c(
  "Bioclime/wc2.1_2.5m_bio_1.tif","Bioclime/wc2.1_2.5m_bio_2.tif",
  "Bioclime/wc2.1_2.5m_bio_3.tif","Bioclime/wc2.1_2.5m_bio_4.tif",
  "Bioclime/wc2.1_2.5m_bio_5.tif","Bioclime/wc2.1_2.5m_bio_6.tif",
  "Bioclime/wc2.1_2.5m_bio_7.tif","Bioclime/wc2.1_2.5m_bio_10.tif",
  "Bioclime/wc2.1_2.5m_bio_11.tif","Bioclime/wc2.1_2.5m_bio_12.tif",
  "Bioclime/wc2.1_2.5m_bio_13.tif","Bioclime/wc2.1_2.5m_bio_14.tif",
  "Bioclime/wc2.1_2.5m_bio_15.tif","Bioclime/wc2.1_2.5m_bio_16.tif",
  "Bioclime/wc2.1_2.5m_bio_17.tif",
  "ndvifinal.tif",
  "Water bodies/glc_shv10_11.Tif",
  "Duck/5_Dk_2015_Da.tif",
  "Crop land/glc_shv10_02.Tif",
  "Chicken/5_Ch_2015_Da.tif",
  "Artificial surfaces/glc_shv10_01.Tif",
  "wc2.1_5m_elev.tif",
  "R5.tif",
  "WorldTerrestrialEcosystems/WorldEcosystem.tif",
  "Wind.Speed/meanwind.tif",
  "Population_Density/mean_pop_2020_2000.tiff",
  "Birds_SR_2025/Birds_SR_2025.tif"
)

raster_names <- c(
  "Annual Mean Temperature","Mean Diurnal Range","Isothermality",
  "Temperature Seasonality","Max Temp Warmest Month",
  "Min Temp Coldest Month","Temperature Annual Range",
  "Mean Temp Warmest Quarter","Mean Temp Coldest Quarter",
  "Annual Precipitation","Precip Wettest Month","Precip Driest Month",
  "Precip Seasonality","Precip Wettest Quarter","Precip Driest Quarter",
  "NDVI","Water Bodies","Duck Density","Cropland","Chicken Density",
  "Artificial Surfaces","Elevation","RAMSAR","World Terrestrial Ecosystems",
  "WindSpeed","Population Density","Bird Species Richness"
)
stopifnot(length(rasters_list) == length(raster_names))

categorical_idx <- which(raster_names %in% c(
  "Water Bodies","Cropland","Artificial Surfaces","RAMSAR","World Terrestrial Ecosystems"
))
is_categorical <- rep(FALSE, length(rasters_list))
is_categorical[categorical_idx] <- TRUE

norm_names <- function(x) gsub("_", ".", make.names(x), fixed = TRUE)

# ---- 5) Raster helpers -------------------------------------------------------
ensure_lonlat <- function(r) {
  if (is.na(raster::crs(r))) {
    raster::crs(r) <- "+proj=longlat +datum=WGS84"
  }
  r
}

prepare_raster <- function(path, fact = 4, categorical = FALSE) {
  full <- f(path)
  if (!file.exists(full)) stop(sprintf("File not found: %s", full))
  r <- raster::raster(full) %>% ensure_lonlat()
  if (as.character(raster::crs(r)) != as.character(raster::crs(param))) {
    r <- raster::projectRaster(
      r, crs = raster::crs(param),
      method = if (categorical) "ngb" else "bilinear"
    )
  }
  r <- raster::crop(r, e)
  if (ncol(r) >= 8 && nrow(r) >= 8) {
    agg_fun <- if (categorical) raster::modal else max
    r <- raster::aggregate(r, fact = fact, fun = agg_fun, na.rm = TRUE)
  }
  raster::resample(r, param, method = if (categorical) "ngb" else "bilinear")
}

build_stack <- function(paths, names_vec, cats) {
  layers <- vector("list", length(paths))
  for (i in seq_along(paths)) {
    layers[[i]] <- tryCatch(
      prepare_raster(paths[i], fact = 4, categorical = cats[i]),
      error = function(e) {
        message(sprintf("⚠️ Skipping %s: %s", names_vec[i], e$message))
        NULL
      }
    )
  }
  keep <- which(!vapply(layers, is.null, logical(1)))
  if (!length(keep)) stop("No rasters prepared.")
  s <- raster::stack(layers[keep])
  names(s) <- norm_names(names_vec[keep])
  s
}

# ---- 6) Build predictors -----------------------------------------------------
predictors <- build_stack(rasters_list, raster_names, is_categorical)

# ---- 7) Learning data: presence + background ---------------------------------
presence_data <- raster::extract(predictors, coords) %>%
  as.data.frame()
presence_data[is.na(presence_data)] <- 0
presence_data$Class <- 1L

set.seed(1234)
bg_n <- 186360
bg <- data.frame(raster::sampleRandom(predictors, bg_n, na.rm = TRUE))
bg$Class <- 0L

data_all <- dplyr::bind_rows(presence_data, bg) %>%
  dplyr::filter(stats::complete.cases(.)) %>%
  dplyr::mutate(
    Class = factor(Class, levels = c(0, 1),
                   labels = c("Negative", "Positive"))
  ) %>%
  tibble::as_tibble()

# ---- 8) Correlation filtering (no plot) --------------------------------------
num_df  <- dplyr::select(data_all, dplyr::where(is.numeric))
cor_mat <- stats::cor(num_df, use = "pairwise.complete.obs", method = "spearman")
hc_idx  <- caret::findCorrelation(cor_mat, cutoff = 0.7, verbose = FALSE)
reduced_df <- if (length(hc_idx)) num_df[, -hc_idx, drop = FALSE] else num_df

data_filtered <- dplyr::bind_cols(
  Class = data_all$Class,
  tibble::as_tibble(reduced_df)
)

# ---- 9) Boruta feature selection ---------------------------------------------
X_df <- dplyr::select(data_filtered, -Class) %>% as.data.frame()
Y_vec <- data_filtered$Class

set.seed(124)
boruta_result <- Boruta::Boruta(X_df, Y_vec, doTrace = 0, maxRuns = 200)

final_vars <- tryCatch(
  Boruta::getSelectedAttributes(boruta_result, withTentative = FALSE),
  error = function(e) character(0)
)
if (!length(final_vars)) {
  warning("Boruta had no confirmed features; using correlation-filtered set.")
  final_vars <- colnames(reduced_df)
}
final_vars <- intersect(final_vars, colnames(data_filtered))

data_boruta <- dplyr::select(data_filtered, Class, dplyr::all_of(final_vars))

# ---- 10) Train/Test split ----------------------------------------------------
set.seed(123)
inTrain    <- caret::createDataPartition(data_boruta$Class, p = 0.7, list = FALSE)
base_train <- data_boruta[inTrain, ]
base_test  <- data_boruta[-inTrain, ]

train_rf  <- base_train
train_xgb <- base_train

# Predictors only matrices for hstats/PD/ICE
X_train_rf  <- as.data.frame(train_rf[,  setdiff(colnames(train_rf),  "Class"), drop = FALSE])
X_train_xgb <- as.data.frame(train_xgb[, setdiff(colnames(train_xgb), "Class"), drop = FALSE])

# ---- 11) CV control ----------------------------------------------------------
ctrl_roc <- caret::trainControl(
  method           = "repeatedcv",
  number           = 10,
  repeats          = 5,
  savePredictions  = "final",
  classProbs       = TRUE,
  summaryFunction  = caret::twoClassSummary,
  allowParallel    = TRUE
)

# ---- 12a) Random Forest (caret::ranger) -------------------------------------
set.seed(456)
rf_grid <- expand.grid(
  mtry          = pmax(1, round(seq(3, sqrt(ncol(train_rf) - 1) * 1.5, length.out = 4))),
  splitrule     = "gini",
  min.node.size = 5
)

rf_model <- caret::train(
  Class ~ ., data = train_rf, method = "ranger",
  trControl  = ctrl_roc,
  tuneGrid   = rf_grid,
  metric     = "ROC",
  importance = "impurity",
  num.threads = nc,
  keep.inbag = FALSE,
  respect.unordered.factors = "order"
)

# ---- 12b) XGBoost (caret::xgbTree) ------------------------------------------
xgb_grid <- expand.grid(
  nrounds          = c(200, 400),
  max_depth        = c(4, 6),
  eta              = 0.1,
  gamma            = 0,
  colsample_bytree = c(0.6, 0.8),
  min_child_weight = 1,
  subsample        = 0.8
)

set.seed(789)
xgb_model <- caret::train(
  Class ~ ., data = train_xgb, method = "xgbTree",
  trControl = ctrl_roc,
  tuneGrid  = xgb_grid,
  metric    = "ROC",
  nthread   = nc
)

# =============================================================================
# 13) H-statistics via hstats (RF & XGB)
#     -> Bar charts, pairwise interactions
# =============================================================================

# Fast settings for hstats
fast_mode     <- TRUE
max_rows_h    <- 4000L     # background rows for hstats
hstats_n_max  <- 1500L     # internal sample within hstats()
hstats_approx <- TRUE

# Generic prediction functions: P(Positive)
pred_fun_rf <- function(object, X, ...) {
  X_df  <- as.data.frame(X)
  probs <- predict(object, newdata = X_df, type = "prob")
  as.numeric(probs[, "Positive"])
}
pred_fun_xgb <- function(object, X, ...) {
  X_df  <- as.data.frame(X)
  probs <- predict(object, newdata = X_df, type = "prob")
  as.numeric(probs[, "Positive"])
}

# Generic helper: run hstats + produce global H plots
run_hstats_and_plots <- function(model, X_train, tag, pred_fun) {
  message(sprintf("\n=== H-statistics for %s ===", tag))
  
  X_full <- as.data.frame(X_train)
  if (fast_mode) {
    set.seed(782)
    n_keep <- min(max_rows_h, nrow(X_full))
    idx    <- sample(seq_len(nrow(X_full)), n_keep)
    X_h    <- X_full[idx, , drop = FALSE]
  } else {
    X_h    <- X_full
  }
  
  set.seed(782)
  hs <- hstats::hstats(
    object   = model,
    X        = X_h,
    pred_fun = pred_fun,
    n_max    = min(hstats_n_max, nrow(X_h)),
    approx   = hstats_approx,
    verbose  = TRUE
  )
  
  # Global H-stat bar charts
  p_norm <- plot(hs)
  ggplot2::ggsave(
    filename = f(sprintf("interactions/%s_Hstats_normalized.png", tag)),
    plot     = p_norm,
    width    = 8, height = 6, dpi = 300
  )
  
  p_raw <- plot(hs, squared = FALSE, normalize = FALSE, facet_scale = "free_y")
  ggplot2::ggsave(
    filename = f(sprintf("interactions/%s_Hstats_raw.png", tag)),
    plot     = p_raw,
    width    = 8, height = 6, dpi = 300
  )
  
  # Pairwise H-statistics (normalized & absolute)
  h2_rel <- hstats::h2_pairwise(hs)  # normalized, squared
  p_rel  <- plot(h2_rel)
  ggplot2::ggsave(
    filename = f(sprintf("interactions/%s_H2_pairwise_relative.png", tag)),
    plot     = p_rel,
    width    = 8, height = 6, dpi = 300
  )
  
  h2_abs <- hstats::h2_pairwise(hs, normalize = FALSE, squared = FALSE)
  p_abs  <- plot(h2_abs)
  ggplot2::ggsave(
    filename = f(sprintf("interactions/%s_H2_pairwise_absolute.png", tag)),
    plot     = p_abs,
    width    = 8, height = 6, dpi = 300
  )
  
  list(hs = hs)
}

hs_rf_res  <- run_hstats_and_plots(rf_model,  X_train_rf,  tag = "RF",  pred_fun = pred_fun_rf)
hs_xgb_res <- run_hstats_and_plots(xgb_model, X_train_xgb, tag = "XGB", pred_fun = pred_fun_xgb)

# =============================================================================
# 14) TOP-5 2-way "most important" interactions (RF & XGB)
#     Based on model-specific variable importance (caret::varImp)
#     For each pair:
#       1) H² bar (raw vs normalized)
#       2) Stratified PDP
#       3) 2D PDP (heatmap)
#       4) 2D PDP (lines, color = second variable)
#       5) Centered ICE with colors
# =============================================================================

# Helper: safe feature-name → filename slug
slugify <- function(x) gsub("[^A-Za-z0-9_.-]", "_", x)

# Importance helper
as_importance_df <- function(fit, train_tbl, outcome = "Class", scale = TRUE) {
  x <- dplyr::select(train_tbl, -all_of(outcome))
  y <- train_tbl[[outcome]]
  
  vi <- try(caret::varImp(fit, scale = scale), silent = TRUE)
  if (!inherits(vi, "try-error") && !is.null(vi$importance)) {
    return(
      vi$importance %>%
        tibble::rownames_to_column("Feature") %>%
        dplyr::rename(Overall = dplyr::last_col())
    )
  }
  fv <- caret::filterVarImp(x = x, y = y, nonpara = TRUE)
  tibble::tibble(
    Feature = rownames(fv),
    Overall = as.numeric(fv[, 1])
  )
}

if (!exists("imp_rf_df")) {
  imp_rf_df  <- as_importance_df(rf_model,  train_rf)
}
if (!exists("imp_xgb_df")) {
  imp_xgb_df <- as_importance_df(xgb_model, train_xgb)
}

# Choose top-k pairs from variable importance
choose_top_k_pairs_from_importance <- function(imp_df, X_train, tag, k = 5L) {
  if (!nrow(imp_df)) {
    stop(sprintf("[%s] Empty importance table.", tag))
  }
  
  imp_sorted <- imp_df %>%
    dplyr::arrange(dplyr::desc(Overall))
  
  n_needed <- ceiling((1 + sqrt(1 + 8 * k)) / 2)
  m <- min(max(2L, n_needed), nrow(imp_sorted), 8L)
  
  top_feats <- imp_sorted$Feature[1:m]
  top_feats <- intersect(top_feats, colnames(X_train))
  
  if (length(top_feats) < 2L) {
    if (ncol(X_train) < 2L) {
      stop(sprintf("[%s] Training data has fewer than two predictors; cannot define pairs.", tag))
    }
    top_feats <- colnames(X_train)[1:2]
    message(sprintf(
      "[%s] Using first two predictors as ultimate fallback pair: %s × %s.",
      tag, top_feats[1], top_feats[2]
    ))
    return(
      tibble::tibble(
        Feature1 = top_feats[1],
        Feature2 = top_feats[2],
        source   = "predictor_fallback"
      )
    )
  }
  
  combs <- utils::combn(top_feats, 2)
  pair_df <- tibble::tibble(
    Feature1 = combs[1, ],
    Feature2 = combs[2, ]
  ) %>%
    dplyr::slice(1:min(k, dplyr::n())) %>%
    dplyr::mutate(source = "varImp")
  
  message(sprintf(
    "[%s] Using top-%d features by importance (%d pairs requested, got %d).",
    tag, length(top_feats), k, nrow(pair_df)
  ))
  pair_df
}

# Generic function: generate all plots for each pair (for one model)
generate_interaction_plots <- function(
    model, X_train, pred_fun, tag, pairs_df
) {
  if (nrow(pairs_df) == 0L) {
    warning(sprintf("[%s] No pairs to plot.", tag))
    return(invisible(NULL))
  }
  
  X_pd <- X_train
  
  for (i in seq_len(nrow(pairs_df))) {
    v_main <- pairs_df$Feature1[i]
    v_by   <- pairs_df$Feature2[i]
    src    <- pairs_df$source[i]
    
    if (!(v_main %in% colnames(X_pd)) || !(v_by %in% colnames(X_pd))) {
      warning(sprintf(
        "[%s] Skipping pair %d (%s × %s): one or both variables not in X.",
        tag, i, v_main, v_by
      ))
      next
    }
    
    base_slug <- sprintf(
      "%s_pair%02d_%s_by_%s",
      tag, i, slugify(v_main), slugify(v_by)
    )
    
    message(sprintf(
      "[%s] Pair %d: %s × %s (source = %s)",
      tag, i, v_main, v_by, src
    ))
    
    # -------------------------------------------------------------------------
    # 0) 2D PDP object, used for H² and 2D plots
    # -------------------------------------------------------------------------
    pd_2d <- hstats::partial_dep(
      object    = model,
      v         = c(v_main, v_by),
      X         = X_pd,
      pred_fun  = pred_fun,
      grid_size = 800L
    )
    
    H2_raw  <- if (!is.null(pd_2d$h2))      pd_2d$h2      else NA_real_
    H2_norm <- if (!is.null(pd_2d$h2_norm)) pd_2d$h2_norm else NA_real_
    
    H2_long <- tibble::tibble(
      Metric = c("H2_raw", "H2_norm"),
      H2     = c(H2_raw, H2_norm)
    )
    
    p_H2 <- ggplot2::ggplot(H2_long, aes(x = Metric, y = H2, fill = Metric)) +
      ggplot2::geom_col(width = 0.6) +
      ggplot2::theme_minimal(13) +
      ggplot2::labs(
        title = sprintf("%s – H² for %s × %s", tag, v_main, v_by),
        x = "", y = "H²"
      )
    
    ggplot2::ggsave(
      filename = f(sprintf("interactions/%s_H2_pair.png", base_slug)),
      plot     = p_H2,
      width    = 5.5, height = 4.5, dpi = 300
    )
    
    # -------------------------------------------------------------------------
    # 1) Stratified PDP
    # -------------------------------------------------------------------------
    pd_strat <- hstats::partial_dep(
      object   = model,
      v        = v_main,
      X        = X_pd,
      pred_fun = pred_fun,
      BY       = v_by
    )
    
    p_pd_strat <- plot(pd_strat, show_points = FALSE) +
      ggplot2::ggtitle(sprintf(
        "%s – Stratified PDP (%s | %s)",
        tag, v_main, v_by
      ))
    
    ggplot2::ggsave(
      filename = f(sprintf("interactions/%s_PDP_stratified.png", base_slug)),
      plot     = p_pd_strat,
      width    = 7, height = 5.5, dpi = 300
    )
    
    # -------------------------------------------------------------------------
    # 2) 2D PDP (heatmap) – reuse pd_2d
    # -------------------------------------------------------------------------
    p_2d_heat <- plot(pd_2d) +
      ggplot2::ggtitle(sprintf(
        "%s – 2D PDP heatmap (%s × %s)",
        tag, v_main, v_by
      ))
    
    ggplot2::ggsave(
      filename = f(sprintf("interactions/%s_PDP2_heatmap.png", base_slug)),
      plot     = p_2d_heat,
      width    = 7, height = 5.5, dpi = 300
    )
    
    # -------------------------------------------------------------------------
    # 3) 2D PDP (lines, color = second variable)
    # -------------------------------------------------------------------------
    p_2d_line <- plot(pd_2d, d2_geom = "line", show_points = FALSE) +
      ggplot2::ggtitle(sprintf(
        "%s – 2D PDP lines (%s × %s, color = %s)",
        tag, v_main, v_by, v_by
      ))
    
    ggplot2::ggsave(
      filename = f(sprintf("interactions/%s_PDP2_lines_color.png", base_slug)),
      plot     = p_2d_line,
      width    = 7, height = 5.5, dpi = 300
    )
    
    # -------------------------------------------------------------------------
    # 4) Centered ICE with colors
    # -------------------------------------------------------------------------
    ice_obj <- hstats::ice(
      object   = model,
      v        = v_main,
      X        = X_pd,
      pred_fun = pred_fun,
      BY       = v_by
    )
    
    p_ice <- plot(ice_obj, center = TRUE) +
      ggplot2::ggtitle(sprintf(
        "%s – Centered ICE (%s | %s)",
        tag, v_main, v_by
      ))
    
    ggplot2::ggsave(
      filename = f(sprintf("interactions/%s_ICE_centered_colored.png", base_slug)),
      plot     = p_ice,
      width    = 7, height = 5.5, dpi = 300
    )
  }
}

# ---- RF: top-5 interaction pairs & plots ------------------------------------
pairs_rf <- choose_top_k_pairs_from_importance(imp_rf_df, X_train_rf, "RF", k = 5L)
generate_interaction_plots(
  model    = rf_model,
  X_train  = X_train_rf,
  pred_fun = pred_fun_rf,
  tag      = "RF",
  pairs_df = pairs_rf
)

# ---- XGB: top-5 interaction pairs & plots -----------------------------------
pairs_xgb <- choose_top_k_pairs_from_importance(imp_xgb_df, X_train_xgb, "XGB", k = 5L)
generate_interaction_plots(
  model    = xgb_model,
  X_train  = X_train_xgb,
  pred_fun = pred_fun_xgb,
  tag      = "XGB",
  pairs_df = pairs_xgb
)

message("\nTop-5 variable-importance-based pairs for RF and XGB processed. Global H-stats, pairwise H, H² for top pairs, stratified PDPs, 2D PDPs and centered ICE plots saved in 'interactions/'.\n")