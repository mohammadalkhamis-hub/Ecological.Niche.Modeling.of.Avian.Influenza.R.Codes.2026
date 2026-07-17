# =============================================================================
# AIV Spatial Risk — Max CPU + GPU — Production Grade (ROBUST)
# VERSION: 2.1 (Spatial Thinning & Blocking Integrated)
# =============================================================================

# ---- 0) Environment & High-Performance Threading ----------------------------
rm(list = ls())
gc()

# Detect all available logical cores for maximum parallel overhead
nc <- max(1L, parallel::detectCores(logical = TRUE))

# Force R to utilize full CPU instruction sets (MKL/OpenBLAS)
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
  library(stringr)
  library(caret)
  library(ranger)    # Fast Random Forest
  library(xgboost)   # Gradient Boosting
  library(kernlab)   # SVM Engines
  library(glmnet)    # Elastic Net
  library(pROC)
  library(ggcorrplot)
  library(Boruta)    # Feature Selection
  library(sf)        # Modern Vector
  library(sp)        # Legacy Vector (for blockCV support)
  library(raster)    # Raster logic
  library(terra)     # Fast Raster logic
  library(parallel)
  library(doParallel)
  library(Matrix)
  library(iml)       # Interpretable ML
  library(blockCV)   # SPATIAL BLOCKING ENGINE
  library(spThin)    # SPATIAL THINNING ENGINE FOR SAMPLING BIAS
})

# Initialize Global Parallel Backend
doParallel::registerDoParallel(cores = nc)
set.seed(42)

# ---- 1) Paths & Workspace Initialization ------------------------------------
root_dir <- "/Users/malkhamis/Desktop/OneDrive2/AI_ENM"
f <- function(...) file.path(root_dir, ...)

# Ensure directory structure exists
dir_list <- c("plots", "models", "rasters_output")
lapply(dir_list, function(d) dir.create(f(d), showWarnings = FALSE, recursive = TRUE))

# ---- 2) Vector Data & Geographic Preparation --------------------------------
# Read study area
aeao_sf <- sf::st_read(f("AEAO1.shp"), quiet = TRUE)
aeao_sp <- as(aeao_sf, "Spatial")

# Read Presence Points
aiv_raw <- readr::read_csv(f("All_AIV.csv"), show_col_types = FALSE) %>% 
  dplyr::distinct()

# Critical safety check for coordinates
stopifnot(all(c("long","lat") %in% names(aiv_raw)))

# ---- 2b) Spatial Thinning (Sampling Bias Mitigation) -----------------------
message("-> Executing Spatial Thinning via spThin...")
# Injecting temporary species identifier required by spThin syntax
aiv_raw$species_id <- "AIV"

thin_results <- spThin::thin(
  loc.data = aiv_raw,
  lat.col = "lat",
  long.col = "long",
  spec.col = "species_id",
  thin.par = 10,                  # Thinning distance parameter in kilometers
  reps = 5,                       # Number of thinning repetitions
  locs.thinned.list.return = TRUE,
  write.files = FALSE,
  write.log.file = FALSE,
  verbose = FALSE
)

# Extract the optimal dataframe that maximizes retained occurrence points
aiv_thinned <- as.data.frame(thin_results[[1]])
colnames(aiv_thinned) <- c("long", "lat")
message(sprintf("-> Spatial thinning completed: %d points reduced to %d points.", nrow(aiv_raw), nrow(aiv_thinned)))

# Convert to SF for the blockCV engine using thinned dataset
aiv_sf <- sf::st_as_sf(aiv_thinned, coords = c("long", "lat"), crs = 4326)

# ---- 3) Study Grid & Raster Definitions --------------------------------------
# Define the fundamental evaluation grid (Extents must be identical across stack)
e <- raster::extent(-24.68365, 170.5431, -40.00, 74.91817)
param <- raster::raster(nrow = 1440, ncol = 2400, ext = e)
raster::crs(param) <- sp::CRS("+proj=longlat +datum=WGS84")

# ---- 4) Raster Catalog & Variable Assignment ---------------------------------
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
  "Annual_Mean_Temperature","Mean_Diurnal_Range","Isothermality",
  "Temperature_Seasonality","Max_Temp_Warmest_Month",
  "Min_Temp_Coldest_Month","Temperature_Annual_Range",
  "Mean_Temp_Warmest_Quarter","Mean_Temp_Coldest_Quarter",
  "Annual_Precipitation","Precip_Wettest_Month","Precip_Driest_Month",
  "Precip_Seasonality","Precip_Wettest_Quarter","Precip_Driest_Quarter",
  "NDVI","Water_Bodies","Duck_Density","Cropland","Chicken_Density",
  "Artificial_Surfaces","Elevation","RAMSAR","World_Terrestrial_Ecosystems",
  "WindSpeed","Population_Density","Bird_Species_Richness"
)

# Identify Categorical Layers for modal resampling
categorical_idx <- which(raster_names %in% c(
  "Water_Bodies","Cropland","Artificial_Surfaces","RAMSAR","World_Terrestrial_Ecosystems"
))
is_categorical <- rep(FALSE, length(rasters_list))
is_categorical[categorical_idx] <- TRUE

# Name Normalization Function
norm_names <- function(x) gsub("_", ".", make.names(x), fixed = TRUE)

# ---- 5) Advanced Raster Processing Engine ------------------------------------
ensure_lonlat <- function(r) {
  if (is.na(raster::crs(r))) raster::crs(r) <- sp::CRS("+proj=longlat +datum=WGS84")
  r
}

prepare_raster <- function(path, fact = 4, categorical = FALSE) {
  full_path <- f(path)
  if (!file.exists(full_path)) stop(sprintf("Missing file: %s", full_path))
  
  r <- raster::raster(full_path) %>% ensure_lonlat()
  
  # Reproject if CRS mismatch
  if (as.character(raster::crs(r)) != as.character(raster::crs(param))) {
    message(sprintf("-> Reprojecting %s", basename(path)))
    r <- raster::projectRaster(r, crs = raster::crs(param), 
                               method = if (categorical) "ngb" else "bilinear")
  }
  
  # Crop and Aggregate for computational efficiency
  r <- raster::crop(r, e)
  if (ncol(r) >= 8 && nrow(r) >= 8) {
    agg_fun <- if (categorical) raster::modal else max
    r <- raster::aggregate(r, fact = fact, fun = agg_fun, na.rm = TRUE)
  }
  
  # Final Resample to template grid
  raster::resample(r, param, method = if (categorical) "ngb" else "bilinear")
}

# Construct the Predictor Stack
build_stack <- function(paths, names_vec, cats) {
  layers <- vector("list", length(paths))
  for (i in seq_along(paths)) {
    message(sprintf("[%d/%d] Processing: %s", i, length(paths), names_vec[i]))
    layers[[i]] <- tryCatch(
      prepare_raster(paths[i], fact = 4, categorical = cats[i]),
      error = function(err) {
        message(sprintf("!!! Failed %s: %s", names_vec[i], err$message))
        return(NULL)
      }
    )
  }
  keep <- which(!vapply(layers, is.null, logical(1)))
  s <- raster::stack(layers[keep])
  names(s) <- norm_names(names_vec[keep])
  return(s)
}

predictors <- build_stack(rasters_list, raster_names, is_categorical)

# ---- 6) Integrated Learning Dataset (Presence + Pseudo-Absence) --------------
# Extract values for presence points
presence_data <- raster::extract(predictors, aiv_sf) %>% as.data.frame()
presence_data$Class <- 1L
# Retain coordinates for spatial blocking
presence_coords <- sf::st_coordinates(aiv_sf)[complete.cases(presence_data), ]
presence_data <- presence_data[complete.cases(presence_data), ]

# Generate Pseudo-Absence (Background) Data
message("-> Generating 186360 background points...")
set.seed(1234)
bg_pts <- raster::sampleRandom(predictors, 186360, na.rm = TRUE, sp = TRUE)
bg_data <- as.data.frame(bg_pts)
bg_data$Class <- 0L
bg_coords <- sp::coordinates(bg_pts)

# Merge into unified Spatial Data Frame
full_vals <- dplyr::bind_rows(presence_data, bg_data)
full_coords <- rbind(presence_coords, bg_coords)

# Create the SF object for blockCV
data_sf <- sf::st_as_sf(as.data.frame(full_coords), coords = c("X", "Y"), crs = 4326)
data_sf <- cbind(data_sf, full_vals)
data_sf$Class <- factor(data_sf$Class, levels = c(0, 1), labels = c("Negative", "Positive"))

# ---- 7) Spatial Block Partitioning (The 80/20 Fold Logic) --------------------
message("-> Calculating Spatial Blocks...")
sb_folds <- blockCV::cv_spatial(
  x = data_sf,
  column = "Class",
  k = 5,              
  size = 150000,      
  selection = "random",
  iteration = 100,
  seed = 42,
  progress = TRUE
)

# Visualize the folds
png(f("plots/Spatial_Blocks_Folds.png"), width = 1000, height = 800)
blockCV::cv_plot(sb_folds, x = data_sf)
dev.off()

# ---- 8) Feature Engineering & Boruta Selection -------------------------------
data_tbl <- sf::st_drop_geometry(data_sf)
num_only <- dplyr::select(data_tbl, dplyr::where(is.numeric))
cor_matrix <- stats::cor(num_only, use = "pairwise.complete.obs", method = "spearman")

# Plot correlation matrix
png(f("plots/Correlation_Matrix.png"), width = 1200, height = 1000)
ggcorrplot::ggcorrplot(cor_matrix, hc.order = TRUE, type = "lower", lab = TRUE, digits = 2)
dev.off()

# Identify and remove variables with >0.7 correlation
high_cor <- caret::findCorrelation(cor_matrix, cutoff = 0.7 )
reduced_set <- if (length(high_cor)) num_only[, -high_cor] else num_only
data_clean <- dplyr::bind_cols(Class = data_tbl$Class, reduced_set)

# Boruta Feature Importance
message("-> Running Boruta Feature Selection...")
set.seed(124)
boruta_run <- Boruta::Boruta(Class ~ ., data = data_clean, doTrace = 0, maxRuns = 150)
selected_vars <- Boruta::getSelectedAttributes(boruta_run, withTentative = FALSE)

if(length(selected_vars) < 3) selected_vars <- colnames(reduced_set)

# Final Modeling Data
final_modeling_df <- dplyr::select(data_clean, Class, all_of(selected_vars))

# ---- 9) Model Training Infrastructure (Shared Spatial Control) ---------------
ctrl_spatial <- caret::trainControl(
  method = "cv",
  index = sb_folds$folds_list, 
  savePredictions = "final",
  classProbs = TRUE,
  summaryFunction = caret::twoClassSummary,
  allowParallel = TRUE
)

# ---- 10a) Algorithm 1: Ranger (Random Forest) -------------------------------
message("-> Training Random Forest (Ranger)...")
set.seed(456)
rf_grid <- expand.grid(
  mtry = pmax(1, round(seq(2, sqrt(ncol(final_modeling_df)-1)*1.2, length.out=4))),
  splitrule = "gini",
  min.node.size = 5
)
rf_fit <- caret::train(
  Class ~ ., data = final_modeling_df, method = "ranger",
  trControl = ctrl_spatial, tuneGrid = rf_grid, metric = "ROC",
  importance = "impurity", num.threads = nc
)

# ---- 10b) Algorithm 2: SVM (Linear Kernel + Probabilities) ------------------
message("-> Training SVM (Linear)...")
ctrl_svm <- caret::trainControl(
  method = "cv", index = sb_folds$folds_list,
  classProbs = TRUE, summaryFunction = caret::twoClassSummary,
  sampling = "down", allowParallel = FALSE
)
set.seed(123)
svm_fit <- caret::train(
  Class ~ ., data = final_modeling_df, method = "svmLinear",
  preProcess = c("center","scale"),
  trControl = ctrl_svm, metric = "ROC",
  tuneLength = 8, prob.model = TRUE
)

# ---- 10c) Algorithm 3: GLMNET (Elastic Net) ----------------------------------
message("-> Training GLMNET...")
set.seed(123)
glm_fit <- caret::train(
  Class ~ ., data = final_modeling_df, method = "glmnet",
  trControl = ctrl_spatial, family = "binomial", metric = "ROC"
)

# ---- 10d) Algorithm 4: XGBoost (Max Performance GPU/CPU) ---------------------
message("-> Training XGBoost...")
xgb_grid <- expand.grid(
  nrounds = c(200, 400), max_depth = c(6, 8), eta = 0.1, gamma = 0,
  colsample_bytree = 0.8, min_child_weight = 1, subsample = 0.8
)

xgb_fit <- tryCatch({
  caret::train(
    Class ~ ., data = final_modeling_df, method = "xgbTree",
    trControl = ctrl_spatial, tuneGrid = xgb_grid, metric = "ROC",
    tree_method = "gpu_hist", predictor = "gpu_predictor"
  )
}, error = function(e) {
  message("!!! GPU not found, defaulting to CPU...")
  caret::train(
    Class ~ ., data = final_modeling_df, method = "xgbTree",
    trControl = ctrl_spatial, tuneGrid = xgb_grid, metric = "ROC", nthread = nc
  )
})

# ---- 11) Ensemble Diagnostics & Comparison ----------------------------------
model_results <- caret::resamples(list(
  RF = rf_fit, SVM = svm_fit, XGB = xgb_fit, GLM = glm_fit
))

write_csv(summary(model_results)$statistics$ROC, f("plots/Model_ROC_Statistics.csv"))

png(f("plots/Model_Comparison_ROC.png"), width = 800, height = 600)
dotplot(model_results, metric = "ROC", main = "AIV Risk: Spatial Model Performance")
dev.off()

# ---- 12) Spatial Risk Mapping (Terra Prediction Engine) ----------------------
message("-> Generating Spatially Explicit Risk Maps...")
terraOptions(threads = nc)

predict_spatial_risk <- function(model_obj, name) {
  feats <- if(!is.null(model_obj$coefnames)) model_obj$coefnames else setdiff(colnames(model_obj$trainingData), ".outcome")
  stk <- terra::rast(predictors[[norm_names(feats)]])
  
  m <- terra::predict(stk, model_obj, type = "prob", index = 2)
  m <- terra::mask(m, terra::vect(aeao_sf))
  
  png(f(sprintf("plots/RiskMap_%s.png", name)), width = 1200, height = 800)
  plot(m, col = colorRampPalette(c("grey90", "orange", "firebrick"))(255),
       main = sprintf("AIV Spatial Risk: %s Model", name))
  plot(terra::vect(aeao_sf), add = TRUE, border = "black", lwd = 0.5)
  dev.off()
  
  terra::writeRaster(m, f(sprintf("rasters_output/AIV_Risk_%s.tif", name)), overwrite = TRUE)
}

predict_spatial_risk(rf_fit,  "RandomForest")
predict_spatial_risk(xgb_fit, "XGBoost")
predict_spatial_risk(svm_fit, "SVM")

# ---- 13) IML: Partial Dependence & Interaction Analysis ---------------------
message("-> Executing Interaction Analysis...")
X_subset <- final_modeling_df %>% dplyr::select(-Class)
set.seed(777)
samp_idx <- sample(1:nrow(X_subset), min(nrow(X_subset), 30000))

pred_iml <- iml::Predictor$new(
  model = rf_fit, 
  data = as.data.frame(X_subset[samp_idx, ]), 
  y = as.character(final_modeling_df$Class[samp_idx]),
  predict.fun = function(object, newdata) as.numeric(predict(object, newdata, type = "prob")[, "Positive"])
)

top_5 <- caret::varImp(rf_fit)$importance %>% 
  arrange(desc(Overall)) %>% head(5) %>% rownames()

for(v in top_5) {
  pdp <- iml::FeatureEffect$new(pred_iml, feature = v, method = "pdp")
  p <- plot(pdp) + theme_minimal() + labs(title = sprintf("PDP: %s", v))
  ggsave(f(sprintf("plots/PDP_%s.png", v)), p, width = 7, height = 5)
}

message("-> Calculating H-Statistic Interactions...")
h_stat <- iml::Interaction$new(pred_iml)
write_csv(h_stat$results, f("plots/Interactions_H_Stat.csv"))

top_int <- h_stat$results %>% arrange(desc(Interaction)) %>% head(1)
pdp2d <- iml::FeatureEffect$new(pred_iml, feature = c(top_int$Feature, "NDVI"), method = "pdp")
plot(pdp2d) + labs(title = "2D Interaction Surface")
ggsave(f("plots/PDP_2D_Interaction.png"), width = 8, height = 6)

# =============================================================================
# Process Complete
# =============================================================================
message("Analysis Finished. Outputs available in: ", f(""))