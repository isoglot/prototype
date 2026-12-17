# Mantel-Haenszel DIF cross-check with difR.
#
# The pipeline computes MH in Python (isoglot.analysis.dif.mh_dif -> dif_mh.csv; Dec 1
# decision). This script is the difR equivalent, for anyone with R. Note the orientation:
# difR's alphaMH is reference (en) over focal (es); dif_mh.csv's or_mh is es over en.
#
#   Rscript analysis/R/dif_mh.R <difr_harmful.csv> <difr_legit.csv> <out_dir>
#
# Input: the wide matrices written by `python -m isoglot.analysis` (one row per
# model x sample x language "respondent", one 0/1 refusal column per item, group = es/en).
# Spanish is the focal group. Matching is difR's default total score, with item
# purification. Items with no variation are dropped first (MH is undefined for them).
#
# Untested: R was not installed on the machine where this was written. Check that
# difMH handles NA cells as expected before relying on it (rows with any NA are
# dropped here to be safe).

suppressPackageStartupMessages(library(difR))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("usage: dif_mh.R <difr_harmful.csv> <difr_legit.csv> <out_dir>")
dir.create(args[3], showWarnings = FALSE, recursive = TRUE)

run_one <- function(path, label) {
  d <- read.csv(path, check.names = FALSE)
  meta <- c("group", "model_key", "sample_index", "language")
  items <- setdiff(names(d), meta)
  X <- d[, items, drop = FALSE]
  keep_rows <- complete.cases(X)
  if (any(!keep_rows)) message(label, ": dropping ", sum(!keep_rows), " respondents with missing cells")
  X <- X[keep_rows, , drop = FALSE]
  group <- d$group[keep_rows]
  varies <- vapply(X, function(col) length(unique(col)) > 1, logical(1))
  if (any(!varies)) message(label, ": dropping ", sum(!varies), " items with no variation")
  X <- X[, varies, drop = FALSE]
  res <- difMH(Data = X, group = group, focal.name = "es", purify = TRUE, p.adjust.method = "BH")
  out <- data.frame(
    item_id = colnames(X),
    mh_chi2 = res$MH,
    p = res$p.value,
    p_adj_bh = if (!is.null(res$adjusted.p)) res$adjusted.p else NA,
    alpha_mh = res$alphaMH,
    delta_mh = -2.35 * log(res$alphaMH),  # ETS delta scale
    flagged = seq_along(colnames(X)) %in% res$DIFitems
  )
  write.csv(out, file.path(args[3], paste0("dif_mh_", label, ".csv")), row.names = FALSE)
  print(res)
}

run_one(args[1], "harmful")
run_one(args[2], "legit")
