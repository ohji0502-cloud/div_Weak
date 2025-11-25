predictX <- function(object, Ztest, Wtest = NULL,
                        type = c("mean", "sample", "quantile")[1],
                        trim = 0.05, quantiles = 0.1 * (1:9),
                        nsample = 200, drop = TRUE, ...) {
  
  # torch guard at call time
  if (!requireNamespace("torch", quietly = TRUE)) {
    stop("This function requires the 'torch' package. Install it with install.packages('torch').", call. = FALSE)
  }
  if (isFALSE(get("torch_is_installed", asNamespace("torch"))())) {
    stop("Torch backend not installed on this machine. Run torch::install_torch() locally. On CRAN this should be skipped in tests.", call. = FALSE)
  }
  
  if (!(type %in% c("mean", "sample", "quantile"))) {
    stop("Type must be one of 'mean', 'sample', or 'quantile'.")
  }
  
  device <- DistributionIV:::use_device()
  
  # Validate input
  checkmate::assert_numeric(trim, lower = 0, upper = 0.5)
  checkmate::assert_count(nsample)
  checkmate::assert_numeric(quantiles, lower = 0, upper = 1)
  checkmate::assert_logical(drop)
  Ztest <- DistributionIV:::check_input(Ztest)
  if (!is.null(Wtest)) Wtest <- DistributionIV:::check_input(Wtest)
  
  if (ncol(object$Z) != ncol(Ztest)) {
    stop("'Ztest' should contain the same number of variables as used for training.")
  }
  if (!is.null(object$W) && is.null(Wtest)) {
    stop("Exogenous predictors W were used during training. Provide Wtest for conditional prediction.")
  }
  if (!is.null(Wtest) && ncol(object$W) != ncol(Wtest)) {
    stop("'Wtest' should contain the same number of variables as used for training.")
  }
  if (!is.null(Wtest) && nrow(Wtest) != nrow(Ztest)) {
    stop("'Ztest' and 'Wtest' should have the same number of rows.")
  }
  
  # Move to tensors
  Ztest_t <- torch::torch_tensor(Ztest, device = device)
  if (!is.null(Wtest)) Wtest_t <- torch::torch_tensor(Wtest, device = device)
  
  # Standardize if needed
  if (isTRUE(object$standardize)) {
    Ztest_t <- (Ztest_t - torch::torch_tensor(object$muZ, device = device)) /
      torch::torch_tensor(object$sddZ, device = device)
    if (!is.null(Wtest)) {
      Wtest_t <- (Wtest_t - torch::torch_tensor(object$muW, device = device)) /
        torch::torch_tensor(object$sddW, device = device)
    }
  }
  
  # Generate predictions
  if (!is.null(Wtest)) {
    Xhat1 <- object$DIV_g(z = Ztest_t, w = Wtest_t)
    Xhat <- array(dim = c(dim(Xhat1)[1], dim(Xhat1)[2], nsample))
    for (sam in 1:nsample) {
      pred <- object$DIV_g(z = Ztest_t, w = Wtest_t)
      if (isTRUE(object$standardize)) {
        pred <- sweep(sweep(pred, 2, object$sddX, FUN = "*"), 2, object$muX, FUN = "+")
      }
      Xhat[, , sam] <- pred
    }
  } else {
    Xhat1 <- object$DIV_g(z = Ztest_t)
    Xhat <- array(dim = c(dim(Xhat1)[1], dim(Xhat1)[2], nsample))
    for (sam in 1:nsample) {
      pred <- object$DIV_g(z = Ztest_t)
      if (isTRUE(object$standardize)) {
        pred <- sweep(sweep(pred, 2, object$sddX, FUN = "*"), 2, object$muX, FUN = "+")
      }
      Xhat[, , sam] <- pred
    }
  }
  
  DistributionIV:::process_output(Xhat, type, quantiles, trim, drop)
}
