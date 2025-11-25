divfit_epochs <- function(
    Z, X, Y, W, Zval, Xval, Yval, Wval,
    epsx_dim = epsx_dim, epsy_dim = epsy_dim, epsh_dim = epsh_dim,
    hidden_dim = hidden_dim, num_layer = num_layer,
    num_epochs = num_epochs, lr = lr, beta = beta, silent = silent,
    patience = 50,      # early stop: 개선 없을 때 기다릴 epoch 수
    min_delta = 1e-4
) {
  # Load guard
  if (!requireNamespace("torch", quietly = TRUE)) {
    stop("This function requires the 'torch' package. Install it with install.packages('torch').", call. = FALSE)
  }
  if (isTRUE(utils::packageVersion("torch") >= "0.10.0")) {
    if (isFALSE(get("torch_is_installed", asNamespace("torch"))())) {
      stop("Torch backend not installed on this machine. Run torch::install_torch() locally. On CRAN this should be skipped in tests.", call. = FALSE)
    }
  }
  
  # Determine device
  device <- DistributionIV:::use_device()
  
  # Input checks
  checkmate::assert_count(epsh_dim)
  checkmate::assert_count(epsx_dim)
  checkmate::assert_count(epsy_dim)
  checkmate::assert_count(hidden_dim)
  checkmate::assert_count(num_layer)
  checkmate::assert_count(num_epochs)
  checkmate::assert_numeric(lr, len = 1, any.missing = FALSE, lower = 0)
  checkmate::assert_logical(silent)
  checkmate::assert_numeric(beta, lower = 0.01, upper = 1.99)
  
  # Dimensions (train 기준)
  in_dim_g <- dim(Z)[2] + ifelse(is.null(W), 0, dim(W)[2])
  out_dim_g <- dim(X)[2]
  in_dim_f <- dim(X)[2] + ifelse(is.null(W), 0, dim(W)[2])
  out_dim_f <- dim(Y)[2]
  
  noise_g_dim <- epsx_dim + epsh_dim
  noise_f_dim <- epsy_dim + epsh_dim
  
  # Generators
  gen_g <- DistributionIV:::nn_model(
    in_dim = in_dim_g, noise_dim = noise_g_dim,
    hidden_dim = hidden_dim, out_dim = out_dim_g, num_layer = num_layer
  )
  gen_g$to(device = device)
  gen_g$train()
  
  gen_f <- DistributionIV:::nn_model(
    in_dim = in_dim_f, noise_dim = noise_f_dim,
    hidden_dim = hidden_dim, out_dim = out_dim_f, num_layer = num_layer
  )
  gen_f$to(device = device)
  gen_f$train()
  
  # Optimizer
  params <- c(gen_g$parameters, gen_f$parameters)
  optim_gen <- torch::optim_adam(params, lr = lr)
  
  # Tensors (train)
  Z    <- torch::torch_tensor(Z, device = device)
  X    <- torch::torch_tensor(X, device = device)
  Y    <- torch::torch_tensor(Y, device = device)
  if (!is.null(W)) { 
    W <- torch::torch_tensor(W, device = device)
  }
  
  # Tensors (validation)
  Zval <- torch::torch_tensor(Zval, device = device)
  Xval <- torch::torch_tensor(Xval, device = device)
  Yval <- torch::torch_tensor(Yval, device = device)
  if (!is.null(W)) {
    Wval <- torch::torch_tensor(Wval, device = device)
  } else {
    Wval <- NULL
  }
  
  # x0 in energy loss
  x0_in_loss     <- torch::torch_cat(list(X,    Y),    dim = 2)$to(device = device)
  x0_in_loss_val <- torch::torch_cat(list(Xval, Yval), dim = 2)$to(device = device)
  
  n_train <- dim(X)[1]
  n_val   <- dim(Xval)[1]
  
  loss_vec     <- matrix(NA_real_, nrow = num_epochs, ncol = 3)
  loss_vec_val <- matrix(NA_real_, nrow = num_epochs, ncol = 3)
  colnames(loss_vec)     <- c("Energy loss", "E(||U-Uhat||)", "E(||Uhat-Uhat'||)")
  colnames(loss_vec_val) <- c("Energy loss", "E(||U-Uhat||)", "E(||Uhat-Uhat'||)")
  
  print_at <- pmax(1, floor(seq(1, num_epochs, length = 11)))
  
  # ---------- early stopping state ----------
  best_loss    <- Inf
  wait         <- 0
  best_state_f <- NULL
  best_state_g <- NULL
  # -----------------------------------------
  
  # Training loop
  for (epoch in 1:num_epochs) {
    optim_gen$zero_grad()
    
    ## (1) TRAIN LOSS --------------------------------------------------------
    eps_x1 <- torch::torch_randn(n_train, epsx_dim)$to(device = device)
    eps_y1 <- torch::torch_randn(n_train, epsy_dim)$to(device = device)
    eps_h1 <- torch::torch_randn(n_train, epsh_dim)$to(device = device)
    
    eps_x2 <- torch::torch_randn(n_train, epsx_dim)$to(device = device)
    eps_y2 <- torch::torch_randn(n_train, epsy_dim)$to(device = device)
    eps_h2 <- torch::torch_randn(n_train, epsh_dim)$to(device = device)
    
    in_g1 <- torch::torch_cat(list(Z, eps_x1, eps_h1), dim = 2)
    in_g2 <- torch::torch_cat(list(Z, eps_x2, eps_h2), dim = 2)
    if (!is.null(W)) {
      in_g1 <- torch::torch_cat(list(in_g1, W), dim = 2)
      in_g2 <- torch::torch_cat(list(in_g2, W), dim = 2)
    }
    
    gen_X1 <- gen_g(in_g1)
    gen_X2 <- gen_g(in_g2)
    
    in_f1 <- torch::torch_cat(list(gen_X1, eps_y1, eps_h1), dim = 2)
    in_f2 <- torch::torch_cat(list(gen_X2, eps_y2, eps_h2), dim = 2)
    if (!is.null(W)) {
      in_f1 <- torch::torch_cat(list(in_f1, W), dim = 2)
      in_f2 <- torch::torch_cat(list(in_f2, W), dim = 2)
    }
    
    gen_Y1 <- gen_f(in_f1)
    gen_Y2 <- gen_f(in_f2)
    
    gen_XY1 <- torch::torch_cat(list(gen_X1, gen_Y1), dim = 2)
    gen_XY2 <- torch::torch_cat(list(gen_X2, gen_Y2), dim = 2)
    
    if (beta == 1) {
      loss_fct <- DistributionIV:::energyloss(
        x0 = x0_in_loss, x = gen_XY1, xp = gen_XY2, verbose = TRUE
      )
    } else {
      loss_fct <- DistributionIV:::energylossbeta(
        x0 = x0_in_loss, x = gen_XY1, xp = gen_XY2,
        beta = beta, verbose = TRUE
      )
    }
    loss_vec[epoch, ] <- signif(sapply(loss_fct, as.numeric), 3)
    
    loss_fct[[1]]$backward()
    optim_gen$step()
    
    
    ## (2) VALIDATION LOSS ---------------------------------------------------
    val_loss_fct <- torch::with_no_grad({
      eps_x1_v <- torch::torch_randn(n_val, epsx_dim)$to(device = device)
      eps_y1_v <- torch::torch_randn(n_val, epsy_dim)$to(device = device)
      eps_h1_v <- torch::torch_randn(n_val, epsh_dim)$to(device = device)
      
      eps_x2_v <- torch::torch_randn(n_val, epsx_dim)$to(device = device)
      eps_y2_v <- torch::torch_randn(n_val, epsy_dim)$to(device = device)
      eps_h2_v <- torch::torch_randn(n_val, epsh_dim)$to(device = device)
      
      in_g1_v <- torch::torch_cat(list(Zval, eps_x1_v, eps_h1_v), dim = 2)
      in_g2_v <- torch::torch_cat(list(Zval, eps_x2_v, eps_h2_v), dim = 2)
      if (!is.null(Wval)) {
        in_g1_v <- torch::torch_cat(list(in_g1_v, Wval), dim = 2)
        in_g2_v <- torch::torch_cat(list(in_g2_v, Wval), dim = 2)
      }
      
      gen_X1_v <- gen_g(in_g1_v)
      gen_X2_v <- gen_g(in_g2_v)
      
      in_f1_v <- torch::torch_cat(list(gen_X1_v, eps_y1_v, eps_h1_v), dim = 2)
      in_f2_v <- torch::torch_cat(list(gen_X2_v, eps_y2_v, eps_h2_v), dim = 2)
      if (!is.null(Wval)) {
        in_f1_v <- torch::torch_cat(list(in_f1_v, Wval), dim = 2)
        in_f2_v <- torch::torch_cat(list(in_f2_v, Wval), dim = 2)
      }
      
      gen_Y1_v <- gen_f(in_f1_v)
      gen_Y2_v <- gen_f(in_f2_v)
      
      gen_XY1_v <- torch::torch_cat(list(gen_X1_v, gen_Y1_v), dim = 2)
      gen_XY2_v <- torch::torch_cat(list(gen_X2_v, gen_Y2_v), dim = 2)
      
      if (beta == 1) {
        DistributionIV:::energyloss(
          x0 = x0_in_loss_val, x = gen_XY1_v, xp = gen_XY2_v, verbose = TRUE
        )
      } else {
        DistributionIV:::energylossbeta(
          x0 = x0_in_loss_val, x = gen_XY1_v, xp = gen_XY2_v,
          beta = beta, verbose = TRUE
        )
      }
    })
    loss_vec_val[epoch, ] <- signif(sapply(val_loss_fct, as.numeric), 3)
    
    current_loss <- as.numeric(val_loss_fct[[1]])
    
    ## (3) EARLY STOPPING ----------------------------------------------------
    if (best_loss - current_loss > min_delta) {
      best_loss    <- current_loss
      wait         <- 0
      best_state_f <- gen_f$state_dict()
      best_state_g <- gen_g$state_dict()
    } else {
      wait <- wait + 1
      if (wait >= patience) {
        if (!silent) {
          message(sprintf("\nEarly stopping at epoch %d (best val loss=%.6f)", epoch, best_loss))
        }
        if (!is.null(best_state_f)) gen_f$load_state_dict(best_state_f)
        if (!is.null(best_state_g)) gen_g$load_state_dict(best_state_g)
        loss_vec     <- loss_vec[1:epoch, , drop = FALSE]
        loss_vec_val <- loss_vec_val[1:epoch, , drop = FALSE]
        break
      }
    }
    
    if (!silent) {
      cat("\r ", round(100 * epoch / num_epochs), "% complete, epoch: ", epoch)
      if (epoch %in% print_at) {
        cat("\nTrain / Val losses:\n")
        print(rbind(train = loss_vec[epoch, ], val = loss_vec_val[epoch, ]))
      }
    }
  }
  
  gen_f$eval()
  gen_g$eval()
  
  DIV_f <- function(x, w = NULL) {
    noise_y <- torch::torch_randn(nrow(x), epsy_dim)$to(device = device)
    noise_h <- torch::torch_randn(nrow(x), epsh_dim)$to(device = device)
    if (!is.null(W)) {
      input_f <- torch::torch_cat(list(x$to(device = device), noise_h, noise_y,
                                       w$to(device = device)), dim = 2)
    } else {
      input_f <- torch::torch_cat(list(x$to(device = device), noise_h, noise_y), dim = 2)
    }
    as.matrix(gen_f(input_f), ncol = out_dim_f)
  }
  
  DIV_g <- function(z, w = NULL) {
    noise_x <- torch::torch_randn(nrow(z), epsx_dim)$to(device = device)
    noise_h <- torch::torch_randn(nrow(z), epsh_dim)$to(device = device)
    if (!is.null(W)) {
      input_g <- torch::torch_cat(list(z$to(device = device), noise_h, noise_x,
                                       w$to(device = device)), dim = 2)
    } else {
      input_g <- torch::torch_cat(list(z$to(device = device), noise_h, noise_x), dim = 2)
    }
    as.matrix(gen_g(input_g), ncol = out_dim_g)
  }
  
  list(
    DIV_f        = DIV_f,
    DIV_g        = DIV_g,
    loss_vec     = loss_vec,
    loss_vec_val = loss_vec_val
  )
}


div_epochs <- function(
    Z, X, Y, W = NULL, Zval, Xval, Yval, Wval = NULL,
    epsx_dim = 50, epsy_dim = 50, epsh_dim = 50,
    hidden_dim = 100, num_layer = 3,
    num_epochs = 1000, lr = 10^(-3), beta = 1,
    silent = FALSE, standardize = TRUE,
    patience = 50, min_delta = 1e-4
) {
  checkmate::assert_logical(standardize)
  
  Z    <- DistributionIV:::check_input(Z)
  X    <- DistributionIV:::check_input(X)
  Y    <- DistributionIV:::check_input(Y)
  Zval <- DistributionIV:::check_input(Zval)
  Xval <- DistributionIV:::check_input(Xval)
  Yval <- DistributionIV:::check_input(Yval)
  
  if (!is.null(W)) {
    W    <- DistributionIV:::check_input(W)
    Wval <- DistributionIV:::check_input(Wval)
  }
  
  ## 크기 체크 (train)
  if (dim(Z)[1] != dim(X)[1] || dim(Z)[1] != dim(Y)[1]) {
    stop("Sample size should be same for instrument(s) Z, predictor(s) X and outcome(s) Y.")
  }
  if (!is.null(W) && dim(W)[1] != dim(Z)[1]) {
    stop("Sample size of W must match those of Z, X and Y.")
  }
  if (dim(Z)[1] <= 1) {
    stop("Sample size should be greater than 1!")
  }
  
  ## 크기 체크 (val)
  if (dim(Zval)[1] != dim(Xval)[1] || dim(Zval)[1] != dim(Yval)[1]) {
    stop("Sample size should be same for validation Zval, Xval, Yval.")
  }
  if (!is.null(Wval) && dim(Wval)[1] != dim(Zval)[1]) {
    stop("Sample size of Wval must match those of Zval, Xval, Yval.")
  }
  
  ## train mean, sd
  muZ  <- apply(Z,  2, mean)
  sddZ <- apply(Z,  2, stats::sd)
  if (any(sddZ <= 0)) {
    warning("instrument variable(s) ", colnames(Z)[which(sddZ <= 0)],
            " are constant on training data -- results might be unreliable")
    sddZ <- pmax(sddZ, 10^(-3))
  }
  
  muX  <- apply(X,  2, mean)
  sddX <- apply(X,  2, stats::sd)
  if (any(sddX <= 0)) {
    warning("predictor variable(s) ", colnames(X)[which(sddX <= 0)],
            " are constant on training data -- results might be unreliable")
    sddX <- pmax(sddX, 10^(-3))
  }
  
  muY  <- apply(Y,  2, mean)
  sddY <- apply(Y,  2, stats::sd)
  if (any(sddY <= 0)) {
    warning("outcome variable(s) ", colnames(Y)[which(sddY <= 0)],
            " are constant on training data -- results might be unreliable")
    sddY <- pmax(sddY, 10^(-3))
  }
  
  if (standardize) {
    Z    <- sweep(sweep(Z,    2, muZ, FUN = "-"), 2, sddZ, FUN = "/")
    X    <- sweep(sweep(X,    2, muX, FUN = "-"), 2, sddX, FUN = "/")
    Y    <- sweep(sweep(Y,    2, muY, FUN = "-"), 2, sddY, FUN = "/")
    
    Zval <- sweep(sweep(Zval, 2, muZ, FUN = "-"), 2, sddZ, FUN = "/")
    Xval <- sweep(sweep(Xval, 2, muX, FUN = "-"), 2, sddX, FUN = "/")
    Yval <- sweep(sweep(Yval, 2, muY, FUN = "-"), 2, sddY, FUN = "/")
  }
  
  muW  <- sddW <- NULL
  
  if (!is.null(W)) {
    muW  <- apply(W,  2, mean)
    sddW <- apply(W,  2, stats::sd)
    
    if (any(sddW <= 0)) {
      warning("Exogenous predictor variable(s) ", colnames(W)[which(sddW <= 0)],
              " are constant on training data -- results might be unreliable")
      sddW <- pmax(sddW, 10^(-3))
    }
    
    if (standardize) {
      W    <- sweep(sweep(W,    2, muW, FUN = "-"), 2, sddW, FUN = "/")
      Wval <- sweep(sweep(Wval, 2, muW, FUN = "-"), 2, sddW, FUN = "/")
    }
  }
  
  DIV_fit <- divfit_epochs(
    Z = Z, X = X, Y = Y, W = W,
    Zval = Zval, Xval = Xval, Yval = Yval, Wval = Wval,
    epsx_dim = epsx_dim, epsy_dim = epsy_dim, epsh_dim = epsh_dim,
    hidden_dim = hidden_dim, num_layer = num_layer,
    num_epochs = num_epochs, lr = lr, beta = beta,
    silent = silent, patience = patience, min_delta = min_delta
  )
  
  DIV <- list(
    DIV_f = DIV_fit$DIV_f,
    DIV_g = DIV_fit$DIV_g,
    loss_vec     = DIV_fit$loss_vec,
    loss_vec_val = DIV_fit$loss_vec_val,
    Z = Z, X = X, W = W, Y = Y,
    muZ = muZ, sddZ = sddZ,
    muX = muX, sddX = sddX,
    muW = muW, sddW = sddW,
    muY = muY, sddY = sddY,
    standardize = standardize,
    epsh_dim = epsh_dim, epsx_dim = epsx_dim, epsy_dim = epsy_dim,
    hidden_dim = hidden_dim,
    num_layer = num_layer, num_epochs = num_epochs, lr = lr
  )
  
  class(DIV) <- "DIV"
  return(DIV)
}
