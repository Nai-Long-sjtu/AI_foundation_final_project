# Methods that consume the reference profiles exported for each benchmark case.
reference_names <- function(a) strsplit(a$allowed, "[|]")[[1]]

as_pseudocounts <- function(Y, multiplier=5) {
  Y <- Y*multiplier
  count <- floor(Y)
  for(j in seq_len(ncol(Y))) {
    fraction <- Y[,j]-count[,j]
    indices <- head(order(fraction,decreasing=TRUE),round(sum(fraction)))
    count[indices,j] <- count[indices,j]+1
  }
  count
}

fit_music <- function(X,R,a) {
  filepath <- file.path("additional/music_variance",paste0(a$id,".tsv"))
  variance <- read_mat(filepath)[rownames(R),colnames(R),drop=FALSE]
  mass <- colSums(R)
  H <- apply(X,2,function(sample) {
    keep <- sample>0 & rowSums(R)>0
    b <- sample[keep]
    MuSiC::music.iter(b/sum(b),R[keep,,drop=FALSE],mass,variance[keep,,drop=FALSE])$p.weight
  })
  list(H=normalize(H),W=R)
}

fit_dwls <- function(X,R) {
  # Use the author's cross-validation routine on the representative bulk
  # to select one damping factor per batch.
  active <- rowSums(R)>0 & rowSums(X)>0
  S <- R[active,,drop=FALSE]
  X <- X[active,,drop=FALSE]
  b <- rowMeans(X)
  init <- solveOLSInternal(S,b)
  exponent <- findDampeningConstant(S,b,init)
  stopifnot(length(exponent)==1, is.finite(exponent))
  dampening <- 2^(exponent-1)
  A <- diag(ncol(S))
  H <- apply(X,2,function(bulk) {
    solution <- solveOLSInternal(S,bulk)
    for (iteration in seq_len(1000)) {
      predicted <- drop(S%*%solution)
      weights <- pmin((max(predicted)/pmax(predicted,1e-300))^2,dampening)
      gram <- crossprod(S, S*weights)
      rhs <- drop(crossprod(S,bulk*weights))
      scale <- norm(gram,"2")
      weighted <- solve.QP(gram/scale,rhs/scale,A,rep(0,ncol(S)))$solution
      averaged <- .8*solution+.2*weighted
      if (sum(abs(averaged-solution))<=.01) {
        solution <- averaged
        break
      }
      solution <- averaged
    }
    solution/sum(solution)
  })
  list(H=normalize(H),W=R)
}

load_prism_sampler <- function() {
  stopifnot(requireNamespace("BayesPrism"), requireNamespace("Rcpp"))
  dll <- Sys.getenv("COURSE_PRISM_DLL", "additional/prism_gibbs.dll")
  location <- dyn.load(normalizePath(dll, mustWork=TRUE))
  symbol <- getNativeSymbolInfo("run_prism_gibbs",PACKAGE=location)
  old_sampler <- getFromNamespace("sample.Z.theta_n","BayesPrism")
  sample_joint <- function(X_n,phi,alpha,gibbs.idx,compute.elbo=FALSE) {
    if (compute.elbo) return(old_sampler(X_n,phi,alpha,gibbs.idx,compute.elbo))
    .Call(symbol,as.numeric(X_n),phi,alpha,as.integer(gibbs.idx),TRUE)
  }
  sample_fraction <- function(X_n,phi,alpha,gibbs.idx) {
    .Call(symbol,as.numeric(X_n),phi,alpha,as.integer(gibbs.idx),FALSE)
  }
  # Verify that the compiled sampler preserves the package's draws on a
  # small fixed example before substituting it into the official pipeline.
  phi <- rbind(c(.3,.5,.2),c(.1,.2,.7))
  set.seed(97)
  expected <- old_sampler(c(13,0,21),phi,1,21:60)
  set.seed(97)
  computed <- sample_joint(c(13,0,21),phi,1,21:60)
  stopifnot(isTRUE(all.equal(expected,computed,tolerance=1e-12)))
  assignInNamespace("sample.Z.theta_n",sample_joint,ns="BayesPrism")
  assignInNamespace("sample.theta_n",sample_fraction,ns="BayesPrism")
}

fit_bayesprism <- function(X,R) {
  masses <- colSums(R)
  counts <- as_pseudocounts(X,5)
  prism <- BayesPrism::new.prism(reference=t(R),input.type="GEP",
     cell.type.labels=colnames(R),cell.state.labels=colnames(R),key=NULL,
     mixture=t(counts),outlier.cut=1,outlier.fraction=1)
  bp <- BayesPrism::run.prism(prism,n.cores=1,update.gibbs=TRUE)
  fraction <- BayesPrism::get.fraction(bp,"final","type")
  H <- normalize(sweep(t(fraction[colnames(X),colnames(R),drop=FALSE]),1,masses,"/"))
  W <- R*0
  for(label in colnames(R)) {
    Z <- BayesPrism::get.exp(bp,"type",label)
    pooled <- colSums(Z)
    stopifnot(sum(pooled)>0)
    W[names(pooled),label] <- pooled/sum(pooled)*masses[label]
  }
  list(H=H,W=W)
}
