CDSEQ_MULTIPLIER <- 5L
args <- commandArgs(TRUE)
method <- args[1]
worker <- as.integer(args[2])
workers <- as.integer(args[3])
case_file <- if (length(args)>=5) args[5] else "cases.tsv"
cases <- read.delim(case_file, check.names=FALSE, quote="")
root <- Sys.getenv("COURSE_PROJECT_ROOT")
for (column in c("folder", "bulk", "marker")) cases[[column]] <- file.path(root, cases[[column]])
out <- file.path("results",if (method=="CDSeqR") paste0(method,"_",CDSEQ_MULTIPLIER,"x") else method)
dir.create(out,recursive=TRUE,showWarnings=FALSE)
read_mat <- function(f) {
  m <- as.matrix(read.delim(f,row.names=1,check.names=FALSE,quote="",comment.char=""))
  storage.mode(m) <- "double"
  m
}
as_counts <- function(x) {
  y <- floor(x)
  for (j in seq_len(ncol(y))) {
    rem <- x[,j]-y[,j]
    ids <- order(rem,decreasing=TRUE)[seq_len(round(sum(rem)))]
    y[ids,j] <- y[ids,j]+1
  }
  y
}
run_case <- function(i) {
  row <- cases[i,]
  k <- row$rank
  X <- read_mat(row$bulk)
  set.seed(42+if ("number" %in% names(row)) row$number else i)
  if (method=="CDSeqR") {
    fit <- CDSeq::CDSeq(bulk_data=as_counts(CDSEQ_MULTIPLIER*X),cell_type_number=k,mcmc_iterations=700,
                        alpha=5,beta=0.5,block_number=1,cpu_number=1)
    W <- fit$estGEP
    H <- fit$estProp
  } else if (method=="DualSimplex") {
    active <- rowSums(X)>0
    dso <- DualSimplex::DualSimplexSolver$new()
    dso$set_data(X[active,,drop=FALSE])
    dso$project(k)
    dso$init_solution("random_invertible")
    dso$optim_solution(5000, DualSimplex::optim_config(coef_hinge_H=1,coef_hinge_W=1,
                        coef_der_X=0.001,coef_der_Omega=0.001))
    fit <- dso$finalize_solution("clean_H_norm")
    W <- matrix(0,nrow(X),k)
    W[active,] <- fit$W
    H <- fit$H
  } else if (method=="PREDE") {
    ref <- read_mat(file.path(row$folder,"referenceExpr.txt"))
    pairs <- read_mat(file.path(row$folder,"pairingMatrix.txt"))
    vis <- colnames(pairs)[colSums(pairs)>0]
    W1 <- ref[rownames(X),vis,drop=FALSE]
    stopifnot(ncol(W1)==row$known)
    fit <- PREDE::PREDE(Y=X,W1=W1,K=k,type="GE")
    W <- if (k==ncol(W1)) W1 else fit$W
    H <- fit$H
  } else stop("Unknown method")
  cat(row$id,dim(W),dim(H),range(W),range(H),range(colSums(H)),"\n")
  stopifnot(is.matrix(W),is.matrix(H),all(dim(W)==c(nrow(X),k)),all(dim(H)==c(k,ncol(X))),
            all(is.finite(W)),all(is.finite(H)))
  for (key in c("W","H")) {
    write.table(unname(get(key)),file.path(out,paste0(row$id,"_",key,".tsv")),
                sep="\t",quote=FALSE,col.names=FALSE,row.names=FALSE)
  }
}
shared <- length(args)>=4 && args[4]=="shared"
for (i in if (shared) seq_len(nrow(cases)) else seq(worker,nrow(cases),by=workers)) {
  done <- file.path(out,paste0(cases$id[i],"_H.tsv"))
  lock <- paste0(done,".lock")
  if (file.exists(done)) next
  if (shared && !dir.create(lock,showWarnings=FALSE)) next
  if (shared && file.exists(done)) { unlink(lock,recursive=TRUE); next }
  cat("START",cases$id[i],as.character(Sys.time()),"\n")
  tryCatch(run_case(i), error=function(e) cat("FAILED",cases$id[i],conditionMessage(e),"\n"))
  if (shared) unlink(lock,recursive=TRUE)
  flush.console()
}

