args <- commandArgs(TRUE)
method <- args[1]
index <- as.integer(args[2])
workers <- as.integer(args[3])
case_file <- if (length(args)>=5) args[5] else "additional/cases.tsv"
input <- read.delim(case_file, check.names=FALSE)
root <- Sys.getenv("COURSE_PROJECT_ROOT")
for (column in c("folder", "bulk", "marker")) input[[column]] <- file.path(root, input[[column]])
out <- file.path("additional/raw", method)
dir.create(out, showWarnings=FALSE, recursive=TRUE)
read_mat <- function(path) as.matrix(read.delim(path, row.names=1, check.names=FALSE))
source("additional/reference_methods.R")
if (method=="BayesPrism") load_prism_sampler()
if (method=="DWLS") {
  # The three numerical routines have no dependency on marker selection packages.
  library(quadprog)
  for (file in c("solveOLSInternal.R","findDampeningConstant.R")) {
    source(file.path("additional/sources/DWLS-HEAD/R",file))
  }
}
normalize <- function(H) {
  H <- pmax(H,0)
  stopifnot(all(is.finite(H)), all(colSums(H)>0))
  sweep(H,2,colSums(H),"/")
}
refit <- function(X,H) t(apply(X,1,function(y) nnls::nnls(t(H),y)$x))
fit_case <- function(a) {
  X <- read_mat(a$bulk)
  k <- a$rank
  set.seed(42+a$number)
  if (method %in% c("MuSiC","DWLS","BayesPrism")) {
    R <- read_mat(file.path(a$folder,"referenceExpr.txt"))
    R <- R[rownames(X),reference_names(a),drop=FALSE]
    fitted <- switch(method,MuSiC=fit_music(X,R,a),DWLS=fit_dwls(X,R),
                     BayesPrism=fit_bayesprism(X,R))
    H <- fitted$H
    W <- fitted$W
    if (a$unknown==1) {
      H <- rbind(H,unknown=0)
      W <- cbind(W,unknown=NA_real_)
    }
  } else if (method %in% c("EPIC","SECRET")) {
    R <- read_mat(file.path(a$folder,"referenceExpr.txt"))
    R <- R[rownames(X),strsplit(a$allowed,"[|]")[[1]],drop=FALSE]
    m <- read.delim(a$marker)
    frequency <- table(m$gene[m$cell_type %in% colnames(R)])
    genes <- intersect(rownames(X),names(frequency))
    stopifnot(ncol(R)+a$unknown==k, length(genes)>k)
    if (method=="EPIC") {
      amounts <- setNames(rep(1,ncol(R)+2),c(colnames(R),"otherCells","default"))
      h <- EPIC::EPIC(X/10000,list(refProfiles=R/10000,sigGenes=genes),
                      mRNA_cell=amounts,scaleExprs=FALSE,withOtherCells=a$unknown==1)
      H <- normalize(t(h$cellFractions))
      W <- R
      if (a$unknown==1) {
        # The official function only supplies proportions. Its profile is undefined.
        W <- cbind(R,unknown=rep(NA_real_,nrow(R)))
      }
    } else {
      H <- normalize(t(SECRET::SECRET(X[genes,,drop=FALSE],R[genes,,drop=FALSE],
          w=1/as.numeric(frequency[genes]),withUnknown=a$unknown==1,
          yNorm="none",bNorm="none")[[1]]))
      # The package's expression stage uses mclapply unavailable on Windows.
      # The evaluator runs the same gene-wise nonnegative LAD objective.
      W <- matrix(NA_real_,nrow(X),k)
    }
  } else stop("Unknown method")
  stopifnot(identical(dim(H),c(k,100L)),identical(dim(W),c(800L,k)))
  write.table(W,file.path(out,paste0(a$id,"_W.tsv")),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE,na="NaN")
  write.table(H,file.path(out,paste0(a$id,"_H.tsv")),sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
}
indices <- seq(index,nrow(input),by=workers)
if (length(args)>=4 && args[4]=="reverse") indices <- rev(indices)
for (i in indices) {
  a <- input[i,]
  if (file.exists(file.path(out,paste0(a$id,"_H.tsv")))) next
  cat("START",method,a$id,as.character(Sys.time()),"\n")
  tryCatch({fit_case(a);cat("DONE",a$id,"\n")},error=function(e)cat("FAILED",a$id,conditionMessage(e),"\n"))
  flush.console()
}
