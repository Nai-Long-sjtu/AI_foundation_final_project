#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <vector>

using namespace Rcpp;

// BayesPrism's multinomial/Dirichlet Gibbs updates, using R's own RNG.
// Compiling the gene/iteration loops avoids interpreted overhead and
// repeated garbage collection during the package's per-bulk sampler.
RcppExport SEXP run_prism_gibbs(SEXP x_arg, SEXP phi_arg, SEXP alpha_arg,
                               SEXP index_arg, SEXP allocations_arg) {
    BEGIN_RCPP
    RNGScope rng;
    NumericVector x(x_arg);
    NumericMatrix phi(phi_arg);
    IntegerVector indices(index_arg);
    const double alpha = as<double>(alpha_arg);
    const bool save_allocations = as<bool>(allocations_arg);
    const int types = phi.nrow();
    const int genes = phi.ncol();
    const int iterations = max(indices);
    if (x.size() != genes || indices.size() == 0 || alpha <= 0) {
        stop("Invalid Gibbs sampler input");
    }
    std::vector<char> retained(iterations+1, 0);
    for (int index : indices) retained[index]=1;
    std::vector<double> theta(types,1.0/types), total(types), prob(types);
    std::vector<int> assignment(types);
    NumericVector sum_theta(types), sum_square(types);
    NumericMatrix count_sum(save_allocations ? genes : 0, types);
    for (int i=1; i<=iterations; i++) {
        std::fill(total.begin(),total.end(),0.0);
        for (int gene=0; gene<genes; gene++) {
            const int n = static_cast<int>(x[gene]);
            if (n==0) continue;
            double mass=0.0;
            for (int t=0;t<types;t++) {
                prob[t]=phi(t,gene)*theta[t];
                mass+=prob[t];
            }
            if (mass<=0.0) stop("Count has no probability under any component");
            for (double& value : prob) value/=mass;
            R::rmultinom(n,prob.data(),types,assignment.data());
            for (int t=0;t<types;t++) {
                total[t]+=assignment[t];
                if (save_allocations && retained[i]) count_sum(gene,t)+=assignment[t];
            }
        }
        double gamma_sum=0.0;
        for (int t=0;t<types;t++) {
            theta[t]=R::rgamma(total[t]+alpha,1.0);
            gamma_sum+=theta[t];
        }
        for (int t=0;t<types;t++) {
            theta[t]/=gamma_sum;
            if (retained[i]) {
                sum_theta[t]+=theta[t];
                sum_square[t]+=theta[t]*theta[t];
            }
        }
    }
    NumericVector cv(types);
    for (int t=0;t<types;t++) {
        sum_theta[t]/=indices.size();
        cv[t]=std::sqrt(std::max(0.0,sum_square[t]/indices.size()-std::pow(sum_theta[t],2)))/sum_theta[t];
    }
    if (!save_allocations) return List::create(_["theta_n"]=sum_theta,_["theta.cv_n"]=cv);
    for (double& value : count_sum) value/=indices.size();
    return List::create(_["Z_n"]=count_sum,_["theta_n"]=sum_theta,
                        _["theta.cv_n"]=cv,_["gibbs.constant"]=0.0);
    END_RCPP
}
