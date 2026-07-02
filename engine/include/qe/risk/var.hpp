#pragma once

#include "qe/core/types.hpp"
#include <span>

namespace qe {

// Value-at-Risk: the loss threshold at a given confidence level
// VaR(alpha) = -quantile(returns, 1 - alpha)
// e.g., VaR(95%) is the 5th percentile loss

// Historical VaR: directly from sorted P&L data
Real historical_var(std::span<const Real> pnl, Real confidence = 0.95);

// Parametric (Gaussian) VaR: assumes normal distribution
// VaR = -mu + z_alpha * sigma
Real parametric_var(Real mean, Real std_dev, Real confidence = 0.95);

// From portfolio returns
Real parametric_var(std::span<const Real> returns, Real confidence = 0.95);

// Conditional VaR (Expected Shortfall / TVaR)
// CVaR(alpha) = E[L | L >= VaR(alpha)]
// Subadditive (unlike VaR), making it a coherent risk measure
Real historical_cvar(std::span<const Real> pnl, Real confidence = 0.95);

// Parametric CVaR assuming normality
Real parametric_cvar(Real mean, Real std_dev, Real confidence = 0.95);

// Cornish-Fisher (modified) VaR: adjusts the Gaussian quantile for skewness
// and excess kurtosis (Zangari, 1996), capturing fat / asymmetric tails that
// parametric (Gaussian) VaR misses. Reduces to parametric_var when skewness
// and excess kurtosis are both zero.
Real cornish_fisher_var(Real mean, Real std_dev, Real skewness,
                        Real excess_kurtosis, Real confidence = 0.95);

// Convenience overload: estimates mean, std dev, skewness and excess kurtosis
// from the sample (requires at least 4 observations).
Real cornish_fisher_var(std::span<const Real> returns, Real confidence = 0.95);

} // namespace qe
