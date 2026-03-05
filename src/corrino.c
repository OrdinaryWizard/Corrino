#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "kde.c"
#include "arima.c"

typedef struct {
  double forecast_val;
  double forecast_prob;
} prediction;

double Corrino(double X[], int n) {
  double last_val = X[n - 1];
  double forecasted_val = ARIMA(X, n, 1, 2, 1, 20, 1e-6, 0);
  double forecasted_return = log(forecasted_val / last_val);

  double *returns = malloc((n - 1) * sizeof(double));

  for (int i = 1; i < n; i++) returns[i - 1] = log(X[i] / X[i - 1]);

  double returns_mean;
  double returns_std;
  double h_val;
  stochastic_params params = find_params(returns, n - 1, &returns_mean, &returns_std);

  double probability = model_cdf(forecasted_return, params);

  free(returns);
  return forecasted_return * probability * returns_mean / returns_std;
}

prediction ForecastWithProb(double X[], int n) {
  double last_val = X[n - 1];
  double forecasted_val = ARIMA(X, n, 1, 2, 1, 20, 1e-6, 0);
  double forecasted_return = log(forecasted_val / last_val);

  double *returns = malloc((n - 1) * sizeof(double));

  for (int i = 1; i < n; i++) returns[i - 1] = log(X[i] / X[i - 1]);

  double returns_mean;
  double returns_std;
  double h_val;
  stochastic_params params = find_params(returns, n - 1, &returns_mean, &returns_std);

  double probability = model_cdf(forecasted_return, params);

  prediction return_val;
  return_val.forecast_val = forecasted_val;
  return_val.forecast_prob = probability;

  free(returns);
  return return_val;
}
