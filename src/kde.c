#include <stdio.h>
#include <stdlib.h>
#include <math.h>

typedef struct {
    double mean;
    double std;
} stochastic_params;

// Compute mean and standard deviation
stochastic_params find_params(double X[], int n, double *mean, double *std) {
    stochastic_params return_struct;

    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += X[i];
    return_struct.mean = sum / n;

    sum = 0.0;
    for (int i = 0; i < n; i++) sum += pow(X[i] - return_struct.mean, 2);
    return_struct.std = sqrt(sum / n);

    if (mean) *mean = return_struct.mean;
    if (std) *std = return_struct.std;

    return return_struct;
}

// Abramowitz & Stegun normal CDF approximation
double normal_cdf(double x) {
    double a1 =  0.254829592;
    double a2 = -0.284496736;
    double a3 =  1.421413741;
    double a4 = -1.453152027;
    double a5 =  1.061405429;
    double p  =  0.3275911;

    int sign = (x < 0) ? -1 : 1;
    x = fabs(x) / sqrt(2.0);

    double t = 1.0 / (1.0 + p * x);
    double y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * exp(-x * x);

    return 0.5 * (1.0 + sign * y);
}

// PDF of normal distribution
double normal_pdf(double x, stochastic_params params) {
    double z = (x - params.mean) / params.std;
    return exp(-0.5 * z * z) / (params.std * sqrt(2.0 * M_PI));
}

// CDF of normal distribution using above approximation
double model_cdf(double x, stochastic_params params) {
    double z = (x - params.mean) / params.std;
    return normal_cdf(z);
}
