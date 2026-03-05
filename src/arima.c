#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Optional: normalize data to zero mean and unit variance
void normalise(double *x, int n, double *mean, double *std) {
    *mean = 0;
    *std = 0;
    for (int i = 0; i < n; i++) *mean += x[i];
    *mean /= n;

    for (int i = 0; i < n; i++) *std += (x[i] - *mean) * (x[i] - *mean);
    *std = sqrt(*std / n);

    for (int i = 0; i < n; i++) x[i] = (x[i] - *mean) / *std;
}

double ARMA(double X[], int n, int p, int q, int epochs, double learning_rate, int verbose) {
    if (epochs + p > n || n <= p || n <= q) {
        fprintf(stderr, "Invalid data shape for ARMA\n");
        return NAN;
    }

    double *alpha = calloc(p, sizeof(double));
    double *epsilon = calloc(n, sizeof(double));
    double *theta = calloc(q, sizeof(double));

    for (int epoch = p; epoch < epochs + p; epoch++) {
        double alphas = 0;
        double epsilons = epsilon[epoch];

        for (int i = 1; i <= p; i++) alphas += alpha[i - 1] * X[epoch - i];
        for (int i = 1; i <= q; i++) epsilons += theta[i - 1] * epsilon[epoch - i];

        double forecast = alphas + epsilons;
        double loss = X[epoch] - forecast;
        epsilon[epoch] = loss;

        if (isnan(loss) || isinf(loss)) {
            fprintf(stderr, "Numerical instability at epoch %d, loss: %lf\n", epoch, loss);
            break;
        }

        // Optional: gradient clipping
        const double CLIP = 10.0;

        for (int i = 1; i <= p; i++) {
            double grad = loss * X[epoch - i];
            if (grad > CLIP) grad = CLIP;
            if (grad < -CLIP) grad = -CLIP;
            alpha[i - 1] += grad * learning_rate;
        }
        for (int i = 1; i <= q; i++) {
            double grad = loss * epsilon[epoch - i];
            if (grad > CLIP) grad = CLIP;
            if (grad < -CLIP) grad = -CLIP;
            theta[i - 1] += grad * learning_rate;
        }

        if (verbose) printf("Epoch: %d, Loss: %lf\n", epoch - 1, loss);
    }

    double alphas_sum = 0;
    double epsilon_sum = 0;
    for (int i = 1; i <= p; i++) alphas_sum += alpha[i - 1] * X[n - i];
    for (int i = 1; i <= q; i++) epsilon_sum += theta[i - 1] * epsilon[n - i];

    free(alpha);
    free(epsilon);
    free(theta);

    return alphas_sum + epsilon_sum;
}

double ARIMA(double X[], int n, int p, int d, int q, int epochs, double learning_rate, int verbose) {
    // Allocate memory for differencing
    int total_size = 0;
    for (int i = 0; i <= d; i++) total_size += (n - i);
    double *diff_store = malloc(total_size * sizeof(double));
    double **D = malloc((d + 1) * sizeof(double*));

    D[0] = diff_store;
    memcpy(D[0], X, n * sizeof(double));

    int offset = n;
    for (int i = 1; i <= d; i++) {
        D[i] = diff_store + offset;
        int len_prev = n - (i - 1);
        for (int j = 0; j < len_prev - 1; j++) {
            D[i][j] = D[i - 1][j + 1] - D[i - 1][j];
        }
        offset += len_prev - 1;
    }

    int final_len = n - d;
    double restore = ARMA(D[d], final_len, p, q, epochs, learning_rate, verbose);

    // Inverse differencing
    for (int i = d - 1; i >= 0; i--) {
        restore += D[i][n - d + (d - 1 - i)];
    }

    free(diff_store);
    free(D);
    return restore;
}

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// (Include your ARMA, ARIMA, and normalise functions here or via header)

int main() {
    // Example time series data (e.g., stock prices or any series)
    double data[] = {
        112, 118, 132, 129, 121, 135, 148, 148,
        136, 119, 104, 118, 115, 126, 141, 135,
        125, 149, 170, 170, 158, 133, 114, 140
    };
    int n = sizeof(data) / sizeof(data[0]);

    // Optional: Normalize the data to zero mean and unit variance
    double mean, std;
    normalise(data, n, &mean, &std);

    // ARIMA hyperparameters
    int p = 2;             // AR order
    int d = 1;             // Differencing order
    int q = 2;             // MA order
    int epochs = 10;      // Number of training iterations
    double learning_rate = 0.001;
    int verbose = 1;

    // Call ARIMA function to get forecast (returns the next predicted value)
    double forecast = ARIMA(data, n, p, d, q, epochs, learning_rate, verbose);

    printf("\nForecasted next value (normalized scale): %lf\n", forecast);

    // If you normalized data, you might want to convert forecast back to original scale
    double forecast_original = forecast * std + mean;
    printf("Forecasted next value (original scale): %lf\n", forecast_original);

    return 0;
}
