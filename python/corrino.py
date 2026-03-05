from cffi import FFI
import numpy as np

ffi = FFI()
ffi.cdef("""
typedef struct {
    double forecast_val;
    double forecast_prob;
} prediction;

double Corrino(double X[], int n);
prediction ForecastWithProb(double X[], int n);
""")

class Irulan():
    def __init__(self, libpath):
        self.lib = ffi.dlopen(libpath);

    def Corrino(self, input_series):
        if len(input_series) < 2:
            raise ValueError("Input series must have at least 2 elements")

        series = np.asarray(input_series, dtype='double')
        c_series = ffi.cast("double *", ffi.from_buffer(series));
        n = len(series);

        result = self.lib.Corrino(c_series, n);
        return result;

    def ForecastSignal(self, input_series):
        if len(input_series) < 2:
            raise ValueError("Input series must have at least 2 elements")

        series = np.asarray(input_series, dtype='double');
        c_series = ffi.cast("double *", ffi.from_buffer(series));
        n = len(series);

        pred = self.lib.ForecastWithProb(c_series, n);
        forecast_val = pred.forecast_val;
        forecast_prob = pred.forecast_prob;
        return forecast_val, forecast_prob;
