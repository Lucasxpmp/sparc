#ifndef PERFORMANCE_H
#define PERFORMANCE_H

struct PerformanceMetricsSummary {
    double total_time;
    double gflops;
    double memory_bandwidth;
};

PerformanceMetricsSummary calculatePerformanceMetrics(int Nt, long long N,
                                                       int num_species, double total_time);
void printPerformanceSummary(const PerformanceMetricsSummary& metrics);

#endif
