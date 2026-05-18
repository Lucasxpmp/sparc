#include <iostream>
#include <iomanip>
#include "../../include/performance.h"

PerformanceMetricsSummary calculatePerformanceMetrics(int Nt, long long N,
                                                       int num_species, double total_time) {
    PerformanceMetricsSummary metrics;
    metrics.total_time = total_time;

    // values estimated for my GPU via ncu (post run)
    double flops_per_step = 53.0 * N * num_species;
    metrics.gflops = (flops_per_step*Nt) / (total_time * 1e9);

    double bytes_per_step = 492.0 * N * num_species * 4;
    metrics.memory_bandwidth = (bytes_per_step*Nt) / (total_time * 1e9);

    return metrics;
}

void printPerformanceSummary(const PerformanceMetricsSummary& metrics) {
    std::cout << "\n================ Performance Summary ================" << std::endl;
    std::cout << " Total run time:  " << std::fixed << std::setprecision(3)
              << metrics.total_time << " seconds" << std::endl;
    std::cout << " Throughput: " << std::fixed << std::setprecision(3)
              << metrics.gflops << " GFLOPS" << std::endl;
    std::cout << " Memory Bandwidth:       " << std::fixed << std::setprecision(3)
              << metrics.memory_bandwidth << " GB/s" << std::endl;
    std::cout << "=====================================================" << std::endl;
}
