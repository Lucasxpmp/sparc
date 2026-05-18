#include <cstdio>
#include <string>
#include <thrust/copy.h>
#include "../../include/ParticlesGPU.h"

// Gpu -> host memory transfer and save to binary
// Binary format: [int step][int N][double x[N]][double y[N]][double z[N]] = 8 + 24N bytes

void saveParticlePositionsCUDA(const std::string& filename,
                               ParticlesGPU& ps, int step) {
    long long N = (long long)ps.x.size();

    // Host arrays for D2H copy
    // here we could zip-copy instead of 3 thrust::copy calls but the impact should be negligible
    std::vector<double> h_x(N), h_y(N), h_z(N);
    thrust::copy(ps.x.begin(), ps.x.end(), h_x.begin());
    thrust::copy(ps.y.begin(), ps.y.end(), h_y.begin());
    thrust::copy(ps.z.begin(), ps.z.end(), h_z.begin());

    FILE* fp = fopen(filename.c_str(), "wb");
    if (!fp) {
        fprintf(stderr, "Error: cannot open %s for writing\n", filename.c_str());
        return;
    }

    fwrite(&step, sizeof(int), 1, fp);
    int n_int = (int)N;
    fwrite(&n_int, sizeof(int), 1, fp);
    fwrite(h_x.data(), sizeof(double), N, fp);
    fwrite(h_y.data(), sizeof(double), N, fp);
    fwrite(h_z.data(), sizeof(double), N, fp);
    fclose(fp);
}
