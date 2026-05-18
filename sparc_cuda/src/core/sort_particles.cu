#include "../../include/ParticlesGPU.h"
#include <thrust/sort.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>

// We sort all particle arrays by r² (outwards from the center)
// Used thrust::sort_by_key (radix sort) which is O(N log N) and fully parallel
// this was by far the most expensive opp. based on nsight systems run for 100k p.
// so maybe one should look into optimizing it further if possible (other sorts?)

// Compute -> zip -> sort all
void sortParticlesCUDA(ParticlesGPU& ps) {
    ps.computeR2();

    auto data_begin = thrust::make_zip_iterator(thrust::make_tuple(
        ps.x.begin(),  ps.y.begin(),  ps.z.begin(),
        ps.vx.begin(), ps.vy.begin(), ps.vz.begin(),
        ps.q.begin(),  ps.Er.begin()
    ));

    thrust::sort_by_key(
        ps.r2.begin(), ps.r2.end(),
        data_begin
    );
}
