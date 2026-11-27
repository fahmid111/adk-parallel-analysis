#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#else
#error "This file must be compiled with OpenMP support (for GCC/Clang: -fopenmp)."
#endif

int adk_openmp_version(void) { return _OPENMP; }

void adk_openmp_set_threads(int threads) {
    if (threads > 0) {
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
    }
}

int adk_openmp_effective_threads(void) {
    int threads = 1;
#pragma omp parallel
    {
#pragma omp single
        { threads = omp_get_num_threads(); }
    }
    return threads;
}

void adk_rmsd_batch(
    const double *aligned,
    const double *reference,
    const uint8_t *group_masks,
    int64_t frames,
    int64_t atoms,
    int64_t groups,
    double *output
) {
#pragma omp parallel for schedule(static)
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t group = 0; group < groups; ++group) {
            double squared_sum = 0.0;
            int64_t count = 0;
            for (int64_t atom = 0; atom < atoms; ++atom) {
                if (group_masks[group * atoms + atom] == 0) {
                    continue;
                }
                const int64_t mobile_offset = (frame * atoms + atom) * 3;
                const int64_t reference_offset = atom * 3;
                const double dx = aligned[mobile_offset] - reference[reference_offset];
                const double dy = aligned[mobile_offset + 1] - reference[reference_offset + 1];
                const double dz = aligned[mobile_offset + 2] - reference[reference_offset + 2];
                squared_sum += dx * dx + dy * dy + dz * dz;
                ++count;
            }
            output[frame * groups + group] = sqrt(squared_sum / (double)count);
        }
    }
}

void adk_radius_of_gyration_batch(
    const double *coordinates,
    const double *masses,
    int64_t frames,
    int64_t atoms,
    double *output
) {
    double total_mass = 0.0;
    for (int64_t atom = 0; atom < atoms; ++atom) {
        total_mass += masses[atom];
    }

#pragma omp parallel for schedule(static)
    for (int64_t frame = 0; frame < frames; ++frame) {
        double center_x = 0.0;
        double center_y = 0.0;
        double center_z = 0.0;
        for (int64_t atom = 0; atom < atoms; ++atom) {
            const int64_t offset = (frame * atoms + atom) * 3;
            center_x += masses[atom] * coordinates[offset];
            center_y += masses[atom] * coordinates[offset + 1];
            center_z += masses[atom] * coordinates[offset + 2];
        }
        center_x /= total_mass;
        center_y /= total_mass;
        center_z /= total_mass;

        double weighted_squared_sum = 0.0;
        for (int64_t atom = 0; atom < atoms; ++atom) {
            const int64_t offset = (frame * atoms + atom) * 3;
            const double dx = coordinates[offset] - center_x;
            const double dy = coordinates[offset + 1] - center_y;
            const double dz = coordinates[offset + 2] - center_z;
            weighted_squared_sum += masses[atom] * (dx * dx + dy * dy + dz * dz);
        }
        output[frame] = sqrt(weighted_squared_sum / total_mass);
    }
}

void adk_rmsf_batch(
    const double *coordinates,
    int64_t frames,
    int64_t atoms,
    double *output
) {
#pragma omp parallel for schedule(static)
    for (int64_t atom = 0; atom < atoms; ++atom) {
        double mean_x = 0.0;
        double mean_y = 0.0;
        double mean_z = 0.0;
        for (int64_t frame = 0; frame < frames; ++frame) {
            const int64_t offset = (frame * atoms + atom) * 3;
            mean_x += coordinates[offset];
            mean_y += coordinates[offset + 1];
            mean_z += coordinates[offset + 2];
        }
        mean_x /= (double)frames;
        mean_y /= (double)frames;
        mean_z /= (double)frames;

        double squared_sum = 0.0;
        for (int64_t frame = 0; frame < frames; ++frame) {
            const int64_t offset = (frame * atoms + atom) * 3;
            const double dx = coordinates[offset] - mean_x;
            const double dy = coordinates[offset + 1] - mean_y;
            const double dz = coordinates[offset + 2] - mean_z;
            squared_sum += dx * dx + dy * dy + dz * dz;
        }
        output[atom] = sqrt(squared_sum / (double)frames);
    }
}
