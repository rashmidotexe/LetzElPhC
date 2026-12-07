/* This file contains transpose routines need for ffts*/

#include <complex.h>
#include <fftw3.h>
#include <mpi.h>
#include <string.h>

#include "common/error.h"
#include "elphC.h"
#include "fft.h"

void fwd_transpose(struct ELPH_fft_plan* plan)
{
    /* This performs a transpose from
    (nGxy,Nz_loc) -> (nGxy_loc,Nz)
    The input and output are stored in plan->nz_buf
    plan->fft_buf is used as scratch space
    */

    /*
    Perform Alltoallv plan->nz_buf -> plan->fft_buf
    */
    int mpi_error;
    const int ncpus = plan->comm_size;

    int* gxy_counts = plan->comm_bufs;
    int* xy_disp = gxy_counts + ncpus;
    int* z_counts = gxy_counts + 2 * ncpus;
    int* z_disp = gxy_counts + 3 * ncpus;

    if (ncpus == 1)
    {
        // no communication needed. This also keeps the function free of
        // MPI calls, so it can be called from OpenMP threads
        memcpy(plan->fft_data + z_disp[0], plan->nz_buf + xy_disp[0],
               sizeof(ELPH_cmplx) * gxy_counts[0]);
    }
    else
    {
        mpi_error = MPI_Alltoallv(plan->nz_buf, gxy_counts, xy_disp,
                                  ELPH_MPI_cmplx, plan->fft_data, z_counts,
                                  z_disp, ELPH_MPI_cmplx, plan->comm);
        MPI_error_msg(mpi_error);
    }
    /* Now plan->fft_data has the data.
    we need to redistribute and store to plan->nz_buf */
    for (ND_int ig = 0; ig < plan->nGxyloc; ++ig)
    {
        ELPH_cmplx* dest_ptr = plan->nz_buf + ig * plan->fft_dims[2];
        for (ND_int i = 0; i < ncpus; ++i)
        {
            ND_int zcount_tmp = z_counts[i] / plan->nGxyloc;
            ND_int z_disp_tmp = z_disp[i] / plan->nGxyloc;
            ELPH_cmplx* src_ptr = plan->fft_data + z_disp[i] + ig * zcount_tmp;
            memcpy(dest_ptr + z_disp_tmp, src_ptr,
                   sizeof(ELPH_cmplx) * zcount_tmp);
        }
    }
}

void bwd_transpose(struct ELPH_fft_plan* plan)
{
    /* This performs a transpose from
    (nGxy_loc,Nz)  -> (nGxy,Nz_loc)
    The input and output are stored in plan->nz_buf
    plan->fft_buf is used as scratch space
    */

    /*
    Perform Alltoallv plan->nz_buf -> plan->fft_buf
    */
    int mpi_error;
    const int ncpus = plan->comm_size;

    int* gxy_counts = plan->comm_bufs;
    int* xy_disp = gxy_counts + ncpus;
    int* z_counts = gxy_counts + 2 * ncpus;
    int* z_disp = gxy_counts + 3 * ncpus;

    /*
    we need to redistribute and store to plan->fft_data */
    for (ND_int ig = 0; ig < plan->nGxyloc; ++ig)
    {
        ELPH_cmplx* src_ptr = plan->nz_buf + ig * plan->fft_dims[2];
        for (ND_int i = 0; i < ncpus; ++i)
        {
            ND_int zcount_tmp = z_counts[i] / plan->nGxyloc;
            ND_int z_disp_tmp = z_disp[i] / plan->nGxyloc;
            ELPH_cmplx* dest_ptr = plan->fft_data + z_disp[i] + ig * zcount_tmp;
            memcpy(dest_ptr, src_ptr + z_disp_tmp,
                   sizeof(ELPH_cmplx) * zcount_tmp);
        }
    }

    // Now plan->fft_data has the data. scatter back to plan->nz_buf
    if (ncpus == 1)
    {
        memcpy(plan->nz_buf + xy_disp[0], plan->fft_data + z_disp[0],
               sizeof(ELPH_cmplx) * z_counts[0]);
    }
    else
    {
        mpi_error = MPI_Alltoallv(plan->fft_data, z_counts, z_disp,
                                  ELPH_MPI_cmplx, plan->nz_buf, gxy_counts,
                                  xy_disp, ELPH_MPI_cmplx, plan->comm);
        MPI_error_msg(mpi_error);
    }
}
