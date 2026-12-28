#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#include "biqbin.h"

extern BiqBinParameters params;
extern Problem *SP;
extern Problem *PP;
extern int BabPbSize;

/// @brief Builds the main Problem L matrix allocates Problem SP and PP global variables
/// @param Adj Adjacency matrix of the instance
/// @param num_vertices number of vertices in the graph
/// @return 0 if success 1 if fail
int process_adj_matrix(const double *Adj, int num_vertices)
{

    // Check if the problem size is compatible with Biqbin
    if (num_vertices > NMAX)
    {
        fprintf(stderr, "Number of vertices larger than NMAX in biqbin_cpp_api.h\n");
        abort_alloc_fail(1);
    }
    BabPbSize = num_vertices - 1; // RK // num_vertices - 1;
    // allocate memory for original problem SP and subproblem PP
    alloc(SP, Problem);
    alloc(PP, Problem);

    // size of matrix L
    SP->n = num_vertices; // num vertices

    // allocate memory for objective matrices for SP and PP
    alloc_matrix(SP->L, SP->n, double);
    alloc_matrix(PP->L, SP->n, double);

    // IMPORTANT: last node is fixed to 0
    // --> BabPbSize is one less than the size of problem SP
    PP->n = SP->n;

    /********** construct SP->L from Adj **********/
    /*
     * SP->L = [ Laplacian,  Laplacian*e; (Laplacian*e)',  e'*Laplacian*e]
     */
    // NOTE: we multiply with 1/4 afterwards when subproblems PP are created!
    //       (in function createSubproblem)
    // NOTE: Laplacian is stored in upper left corner of L

    // (1) construct vec Adje = Adj*e
    double *Adje;
    alloc_vector(Adje, num_vertices, double);

    for (int ii = 0; ii < num_vertices; ++ii)
    {
        for (int jj = 0; jj < num_vertices; ++jj)
        {
            Adje[ii] += Adj[jj + ii * num_vertices];
        }
    }

    // (2) construct Diag(Adje)
    double *tmp;
    alloc_matrix(tmp, num_vertices, double);
    Diag(tmp, Adje, num_vertices);

    // (3) fill upper left corner of L with Laplacian = tmp - Adj,
    //     vector parts and constant part
    double sum_row = 0.0;
    double sum = 0.0;

    // NOTE: skip last vertex!!
    for (int ii = 0; ii < num_vertices; ++ii)
    {
        for (int jj = 0; jj < num_vertices; ++jj)
        {

            // matrix part of L
            if ((ii < num_vertices - 1) && (jj < num_vertices - 1))
            {
                SP->L[jj + ii * num_vertices] = tmp[jj + ii * num_vertices] - Adj[jj + ii * num_vertices];
                sum_row += SP->L[jj + ii * num_vertices];
            }
            // vector part of L
            else if ((jj == num_vertices - 1) && (ii != num_vertices - 1))
            {
                SP->L[jj + ii * num_vertices] = sum_row;
                sum += sum_row;
            }
            // vector part of L
            else if ((ii == num_vertices - 1) && (jj != num_vertices - 1))
            {
                SP->L[jj + ii * num_vertices] = SP->L[ii + jj * num_vertices];
            }
            // constant term in L
            else
            {
                SP->L[jj + ii * num_vertices] = sum;
            }
        }
        sum_row = 0.0;
    }

    int N2 = SP->n * SP->n;
    int incx = 1;
    int incy = 1;
    dcopy_(&N2, SP->L, &incx, PP->L, &incy);

    free(Adje);
    free(tmp);

    return 0;
}

/// @brief Sends the problem and the parameters of rank 0 to all ranks. Every rank must call it.
/// @param read_error 1 if rank 0 could not read its input, ignored on the other ranks
/// @param rank MPI rank of this process
/// @return read_error of rank 0, on every rank
int broadcast_input(int read_error, int rank)
{
    MPI_Bcast(&read_error, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (read_error)
        return read_error;

    if (rank != 0)
    {
        // allocate memory for original problem SP and subproblem PP
        alloc(SP, Problem);
        alloc(PP, Problem);
    }

    MPI_Bcast(&(SP->n), 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank != 0)
    {
        // allocate memory for objective matrices for SP and PP
        alloc_matrix(SP->L, SP->n, double);
        alloc_matrix(PP->L, SP->n, double);
    }

    MPI_Bcast(SP->L, SP->n * SP->n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank != 0)
    {
        // IMPORTANT: last node is fixed to 0
        // --> BabPbSize is one less than the size of problem SP
        BabPbSize = SP->n - 1; // num_vertices - 1;
        PP->n = SP->n;

        int N2 = SP->n * SP->n;
        int incx = 1;
        int incy = 1;
        dcopy_(&N2, SP->L, &incx, PP->L, &incy);
    }

    // use_diff and root control later collective calls, so they must be equal on all ranks
    MPI_Bcast(&params, sizeof(BiqBinParameters), MPI_BYTE, 0, MPI_COMM_WORLD);

    /* adjust parameters */
    // change number of added cutting planes per iteration to n*10
    if (params.adjust_TriIneq)
        params.TriIneq = SP->n * 10;

    return read_error;
}
