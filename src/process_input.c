#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h> // for numbering of output files

#include "biqbin.h"

extern FILE *output;
extern BiqBinParameters params;

// macro to handle the errors in the input reading
#define READING_ERROR(file, cond, message)          \
    if ((cond))                                     \
    {                                               \
        fprintf(stderr, "\nError: " #message "\n"); \
        fclose(file);                               \
        exit(1);                                    \
    }

/* Create the output file and read the graph and the parameters.
 * Only the master process calls this function. */
int processCommandLineArguments(int argc, char **argv)
{

    // Control the command line arguments
    if (argc != 3)
    {
        fprintf(stderr, "Usage: ./biqbin file.rudy file.params\n");
        return 1;
    }

    // Create the output file
    char output_path[200];
    sprintf(output_path, "%s.output", argv[1]);

    // Check if the file already exists, if so aappend _<NUMBER> to the end of the output file name
    struct stat buffer;
    int counter = 1;

    while (stat(output_path, &buffer) == 0)
        sprintf(output_path, "%s.output_%d", argv[1], counter++);

    output = fopen(output_path, "w");
    if (!output)
    {
        fprintf(stderr, "Error: Cannot create output file.\n");
        return 1;
    }

    // Read the input file instance
    double *adj;
    int adj_N;
    adj = readData(argv[1], &adj_N);
    if (!adj)
        return 1;

    int read_error = process_adj_matrix(adj, adj_N);
    free(adj);
    if (read_error)
        return read_error;

    // Read the parameters from a user file
    return readParameters(argv[2]);
}

/* Print the parameters to the output file */
void printParameters(void)
{
    fprintf(output, "BiqBin parameters:\n");
#define P(type, name, format, def_value) \
    fprintf(output, "%20s = " format "\n", #name, params.name);
    PARAM_FIELDS
#undef P
}

/* Read parameters contained in the file given by the argument */
int readParameters(const char *path)
{

    FILE *paramfile;
    char s[128]; // read line
    char param_name[50];

    // Initialize every parameter with its default value
#define P(type, name, format, def_value) \
    params.name = def_value;
    PARAM_FIELDS
#undef P

    // open parameter file
    if ((paramfile = fopen(path, "r")) == NULL)
    {
        fprintf(stderr, "Error: parameter file %s not found.\n", path);
        return 1;
    }

    while (!feof(paramfile))
    {
        if (fgets(s, 120, paramfile) != NULL)
        {

            // read parameter name
            sscanf(s, "%[^=^ ]", param_name);

// read parameter value
#define P(type, name, format, def_value)            \
    if (strcmp(#name, param_name) == 0)             \
    {                                               \
        sscanf(s, "%*[^=]= " format, &params.name); \
    }
            PARAM_FIELDS
#undef P
        }
    }
    fclose(paramfile);

    return 0;
}

/*** read graph file ***/
double *readData(const char *instance, int *adj_N)
{
    // open input file
    FILE *f = fopen(instance, "r");
    if (f == NULL)
    {
        fflush(stdout);
        fprintf(stderr, "Error: problem opening input file %s\n", instance);
        return NULL;
    }
    printf("Input file: %s\n", instance);
    fflush(stdout);
    fprintf(output, "Input file: %s\n", instance);
    int num_vertices;
    int num_edges;

    READING_ERROR(f, fscanf(f, "%d %d \n", &num_vertices, &num_edges) != 2,
                  "Problem reading number of vertices and edges");
    READING_ERROR(f, num_vertices <= 0, "Number of vertices has to be positive");

    // OUTPUT information on instance
    BIQBIN_LOG_INFO("Graph has %d vertices and %d edges.", num_vertices, num_edges);
    fprintf(output, "\nGraph has %d vertices and %d edges.\n", num_vertices, num_edges);
    // read edges and store them in matrix Adj
    // NOTE: last node is fixed to 0
    int i, j;
    double weight;

    // Adjacency matrix Adj: allocate and set to 0
    double *Adj;
    alloc_matrix(Adj, num_vertices, double);
    *adj_N = num_vertices; // RK

    for (int edge = 0; edge < num_edges; ++edge)
    {

        READING_ERROR(f, fscanf(f, "%d %d %lf \n", &i, &j, &weight) != 3,
                      "Problem reading edges of the graph");

        READING_ERROR(f, ((i < 1 || i > num_vertices) || (j < 1 || j > num_vertices)),
                      "Problem with edge. Vertex not in range");

        int int_test = (int)weight;
        READING_ERROR(f, (double)int_test != weight, "Edge weight value error! All edge weights need to be integers!");

        Adj[num_vertices * (j - 1) + (i - 1)] = weight;
        Adj[num_vertices * (i - 1) + (j - 1)] = weight;
    }

    fclose(f);
    // RK BabPbSize = num_vertices - 1; // num_vertices - 1;
    return Adj;
}
