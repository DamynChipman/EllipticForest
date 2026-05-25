#include <MPI.hpp>
#include <Vector.hpp>

#include <string>
#include <vector>

using namespace EllipticForest;

int main(void) {

    MPI_Init(nullptr, nullptr);

    int rank;
    int size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        MPI_Finalize();
        return 0;
    }

    if (rank == 0) {
        std::string message = "point-to-point string";
        MPI::send(message, 1, 10, MPI_COMM_WORLD);

        std::vector<int> empty;
        MPI::send(empty, 1, 11, MPI_COMM_WORLD);

        Vector<int> values = {4, 5, 6};
        MPI::send(values, 1, 12, MPI_COMM_WORLD);
    }
    else if (rank == 1) {
        MPI::Status status;

        std::string message;
        MPI::receive(message, 0, 10, MPI_COMM_WORLD, &status);
        if (message != "point-to-point string") {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        std::vector<int> empty = {1, 2, 3};
        MPI::receive(empty, 0, 11, MPI_COMM_WORLD, &status);
        if (!empty.empty()) {
            MPI_Abort(MPI_COMM_WORLD, 2);
        }

        Vector<int> values;
        MPI::receive(values, 0, 12, MPI_COMM_WORLD, &status);
        if (values.size() != 3 || values[0] != 4 || values[2] != 6) {
            MPI_Abort(MPI_COMM_WORLD, 3);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;

}
