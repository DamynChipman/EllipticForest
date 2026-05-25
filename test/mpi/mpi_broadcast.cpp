#include <MPI.hpp>
#include <Vector.hpp>

#include <string>
#include <vector>

using namespace EllipticForest;

int main(void) {

    MPI_Init(nullptr, nullptr);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    std::string message;
    if (rank == MPI::HEAD_RANK) {
        message = "finite-volume broadcast payload";
    }
    MPI::broadcast(message, MPI::HEAD_RANK, MPI_COMM_WORLD);
    if (message != "finite-volume broadcast payload") {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    std::vector<int> empty_vector;
    MPI::broadcast(empty_vector, MPI::HEAD_RANK, MPI_COMM_WORLD);
    if (!empty_vector.empty()) {
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    Vector<int> ef_vector;
    if (rank == MPI::HEAD_RANK) {
        ef_vector = Vector<int>({1, 2, 3, 4});
    }
    MPI::broadcast(ef_vector, MPI::HEAD_RANK, MPI_COMM_WORLD);
    if (ef_vector.size() != 4 || ef_vector[0] != 1 || ef_vector[3] != 4) {
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    MPI_Finalize();
    return 0;

}
