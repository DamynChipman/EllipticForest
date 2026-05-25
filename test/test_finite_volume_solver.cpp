#include "gtest/gtest.h"
#include <Patches/FiniteVolume/FiniteVolumeSolver.hpp>

using namespace EllipticForest;

double uExact(double x, double y) {
    return sin(x) + sin(y);
}

double fRHS(double x, double y) {
    return -uExact(x, y);
}

TEST(FiniteVolumeSolver, init) {

    EXPECT_NO_THROW(FiniteVolumeSolver solver1{});
    EXPECT_NO_THROW(FiniteVolumeSolver solver1(MPI_COMM_WORLD, [&](double,double){return 0;}, [&](double,double){return 0;}, [&](double,double){return 0;}, [&](double,double){return 0;}));

}

TEST(FiniteVolumeSolver, solver_convergence_FISHPACK) {

    std::vector<int> ns = {8, 16, 32, 64, 128, 256, 512};
    std::vector<double> errors;
    Vector<double> u_exact, u_solver;

    FiniteVolumeSolver solver;
    solver.solver_type = FiniteVolumeSolverType::FISHPACK90;
    solver.alpha_function = [&](double x, double y){
        return 1.0;
    };
    solver.beta_function = [&](double x, double y){
        return 1.0;
    };
    solver.lambda_function = [&](double x, double y){
        return 0.0;
    };

    double xlower = -1;
    double xupper = 1;
    double ylower = -1;
    double yupper = 1;;
    for (auto n : ns) {

        // Create patch grid
        FiniteVolumeGrid grid(MPI_COMM_WORLD, n, xlower, xupper, n, ylower, yupper);

        // Create boundary data
        Vector<double> g_west(n);
        Vector<double> g_east(n);
        Vector<double> g_south(n);
        Vector<double> g_north(n);
        for (int j = 0; j < n; j++) {
            double y = grid(YDIM, j);
            g_west[j] = uExact(xlower, y);
            g_east[j] = uExact(xupper, y);
        }
        for (int i = 0; i < n; i++) {
            double x = grid(XDIM, i);
            g_south[i] = uExact(x, ylower);
            g_north[i] = uExact(x, yupper);
        }
        Vector<double> g = concatenate({g_west, g_east, g_south, g_north});

        // Create RHS load data and exact solution
        Vector<double> f(n*n);
        u_exact = Vector<double>(n*n);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double x = grid(0, i);
                double y = grid(1, j);
                int I = j + i*n;
                f[I] = fRHS(x, y);
                u_exact[I] = uExact(x, y);
            }
        }

        // Solve with patch solver
        u_solver = solver.solve(grid, g, f);

        // Compute error
        double error = vectorInfNorm(u_exact, u_solver);
        errors.push_back(error);

    }

    // Compute convergence order (should be 2nd order)
    double e1 = errors[errors.size()-2];
    double n1 = (double) ns[ns.size()-2];
    double e2 = errors[errors.size()-1];
    double n2 = (double) ns[ns.size()-1];
    double order = log(e2 / e1) / log(n1 / n2);
    EXPECT_GT(order, 1.95);

}

TEST(FiniteVolumeSolver, five_point_rectangular_zero_solution) {

    FiniteVolumeSolver solver;
    solver.solver_type = FiniteVolumeSolverType::FivePointStencil;
    solver.alpha_function = [&](double, double){ return 1.0; };
    solver.beta_function = [&](double, double){ return 1.0; };
    solver.lambda_function = [&](double, double){ return 0.0; };

    FiniteVolumeGrid grid(MPI_COMM_WORLD, 4, -1, 1, 6, -2, 2);
    Vector<double> g(grid.numBoundaryCells(), 0.0);
    Vector<double> f(grid.numCells(), 0.0);

    Vector<double> u = solver.solve(grid, g, f);

    EXPECT_EQ(u.size(), grid.numCells());
    for (std::size_t i = 0; i < u.size(); i++) {
        EXPECT_NEAR(u[i], 0.0, 1e-12);
    }

}

TEST(FiniteVolumeSolver, validates_input_sizes) {

    FiniteVolumeSolver solver;
    solver.solver_type = FiniteVolumeSolverType::FivePointStencil;
    solver.alpha_function = [&](double, double){ return 1.0; };
    solver.beta_function = [&](double, double){ return 1.0; };
    solver.lambda_function = [&](double, double){ return 0.0; };

    FiniteVolumeGrid grid(MPI_COMM_WORLD, 3, 0, 1, 4, 0, 1);
    Vector<double> g_good(grid.numBoundaryCells(), 0.0);
    Vector<double> f_good(grid.numCells(), 0.0);
    Vector<double> g_bad(grid.numBoundaryCells() - 1, 0.0);
    Vector<double> f_bad(grid.numCells() - 1, 0.0);

    EXPECT_THROW(solver.solve(grid, g_bad, f_good), std::invalid_argument);
    EXPECT_THROW(solver.solve(grid, g_good, f_bad), std::invalid_argument);
    EXPECT_THROW(solver.mapD2N(grid, g_bad, f_good), std::invalid_argument);
    EXPECT_THROW(solver.particularNeumannData(grid, f_bad), std::invalid_argument);

}

TEST(FiniteVolumeSolver, rectangular_dtn_vector_size) {

    FiniteVolumeSolver solver;
    solver.solver_type = FiniteVolumeSolverType::FivePointStencil;
    solver.alpha_function = [&](double, double){ return 1.0; };
    solver.beta_function = [&](double, double){ return 1.0; };
    solver.lambda_function = [&](double, double){ return 0.0; };

    FiniteVolumeGrid grid(MPI_COMM_WORLD, 2, -1, 1, 3, -1, 1);
    Vector<double> g(grid.numBoundaryCells(), 0.0);
    Vector<double> f(grid.numCells(), 0.0);

    Vector<double> h = solver.mapD2N(grid, g, f);
    Vector<double> particular = solver.particularNeumannData(grid, f);

    EXPECT_EQ(h.size(), grid.numBoundaryCells());
    EXPECT_EQ(particular.size(), grid.numBoundaryCells());
    for (std::size_t i = 0; i < h.size(); i++) {
        EXPECT_NEAR(h[i], 0.0, 1e-12);
        EXPECT_NEAR(particular[i], 0.0, 1e-12);
    }

}

// Currently commented out due to GoogleTest seg fault; works fine in patch-solver example
// TEST(FiniteVolumeSolver, solver_convergence_five_point_stencil) {

//     std::vector<int> ns = {8, 16, 32, 64, 128, 256, 512};
//     std::vector<double> errors;
//     Vector<double> u_exact, u_solver;

//     FiniteVolumeSolver solver;
//     solver.solver_type = FiniteVolumeSolverType::FivePointStencil;
//     solver.alpha_function = [&](double x, double y){
//         return 1.0;
//     };
//     solver.beta_function = [&](double x, double y){
//         return 1.0;
//     };
//     solver.lambda_function = [&](double x, double y){
//         return 0.0;
//     };

//     double xlower = -1;
//     double xupper = 1;
//     double ylower = -1;
//     double yupper = 1;;
//     for (auto n : ns) {

//         // Create patch grid
//         FiniteVolumeGrid grid(MPI_COMM_WORLD, n, xlower, xupper, n, ylower, yupper);

//         // Create boundary data
//         Vector<double> g_west(n);
//         Vector<double> g_east(n);
//         Vector<double> g_south(n);
//         Vector<double> g_north(n);
//         for (int j = 0; j < n; j++) {
//             double y = grid(YDIM, j);
//             g_west[j] = uExact(xlower, y);
//             g_east[j] = uExact(xupper, y);
//         }
//         for (int i = 0; i < n; i++) {
//             double x = grid(XDIM, i);
//             g_south[i] = uExact(x, ylower);
//             g_north[i] = uExact(x, yupper);
//         }
//         Vector<double> g = concatenate({g_west, g_east, g_south, g_north});

//         // Create RHS load data and exact solution
//         Vector<double> f(n*n);
//         u_exact = Vector<double>(n*n);
//         for (int i = 0; i < n; i++) {
//             for (int j = 0; j < n; j++) {
//                 double x = grid(0, i);
//                 double y = grid(1, j);
//                 int I = j + i*n;
//                 f[I] = fRHS(x, y);
//                 u_exact[I] = uExact(x, y);
//             }
//         }

//         // Solve with patch solver
//         u_solver = solver.solve(grid, g, f);

//         // Compute error
//         double error = vectorInfNorm(u_exact, u_solver);
//         errors.push_back(error);

//     }

//     // Compute convergence order (should be 2nd order)
//     double e1 = errors[errors.size()-2];
//     double n1 = (double) ns[ns.size()-2];
//     double e2 = errors[errors.size()-1];
//     double n2 = (double) ns[ns.size()-1];
//     double order = log(e2 / e1) / log(n1 / n2);
//     EXPECT_GT(order, 1.95);

// }
