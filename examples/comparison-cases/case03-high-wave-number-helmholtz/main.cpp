#include <cmath>
#include <iostream>

#include <EllipticForest.hpp>
#include <Patches/FiniteVolume/FiniteVolume.hpp>

class HelmholtzProblem {

public:

    double lambda = 1.0;
    HelmholtzProblem() {}

    HelmholtzProblem(double lambda) : lambda(lambda) {}

    double u(double x, double y) {
        double x0 = -2.;
        double y0 = 2.;
        double kappa = sqrt(lambda);
        double r = sqrt(pow(x0 - x, 2) + pow(y0 - y, 2));
        return yn(0, kappa*r);
    }

    double f(double x, double y) {
        return 0.;
    }

};

int main(int argc, char** argv) {

    // ====================================================
    // Initialize app and MPI
    // ====================================================
    EllipticForest::EllipticForestApp app(&argc, &argv);
    EllipticForest::MPI::MPIObject mpi(MPI_COMM_WORLD);

    // ====================================================
    // Setup options
    // ====================================================
    bool cache_operators = false;
    app.options.setOption("cache-operators", cache_operators);

    bool homogeneous_rhs = true;
    app.options.setOption("homogeneous-rhs", homogeneous_rhs);

    bool variable_beta = false;
    app.options.setOption("variable-beta", variable_beta);

    bool vtk_flag = true;
    app.options.setOption("vtk-flag", vtk_flag);
    
    double threshold = 1.;
    app.options.setOption("refinement-threshold", threshold);
    
    int n_solves = 1;
    app.options.setOption("n-solves", n_solves);
    
    int min_level = atoi(argv[1]);
    app.options.setOption("min-level", min_level);
    
    int max_level = atoi(argv[2]);
    app.options.setOption("max-level", max_level);

    double x_lower = -1.;
    app.options.setOption("x-lower", x_lower);

    double x_upper = 1.0;
    app.options.setOption("x-upper", x_upper);

    double y_lower = -1.;
    app.options.setOption("y-lower", y_lower);

    double y_upper = 1.0;
    app.options.setOption("y-upper", y_upper);
    
    int nx = atoi(argv[3]);
    app.options.setOption("nx", nx);
    
    int ny = atoi(argv[3]);
    app.options.setOption("ny", ny);

    // ====================================================
    // Create grid and patch prototypes
    // ====================================================
    EllipticForest::FiniteVolumeGrid grid(MPI_COMM_WORLD, nx, x_lower, x_upper, ny, y_lower, y_upper);
    EllipticForest::FiniteVolumePatch root_patch(MPI_COMM_WORLD, grid);

    // ====================================================
    // Create HelmholtzProblem
    // ====================================================
    double lambda = atof(argv[4]);
    HelmholtzProblem pde(lambda);

    // ====================================================
    // Create patch solver
    // ====================================================
    EllipticForest::FiniteVolumeSolver solver{};
    solver.solver_type = EllipticForest::FiniteVolumeSolverType::FISHPACK90;
    solver.alpha_function = [&](double x, double y){
        return 1.;
    };
    solver.beta_function = [&](double x, double y){
        return 1.;
    };
    solver.lambda_function = [&](double x, double y){
        return pde.lambda;
    };


    // ====================================================
    // Create node factory and mesh
    // ====================================================
    EllipticForest::FiniteVolumeNodeFactory node_factory(MPI_COMM_WORLD, solver);
    EllipticForest::Mesh<EllipticForest::FiniteVolumePatch> mesh{};
    mesh.refineByFunction(
        [&](double x, double y){
            return true;
        },
        threshold,
        min_level,
        max_level,
        root_patch,
        node_factory
    );

    // ====================================================
    // Create and run HPS solver
    // ====================================================
    // 1. Create the HPSAlgorithm instance
    EllipticForest::HPSAlgorithm
        <EllipticForest::FiniteVolumeGrid,
         EllipticForest::FiniteVolumeSolver,
         EllipticForest::FiniteVolumePatch,
         double>
            HPS(MPI_COMM_WORLD, mesh, solver);

    // 2. Call the setup stage
    HPS.setupStage();

    // 3. Call the build stage
    HPS.buildStage();

    // Begin solver loop; demonstrates ability to solve multiple times once build stage is done
    for (auto n = 0; n < n_solves; n++) {

        // 4. Call the upwards stage; provide a callback to set load data on leaf patches
        // HPS.upwardsStage([&](double x, double y){
        //     return pde.f(x, y);
        // });

        // 5. Call the solve stage; provide a callback to set physical boundary Dirichlet data on root patch
        HPS.solveStage([&](int side, double x, double y, double* a, double* b){
            *a = 1.0;
            *b = 0.0;
            return pde.u(x, y);
        });
    }

    // ====================================================
    // Compute error
    // ====================================================
    double l1_error_local = 0;
    double l2_error_local = 0;
    double lI_error_local = 0;
    int n_leaf_patches = 0;
    mesh.quadtree.traversePostOrder([&](EllipticForest::Node<EllipticForest::FiniteVolumePatch>* node){
        if (node->leaf) {
            auto& patch = node->data;
            auto& grid = patch.grid();
            for (auto i = 0; i < grid.nx(); i++) {
                double x = grid(XDIM, i);
                for (auto j = 0; j < grid.ny(); j++) {
                    double y = grid(YDIM, j);
                    int index = j + i*grid.ny();
                    double diff = patch.vectorU()[index] - pde.u(x, y);
                    l1_error_local += (grid.dx()*grid.dy())*fabs(diff);
                    l2_error_local += (grid.dx()*grid.dy())*pow(fabs(diff), 2);
                    lI_error_local = fmax(lI_error_local, fabs(diff));
                }
            }
            n_leaf_patches++;
        }
        return 1;
    });

    double l1_error_global = 0;
    double l2_error_global = 0;
    double lI_error_global = 0;
    EllipticForest::MPI::allreduce(l1_error_local, l1_error_global, MPI_SUM, mpi.getComm());
    EllipticForest::MPI::allreduce(l2_error_local, l2_error_global, MPI_SUM, mpi.getComm());
    EllipticForest::MPI::allreduce(lI_error_local, lI_error_global, MPI_MAX, mpi.getComm());

    double area = (x_upper - x_lower) * (y_upper - y_lower);
    l1_error_global = l1_error_global / area;
    l2_error_global = sqrt(l2_error_global / area);
    int resolution = pow(2,max_level)*nx;
    int nDOFs = n_leaf_patches * (nx * ny);

    // Compute size of quadtree and data
    double size_MB = 0;
    mesh.quadtree.traversePostOrder([&](EllipticForest::FiniteVolumePatch& patch){
        size_MB += patch.dataSize();
    });
    app.logHead("resolution: %4i, L1 error: %16.8e, L2 error: %16.8e, LI error: %16.8e, build time: %16.8f [sec], upwards time: %16.8f [sec], solve time: %16.8f [sec]", resolution, l1_error_global, l2_error_global, lI_error_global, app.timers["build-stage"].time(), app.timers["upwards-stage"].time(), app.timers["solve-stage"].time());

    // ====================================================
    // Write solution and functions to file
    // ====================================================
    if (vtk_flag) {
        
        // Extract out solution and right-hand side data stored on leaves
        EllipticForest::Vector<double> uMesh{};
        uMesh.name() = "u_soln";
        
        EllipticForest::Vector<double> fMesh{};
        fMesh.name() = "f_rhs";
        
        mesh.quadtree.traversePreOrder([&](EllipticForest::Node<EllipticForest::FiniteVolumePatch>* node){
            if (node->leaf) {
                auto& patch = node->data;
                auto& grid = patch.grid();

                uMesh.append(patch.vectorU());
                fMesh.append(patch.vectorF());
            }
            return 1;
        });

        // Add mesh functions to mesh
        mesh.addMeshFunction(uMesh);
        mesh.addMeshFunction(fMesh);
        mesh.addMeshFunction(
            [&](double x, double y){
                return solver.alpha_function(x, y);
            },
            "alpha_fn"
        );
        mesh.addMeshFunction(
            [&](double x, double y){
                return solver.beta_function(x, y);
            },
            "beta_fn"
        );
        mesh.addMeshFunction(
            [&](double x, double y){
                return solver.lambda_function(x, y);
            },
            "lambda_fn"
        );
        mesh.addMeshFunction(
            [&](double x, double y){
                return pde.u(x, y);
            },
            "u_exact"
        );

        // Write VTK files:
        //      "elliptic-mesh.pvtu"            : Parallel header file for mesh and data
        //      "elliptic-quadtree.pvtu"        : p4est quadtree structure
        mesh.toVTK("elliptic");

    }

    // All clean up is done in destructors
    return EXIT_SUCCESS;
}