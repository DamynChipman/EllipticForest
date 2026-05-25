#include <iostream>

#include <EllipticForest.hpp>
#include <Patches/FiniteVolume/FiniteVolume.hpp>

class PolarStarPoissonProblem {

public:

    int nPolar;
    std::vector<double> x0s;
    std::vector<double> y0s;
    std::vector<double> r0s;
    std::vector<double> r1s;
    std::vector<double> ns;
    double eps_disk = 0.015625;

    PolarStarPoissonProblem() {
        nPolar = 1;
        x0s = {0};
        y0s = {0};
        r0s = {0.4};
        r1s = {0.45};
        ns = {4};
    }

    PolarStarPoissonProblem(int nPolar, std::vector<double> x0s, std::vector<double> y0s, std::vector<double> r0s, std::vector<double> r1s, std::vector<double> ns, double epsilon) :
        nPolar(nPolar),
        x0s(x0s),
        y0s(y0s),
        r0s(r0s),
        r1s(r1s),
        ns(ns),
        eps_disk(epsilon)
            {}

    double lambda() { return 0.0; }

    double u(double x, double y) {
        // double res = 0;
        // for (auto i = 0; i < nPolar; i++) {
        //     double x0 = x0s[i];
        //     double y0 = y0s[i];
        //     double r = sqrt(pow(x - x0, 2) + pow(y - y0, 2));
        //     double theta = atan2(y - y0, x - x0);
        //     res += 1.0 - hsmooth(i, r, theta);
        // }
        // return res;
        // return x*x * (1.0 - x*x) * y*y * (y*y - 1.0);
        // return sin(M_PI*x)*cos(M_PI*y);
        // return sin(x) + sin(y);
        return (x + y)*tanh(x);
    }

    double f(double x, double y) {
        // double res = 0;
        // for (auto i = 0; i < nPolar; i++) {
        //     double x0 = x0s[i];
        //     double y0 = y0s[i];
        //     double r = sqrt(pow(x - x0, 2) + pow(y - y0, 2));
        //     double theta = atan2(y - y0, x - x0);
        //     res -= hsmooth_laplacian(i, r, theta);
        // }
        // return res;
        // return 10*pow(x,2)*(1. - pow(x,2))*pow(y,2) + 2*pow(x,2)*(1. - pow(x,2))*(-1. + pow(y,2)) - 10*pow(x,2)*pow(y,2)*(-1. + pow(y,2)) + 2*(1. - pow(x,2))*pow(y,2)*(-1. + pow(y,2));
        // return 20*M_PI*cos(M_PI*x)*cos(M_PI*y)*pow(sech(20*x),2) - 2*pow(M_PI,2)*cos(M_PI*y)*sin(M_PI*x)*tanh(20*x);
        // return pow(cos(y),2)*sin(x) + pow(cos(x),2)*sin(y) - sin(x)*(2 + sin(x)*sin(y)) - sin(y)*(2 + sin(x)*sin(y));
        return 20*pow(sech(20*x),2)*((x + y)*pow(sech(x),2) + tanh(x)) + (2*pow(sech(x),2) - 2*(x + y)*pow(sech(x),2)*tanh(x))*(10 + tanh(20*x));
    }

    double dudx(double x, double y) {
        return 0;
    }

    double dudy(double x, double y) {
        return 0;
    }

private:

    double sech(double x) {
        return 1.0 / cosh(x);
    }

    void polar_interface_complete(int ID, double theta, double& p, double& dpdtheta, double& d2pdtheta2) {
        double r0 = r0s[ID];
        double r1 = r1s[ID];
        int n = ns[ID];

        p = r0*(1.0 + r1*cos(n*theta));
        dpdtheta = r0*(-n*r1*sin(n*theta));
        d2pdtheta2 = r0*(-pow(n,2)*r1*cos(n*theta));
    }

    double polar_interface(int ID, double theta) {
        double p = 0;
        double dpdtheta = 0;
        double d2pdtheta2 = 0;
        polar_interface_complete(ID, theta, p, dpdtheta, d2pdtheta2);
        return p;
    }

    double hsmooth(int ID, double r, double theta) {
        double p = polar_interface(ID, theta);
        return (tanh((r - p)/eps_disk) + 1.0) / 2.0;
    }

    void hsmooth_grad(int ID, double r, double theta, double& grad_x, double& grad_y) {
        double p = 0;
        double dpdtheta = 0;
        double d2pdtheta2 = 0;
        polar_interface_complete(ID, theta, p, dpdtheta, d2pdtheta2);
        
        double eps_disk2 = pow(eps_disk, 2);
        double sech2 = pow(sech((r - p)/eps_disk), 2);
        grad_x = sech2 / eps_disk2;
        grad_y = -dpdtheta*sech2/(eps_disk2*r);

    }

    double hsmooth_laplacian(int ID, double r, double theta) {
        double p = 0;
        double dpdtheta = 0;
        double d2pdtheta2 = 0;
        polar_interface_complete(ID, theta, p, dpdtheta, d2pdtheta2);

        double eps_disk2 = pow(eps_disk, 2);
        double sech2 = pow(sech((r-p)/eps_disk), 2);
        double t = tanh((r-p)/eps_disk);
        double st = t*sech2;
        double s1 = pow(dpdtheta,2)*st/eps_disk2;
        double s2 = d2pdtheta2*sech2/(2*eps_disk);
        double s3 = st/eps_disk2;
        double s4 = sech2/(2*eps_disk*r);
        return (-s1-s2)/pow(r, 2) - s3 + s4;
    }

};

/**
 * @brief User-defined alpha function
 * 
 * @param x x-coordinate
 * @param y y-coordinate
 * @return double 
 */
double alphaFunction(double x, double y) {
    return 1.0;
}

/**
 * @brief User-defined beta function
 * 
 * @param x x-coordinate
 * @param y y-coordinate
 * @return double 
 */
double betaFunction(double x, double y) {
    // return 1.;
    return 10. + tanh(20*x);
    // return sin(x)*sin(y) + 2;

}

/**
 * @brief User-defined lambda function
 * 
 * @param x x-coordinate
 * @param y y-coordinate
 * @return double 
 */
double lambdaFunction(double x, double y) {
    return 0.0;
}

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

    bool homogeneous_rhs = false;
    app.options.setOption("homogeneous-rhs", homogeneous_rhs);

    bool variable_beta = true;
    app.options.setOption("variable-beta", variable_beta);

    bool vtk_flag = false;
    app.options.setOption("vtk-flag", vtk_flag);
    
    double threshold = 0.5;
    app.options.setOption("refinement-threshold", threshold);
    
    int n_solves = 1;
    app.options.setOption("n-solves", n_solves);
    
    int min_level = atoi(argv[1]);
    app.options.setOption("min-level", min_level);
    
    int max_level = atoi(argv[2]);
    app.options.setOption("max-level", max_level);

    double x_lower = -1.;
    app.options.setOption("x-lower", x_lower);

    double x_upper = 1;
    app.options.setOption("x-upper", x_upper);

    double y_lower = -1;
    app.options.setOption("y-lower", y_lower);

    double y_upper = 1;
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
    // Create patch solver
    // ====================================================
    EllipticForest::FiniteVolumeSolver solver{};
    solver.solver_type = EllipticForest::FiniteVolumeSolverType::FivePointStencil;
    solver.alpha_function = alphaFunction;
    solver.beta_function = betaFunction;
    solver.lambda_function = lambdaFunction;

    // ====================================================
    // Create PolarStarPoissonProblem
    // ====================================================
    int nPolar = 3;
    std::vector<double> x0s = {-0.5, 0.5, 0};
    std::vector<double> y0s = {-0.5, -0.5, 0.5};
    std::vector<double> r0s = {0.2, 0.3, 0.4};
    std::vector<double> r1s = {0.3, 0.4, 0.5};
    std::vector<double> ns = {3, 4, 5};
    double epsilon = 0.01;
    PolarStarPoissonProblem pde(nPolar, x0s, y0s, r0s, r1s, ns, epsilon);

    // ====================================================
    // Create node factory and mesh
    // ====================================================
    EllipticForest::FiniteVolumeNodeFactory node_factory(MPI_COMM_WORLD, solver);
    EllipticForest::Mesh<EllipticForest::FiniteVolumePatch> mesh{};
    mesh.refineByFunction(
        [&](double x, double y){
            // return fabs(pde.f(x, y)) > threshold;
            return (-0.1 < x && x < 0.1);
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
        HPS.upwardsStage([&](double x, double y){
            return pde.f(x, y);
        });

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
    double build_dt = app.timers["build-stage"].time();
    double upwards_dt = app.timers["upwards-stage"].time();
    double solve_dt = app.timers["solve-stage"].time();
    double total_dt = build_dt + upwards_dt + solve_dt;
    app.logHead("resolution: %4i, L1: %16.8e, L2: %16.8e, LI: %16.8e, build_dt: %8.4f [sec], upwards_dt: %8.4f [sec], solve_dt: %8.4f [sec], total_dt: %8.4f [sec]", resolution, l1_error_global, l2_error_global, lI_error_global, build_dt, upwards_dt, solve_dt, total_dt);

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