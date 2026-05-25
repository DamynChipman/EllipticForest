#include "FiniteVolumeSolver.hpp"

#include <stdexcept>

namespace EllipticForest {

namespace {

void validate_solver_inputs(const FiniteVolumeGrid& grid, const Vector<double>& dirichlet_data, const Vector<double>& rhs_data) {
    if (dirichlet_data.size() != grid.numBoundaryCells()) {
        std::string error_msg = "[EllipticForest::FiniteVolumeSolver] Invalid Dirichlet data size:\n";
        error_msg += "\tdirichlet_data.size = " + std::to_string(dirichlet_data.size()) + "\n";
        error_msg += "\texpected = " + std::to_string(grid.numBoundaryCells()) + "\n";
        throw std::invalid_argument(error_msg);
    }
    if (rhs_data.size() != grid.numCells()) {
        std::string error_msg = "[EllipticForest::FiniteVolumeSolver] Invalid RHS data size:\n";
        error_msg += "\trhs_data.size = " + std::to_string(rhs_data.size()) + "\n";
        error_msg += "\texpected = " + std::to_string(grid.numCells()) + "\n";
        throw std::invalid_argument(error_msg);
    }
}

Vector<double> copy_boundary_side(const FiniteVolumeGrid& grid, const Vector<double>& data, BoundarySide side) {
    Vector<double> side_data(grid.boundarySize(side));
    for (std::size_t i = 0; i < side_data.size(); i++) {
        side_data[i] = data[grid.boundaryIndex(side, i)];
    }
    return side_data;
}

} // NAMESPACE : anonymous

FiniteVolumeSolver::FiniteVolumeSolver() :
    MPIObject(MPI_COMM_SELF)
        {}

FiniteVolumeSolver::FiniteVolumeSolver(MPI::Communicator comm, Analytical2DFunction alpha_function, Analytical2DFunction beta_function, Analytical2DFunction lambda_function, Analytical2DFunction rhs_function) :
    MPIObject(comm),
    alpha_function(alpha_function),
    beta_function(beta_function),
    lambda_function(lambda_function),
    rhs_function(rhs_function)
        {}

int FiniteVolumeSolver::gridIndex2MatrixIndex(int i, int j, int nx, int ny) {
    return j + i*ny;
}

std::string FiniteVolumeSolver::name() {
    return "FiniteVolumeSolver";
}

Vector<double> FiniteVolumeSolver::solve(const FiniteVolumeGrid& grid, const Vector<double>& dirichlet_data, const Vector<double>& rhs_data) {

    validate_solver_inputs(grid, dirichlet_data, rhs_data);

    if (solver_type == FiniteVolumeSolverType::FivePointStencil) {

        // Unpack grid data
        int nx = grid.nx();
        int ny = grid.ny();
        int N = nx*ny;
        double dx = grid.dx();
        double dy = grid.dy();

        // Assemble the five-point operator sparsely. The dense matrix used previously
        // made patch solves scale as O(N^2) in memory for an O(N) stencil.
        Mat A;
        MatCreate(MPI_COMM_SELF, &A);
        MatSetSizes(A, N, N, N, N);
        MatSetType(A, MATSEQAIJ);
        MatSeqAIJSetPreallocation(A, 5, NULL);
        MatSetUp(A);

        Vec f;
        VecCreate(MPI_COMM_SELF, &f);
        VecSetSizes(f, N, N);
        VecSetFromOptions(f);

        Vec x;
        VecDuplicate(f, &x);

        PetscInt m, n;
        PetscInt idxm[1], idxn[5];
        PetscScalar v[5];

        for (int j = 0; j < ny; j++) {
            for (int i = 0; i < nx; i++) {

                double xi = grid(0, i);
                double yj = grid(1, j);

                double xip = xi + dx/2.0;
                double xim = xi - dx/2.0;
                double yjp = yj + dy/2.0;
                double yjm = yj - dy/2.0;

                double alpha_ij = alpha_function(xi, yj);
                double beta_ipj = beta_function(xip, yj);
                double beta_imj = beta_function(xim, yj);
                double beta_ijp = beta_function(xi, yjp);
                double beta_ijm = beta_function(xi, yjm);
                double lambda_ij = lambda_function(xi, yj);

                double cW = alpha_ij * beta_imj / pow(dx, 2);
                double cE = alpha_ij * beta_ipj / pow(dx, 2);
                double cS = alpha_ij * beta_ijm / pow(dy, 2);
                double cN = alpha_ij * beta_ijp / pow(dy, 2);
                double cC = -alpha_ij * ((beta_ipj + beta_imj)/pow(dx, 2) + (beta_ijp + beta_ijm)/pow(dy, 2)) + lambda_ij;

                int IC = gridIndex2MatrixIndex(i, j, nx, ny);
                int JW = gridIndex2MatrixIndex(i-1, j, nx, ny);
                int JE = gridIndex2MatrixIndex(i+1, j, nx, ny);
                int JS = gridIndex2MatrixIndex(i, j-1, nx, ny);
                int JN = gridIndex2MatrixIndex(i, j+1, nx, ny);
                int JC = gridIndex2MatrixIndex(i, j, nx, ny);
                
                m = 1;
                idxm[0] = IC;

                double f_boundary = rhs_data[IC];
                VecSetValue(f, IC, rhs_data[IC], INSERT_VALUES);

                if (i == 0 && j == 0) {
                    // Lower-left corner
                    n = 3;
                    idxn[0] = JE; v[0] = cE;
                    idxn[1] = JN; v[1] = cN;
                    idxn[2] = JC; v[2] = cC - cW - cS;
                    f_boundary = -2.0*(cW*dirichlet_data[grid.boundaryIndex(BoundarySide::West, j)] + cS*dirichlet_data[grid.boundaryIndex(BoundarySide::South, i)]);
                    VecSetValue(f, IC, f_boundary, ADD_VALUES);
                }
                else if (i == nx-1 && j == 0) {
                    // Lower-right corner
                    n = 3;
                    idxn[0] = JW; v[0] = cW;
                    idxn[1] = JN; v[1] = cN;
                    idxn[2] = JC; v[2] = cC - cE - cS;
                    f_boundary = -2.0*(cE*dirichlet_data[grid.boundaryIndex(BoundarySide::East, j)] + cS*dirichlet_data[grid.boundaryIndex(BoundarySide::South, i)]);
                    VecSetValue(f, IC, f_boundary, ADD_VALUES);
                }
                else if (i == 0 && j == ny-1) {
                    // Upper-left corner
                    n = 3;
                    idxn[0] = JE; v[0] = cE;
                    idxn[1] = JS; v[1] = cS;
                    idxn[2] = JC; v[2] = cC - cW - cN;
                    f_boundary = -2.0*(cW*dirichlet_data[grid.boundaryIndex(BoundarySide::West, j)] + cN*dirichlet_data[grid.boundaryIndex(BoundarySide::North, i)]);
                    VecSetValue(f, IC, f_boundary, ADD_VALUES);
                }
                else if (i == nx-1 && j == ny-1) {
                    // Upper-right corner
                    n = 3;
                    idxn[0] = JW; v[0] = cW;
                    idxn[1] = JS; v[1] = cS;
                    idxn[2] = JC; v[2] = cC - cE - cN;
                    f_boundary = -2.0*(cE*dirichlet_data[grid.boundaryIndex(BoundarySide::East, j)] + cN*dirichlet_data[grid.boundaryIndex(BoundarySide::North, i)]);
                    VecSetValue(f, IC, f_boundary, ADD_VALUES);
                }
                else if (i == 0) {
                    // West edge
                    n = 4;
                    idxn[0] = JE; v[0] = cE;
                    idxn[1] = JN; v[1] = cN;
                    idxn[2] = JS; v[2] = cS;
                    idxn[3] = JC; v[3] = cC - cW;
                    f_boundary = -2.0*(cW*dirichlet_data[grid.boundaryIndex(BoundarySide::West, j)]);
                    VecSetValue(f, IC, f_boundary, ADD_VALUES);
                }
                else if (i == nx-1) {
                    // East edge
                    n = 4;
                    idxn[0] = JW; v[0] = cW;
                    idxn[1] = JN; v[1] = cN;
                    idxn[2] = JS; v[2] = cS;
                    idxn[3] = JC; v[3] = cC - cE;
                    f_boundary = -2.0*(cE*dirichlet_data[grid.boundaryIndex(BoundarySide::East, j)]);
                    VecSetValue(f, IC, f_boundary, ADD_VALUES);
                }
                else if (j == 0) {
                    // South edge
                    n = 4;
                    idxn[0] = JE; v[0] = cE;
                    idxn[1] = JW; v[1] = cW;
                    idxn[2] = JN; v[2] = cN;
                    idxn[3] = JC; v[3] = cC - cS;
                    f_boundary = -2.0*(cS*dirichlet_data[grid.boundaryIndex(BoundarySide::South, i)]);
                    VecSetValue(f, IC, f_boundary, ADD_VALUES);
                }
                else if (j == ny-1) {
                    // North edge
                    n = 4;
                    idxn[0] = JE; v[0] = cE;
                    idxn[1] = JW; v[1] = cW;
                    idxn[2] = JS; v[2] = cS;
                    idxn[3] = JC; v[3] = cC - cN;
                    f_boundary = -2.0*(cN*dirichlet_data[grid.boundaryIndex(BoundarySide::North, i)]);
                    VecSetValue(f, IC, f_boundary, ADD_VALUES);
                }
                else {
                    // Interior
                    n = 5;
                    idxn[0] = JE; v[0] = cE;
                    idxn[1] = JW; v[1] = cW;
                    idxn[2] = JN; v[2] = cN;
                    idxn[3] = JS; v[3] = cS;
                    idxn[4] = JC; v[4] = cC;
                }
                MatSetValues(A, m, idxm, n, idxn, v, INSERT_VALUES);

            }
        }

        MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY);
        VecAssemblyBegin(f);

        MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY);
        VecAssemblyEnd(f);

        // Setup factorization
        IS row_perm, col_perm;
        Vector<int> idx_row = vectorRange(0, N-1);
        Vector<int> idx_col = vectorRange(0, N-1);
        ISCreateGeneral(MPI_COMM_SELF, N, idx_row.data().data(), PETSC_COPY_VALUES, &row_perm);
        ISCreateGeneral(MPI_COMM_SELF, N, idx_col.data().data(), PETSC_COPY_VALUES, &col_perm);
        MatFactorInfo mat_factor_info;
        MatFactorInfoInitialize(&mat_factor_info);

        // Solve linear system
        MatLUFactor(A, row_perm, col_perm, &mat_factor_info);
        MatSolve(A, f, x);

        // Create EllipticForest vector
        double* x_data;
        VecGetArray(x, &x_data);
        std::vector<double> xv;
        xv.assign(x_data, x_data + N);
        VecRestoreArray(x, &x_data);
        Vector<double> x_vector(xv);

        // Clean up
        ISDestroy(&row_perm);
        ISDestroy(&col_perm);
        MatDestroy(&A);
        VecDestroy(&x);
        VecDestroy(&f);
        // KSPDestroy(&ksp);

        return x_vector;
    }
    else if (solver_type == FiniteVolumeSolverType::FISHPACK90) {
        
        // Unpack Dirichlet Data
        Vector<double> g_west = copy_boundary_side(grid, dirichlet_data, BoundarySide::West);
        Vector<double> g_east = copy_boundary_side(grid, dirichlet_data, BoundarySide::East);
        Vector<double> g_south = copy_boundary_side(grid, dirichlet_data, BoundarySide::South);
        Vector<double> g_north = copy_boundary_side(grid, dirichlet_data, BoundarySide::North);
        int nx = grid.nx();
        int ny = grid.ny();

        // Transpose RHS data for FORTRAN call
        Vector<double> fT(nx * ny);
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                fT[i + j*nx] = rhs_data[grid.cellIndex(i, j)];
            }
        }

        // Setup FORTRAN call to FISHPACK
        double A = grid.xLower();
        double B = grid.xUpper();
        int M = nx;
        int MBDCND = 1;
        double* BDA = g_west.dataPointer();
        double* BDB = g_east.dataPointer();
        double C = grid.yLower();
        double D = grid.yUpper();
        int N = ny;
        int NBDCND = 1;
        double* BDC = g_south.dataPointer();
        double* BDD = g_north.dataPointer();
        double ELMBDA = lambda_function(0,0); // @TODO: Implement or get lambda value
        double* F = fT.dataPointer();
        // double* F = rhs_data.dataPointer();
        int IDIMF = M;
        double PERTRB;
        int IERROR;
        // int WSIZE = 13*M + 4*N + M*((int)log2(N));
        // double* W = (double*) malloc(WSIZE*sizeof(double));

        // Make FORTRAN call to FISHPACK
        // hstcrtt_(&A, &B, &M, &MBDCND, BDA, BDB,
        // 		&C, &D, &N, &NBDCND, BDC, BDD,
        // 		&ELMBDA, F, &IDIMF, &PERTRB, &IERROR, W);
        hstcrt_(&A, &B, &M, &MBDCND, BDA, BDB,
                &C, &D, &N, &NBDCND, BDC, BDD,
                &ELMBDA, F, &IDIMF, &PERTRB, &IERROR);
        if (IERROR != 0 && IERROR != 6) {
            std::cerr << "[EllipticForest::FISHPACK::FISHPACKFVSolver::solve] WARNING: call to hstcrt_ returned non-zero error value: IERROR = " << IERROR << std::endl;
        }
        if (fabs(PERTRB) > 1e-8) {
            std::cerr << "[EllipticForest::FISHPACK::FISHPACKFVSolver::solve] WARNING: PERTRB value from FISHPACK is non-zero: PERTRB = " << PERTRB << std::endl;
        }

        // Move FISHPACK solution into Vector for output
        Vector<double> solution(grid.numCells());
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                solution[grid.cellIndex(i, j)] = F[i + j*nx];
            }
        }

        // free(W);

        return solution; // return rhs_data;

    }

    return {};

}

Vector<double> FiniteVolumeSolver::mapD2N(const FiniteVolumeGrid& grid, const Vector<double>& dirichlet_data, const Vector<double>& rhs_data) {

    validate_solver_inputs(grid, dirichlet_data, rhs_data);

    // Unpack grid data
	int nx = grid.nx();
	int ny = grid.ny();

	// Unpack Dirichlet data
	Vector<double> g_west = copy_boundary_side(grid, dirichlet_data, BoundarySide::West);
	Vector<double> g_east = copy_boundary_side(grid, dirichlet_data, BoundarySide::East);
	Vector<double> g_south = copy_boundary_side(grid, dirichlet_data, BoundarySide::South);
	Vector<double> g_north = copy_boundary_side(grid, dirichlet_data, BoundarySide::North);

	// Compute solution on interior nodes
	Vector<double> u = solve(grid, dirichlet_data, rhs_data);

	// Get interior edge cell data and compute Neumann data
	//    Interior cell data
	Vector<double> u_west(ny);
	Vector<double> u_east(ny);
	Vector<double> u_south(nx);
	Vector<double> u_north(nx);
	
	//    Fill interior cell data
	for (int j = 0; j < ny; j++) {
        int idxW = grid.cellIndex(0, j);
        int idxE = grid.cellIndex(nx - 1, j);
		u_west[j] = u[idxW];
		u_east[j] = u[idxE];
	}
	for (int i = 0; i < nx; i++) {
        int idxS = grid.cellIndex(i, 0);
        int idxN = grid.cellIndex(i, ny - 1);
		u_south[i] = u[idxS];
		u_north[i] = u[idxN];
	}

	//    Neumann data
	double dtn_x = 2.0 / grid.dx();
	double dtn_y = 2.0 / grid.dy();
	Vector<double> h_west(ny);
	Vector<double> h_east(ny);
	Vector<double> h_south(nx);
	Vector<double> h_north(nx);
	for (int j = 0; j < ny; j++) {
		h_west[j]  = (dtn_x)  * (u_west[j] - g_west[j]);
		h_east[j]  = (-dtn_x) * (u_east[j] - g_east[j]);
	}
	for (int i = 0; i < nx; i++) {
		h_south[i] = (dtn_y)  * (u_south[i] - g_south[i]);
		h_north[i] = (-dtn_y) * (u_north[i] - g_north[i]);
	}

	//    Column stack and return
	Vector<double> neumann_data(grid.numBoundaryCells());
	neumann_data.setSegment(grid.boundaryOffset(BoundarySide::West), h_west);
	neumann_data.setSegment(grid.boundaryOffset(BoundarySide::East), h_east);
	neumann_data.setSegment(grid.boundaryOffset(BoundarySide::South), h_south);
	neumann_data.setSegment(grid.boundaryOffset(BoundarySide::North), h_north);
	return neumann_data;

}

Matrix<double> FiniteVolumeSolver::buildD2N(const FiniteVolumeGrid& grid) {

    std::size_t N = grid.nx();
	std::size_t M = grid.numBoundaryCells();
	Matrix<double> T(M, M);
	Vector<double> e_hat_j(M, 0.0);
	Vector<double> f_zero(grid.numCells(), 0.0);
	Vector<double> col_j(M);

#if DTN_OPTIMIZE
	// Iterate through first side of grid to form T
	// Compute first column of block T
	for (int j = 0; j < N; j++) {
		e_hat_j[j] = 1.0;
		col_j = mapD2N(grid, e_hat_j, f_zero);
		T.setColumn(j, col_j);
		e_hat_j[j] = 0.0;
	}

	// Extract blocks of T
	Matrix<double> T_WW = T.getBlock(0*N, 0*N, N, N);
	Matrix<double> T_EW = T.getBlock(1*N, 0*N, N, N);
	Matrix<double> T_SW = T.getBlock(2*N, 0*N, N, N);
	Matrix<double> T_NW = T.getBlock(3*N, 0*N, N, N);

	// Define other blocks in terms of first block column
	// T_WE = -T_EW
	// T_EE = -T_WW
	// T_SE = -T_NW^T
	// T_NE = Reversed columns from T_NW
	// 
	// T_WS = T_SW
	// T_ES = T_NW
	// T_SS = T_WW
	// T_NS = T_EW
	//
	// T_WN = -T_NW
	// T_EN = T_NE
	// T_SN = -T_EW
	// T_NN = -T_WW
	Matrix<double> T_WE(N, N);
	Matrix<double> T_EE(N, N);
	Matrix<double> T_SE(N, N);
	Matrix<double> T_NE(N, N);

	Matrix<double> T_WS(N, N);
	Matrix<double> T_ES(N, N);
	Matrix<double> T_SS(N, N);
	Matrix<double> T_NS(N, N);

	Matrix<double> T_WN(N, N);
	Matrix<double> T_EN(N, N);
	Matrix<double> T_SN(N, N);
	Matrix<double> T_NN(N, N);

	for (int i = 0; i < N; i++) {
		for (int j = 0; j < N; j++) {
			T_WE(i,j) = -T_EW(i,j);
			T_EE(i,j) = -T_WW(i,j);
			T_SE(i,j) = -T_NW(j,i);
			T_NE(i,j) = T_NW((N-1) - i, j);

			T_WS(i,j) = T_SW(i,j);
			T_ES(i,j) = T_NW(i,j);
			T_SS(i,j) = T_WW(i,j);
			T_NS(i,j) = T_EW(i,j);

			T_WN(i,j) = -T_NW(j,i);
			T_EN(i,j) = T_NE(i,j);
			T_SN(i,j) = -T_EW(i,j);
			T_NN(i,j) = -T_WW(i,j);
		}
	}

	// Set blocks into T
	T.setBlock(0*N, 1*N, T_WE);
	T.setBlock(1*N, 1*N, T_EE);
	T.setBlock(2*N, 1*N, T_SE);
	T.setBlock(3*N, 1*N, T_NE);
	
	T.setBlock(0*N, 2*N, T_WS);
	T.setBlock(1*N, 2*N, T_ES);
	T.setBlock(2*N, 2*N, T_SS);
	T.setBlock(3*N, 2*N, T_NS);

	T.setBlock(0*N, 3*N, T_WN);
	T.setBlock(1*N, 3*N, T_EN);
	T.setBlock(2*N, 3*N, T_SN);
	T.setBlock(3*N, 3*N, T_NN);
#else
	// Iterate through all points on boundary to form T
	for (int j = 0; j < M; j++) {
		e_hat_j[j] = 1.0;
		col_j = this->mapD2N(grid, e_hat_j, f_zero);
		T.setColumn(j, col_j);
		e_hat_j[j] = 0.0;
	}
#endif
	return T;

}

Vector<double> FiniteVolumeSolver::particularNeumannData(const FiniteVolumeGrid& grid, const Vector<double>& rhs_data) {

    Vector<double> g_zero(grid.numBoundaryCells(), 0);
    return mapD2N(grid, g_zero, rhs_data);

}

} // NAMESPACE : EllipticForest
