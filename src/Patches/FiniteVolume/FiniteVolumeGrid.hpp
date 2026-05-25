#ifndef FINITE_VOLUME_GRID_HPP_
#define FINITE_VOLUME_GRID_HPP_

#include <string>

#include "../../EllipticForestApp.hpp"
#include "../../MPI.hpp"
#include "../../PatchGrid.hpp"

namespace EllipticForest {

/**
 * @brief Index of dimension
 * 
 */
enum DimensionIndex {
    X = 0,
    Y = 1
};

/**
 * @brief Boundary side ordering for finite-volume patch data.
 *
 * Boundary vectors use West, East, South, North ordering.
 */
enum BoundarySide {
    West = 0,
    East = 1,
    South = 2,
    North = 3
};

class FiniteVolumeGrid : public MPI::MPIObject, public PatchGridBase<double> {

protected:

    /**
     * @brief Number of cells in the x-direction
     * 
     */
    int nx_ = 0;

    /**
     * @brief Number of cells in the y-direction
     * 
     */
    int ny_ = 0;

    /**
     * @brief X-lower coordinate
     * 
     */
    double x_lower_ = 0;

    /**
     * @brief X-upper coordinate
     * 
     */
    double x_upper_ = 0;
    
    /**
     * @brief Y-lower coordinate
     * 
     */
    double y_lower_ = 0;

    /**
     * @brief Y-upper coordinate
     * 
     */
    double y_upper_ = 0;

    /**
     * @brief Grid spacing in the x-direction
     * 
     */
    double dx_ = 0;

    /**
     * @brief Grid spacing in the y-direction
     * 
     */
    double dy_ = 0;

public:

    /**
     * @brief Construct a new FiniteVolumeGrid object (default)
     * 
     */
    FiniteVolumeGrid();

    /**
     * @brief Construct a new FiniteVolumeGrid object
     * 
     * @param comm MPI communicator
     * @param nx Number of cells in the x-direction
     * @param x_lower Lower x-coordinate
     * @param x_upper Upper x-coordinate
     * @param ny Number of cells in the y-direction
     * @param y_lower Lower y-coordinate
     * @param y_upper Upper y-coordinate
     */
    FiniteVolumeGrid(MPI::Communicator comm, int nx, double x_lower, double x_upper, int ny, double y_lower, double y_upper);

    /**
     * @brief Destroy the FiniteVolumeGrid object
     * 
     */
    ~FiniteVolumeGrid();

    /**
     * @brief Returns the coordinate of the cell center at `index` for dimension `dim`
     * 
     * @param dim Dimension to query
     * @param index Index of cell
     * @return double 
     */
    double point(DimensionIndex dim, int index) const;

    /**
     * @brief Name of grid
     * 
     * @return std::string 
     */
    std::string name();

    /**
     * @brief Get the number of cells in the x-direction
     * 
     * @return std::size_t 
     */
    std::size_t nx();
    std::size_t nx() const;

    /**
     * @brief Get the number of cells in the y-direction
     * 
     * @return std::size_t 
     */
    std::size_t ny();
    std::size_t ny() const;

    /**
     * @brief Get the lower x-coordinate
     * 
     * @return double 
     */
    double xLower();
    double xLower() const;

    /**
     * @brief Get the upper x-coordinate
     * 
     * @return double 
     */
    double xUpper();
    double xUpper() const;

    /**
     * @brief Get the lower y-coordinate
     * 
     * @return double 
     */
    double yLower();
    double yLower() const;

    /**
     * @brief Get the upper y-coordinate
     * 
     * @return double 
     */
    double yUpper();
    double yUpper() const;

    /**
     * @brief Get the x-grid spacing
     * 
     * @return double 
     */
    double dx();
    double dx() const;

    /**
     * @brief Get the y-grid spacing
     * 
     * @return double 
     */
    double dy();
    double dy() const;

    /**
     * @brief Total number of cells in the patch grid.
     *
     * @return std::size_t
     */
    std::size_t numCells() const;

    /**
     * @brief Total number of boundary cells in W/E/S/N ordering.
     *
     * @return std::size_t
     */
    std::size_t numBoundaryCells() const;

    /**
     * @brief Number of boundary entries on a side.
     *
     * @param side Boundary side
     * @return std::size_t
     */
    std::size_t boundarySize(BoundarySide side) const;

    /**
     * @brief Offset of a side in W/E/S/N boundary vectors.
     *
     * @param side Boundary side
     * @return std::size_t
     */
    std::size_t boundaryOffset(BoundarySide side) const;

    /**
     * @brief Index into a W/E/S/N boundary vector.
     *
     * @param side Boundary side
     * @param index Index along the side
     * @return std::size_t
     */
    std::size_t boundaryIndex(BoundarySide side, std::size_t index) const;

    /**
     * @brief Row-major patch-cell index for the internal solver ordering.
     *
     * @param i X cell index
     * @param j Y cell index
     * @return std::size_t
     */
    std::size_t cellIndex(std::size_t i, std::size_t j) const;

    /**
     * @brief Returns the coordinate of the cell center at `index` for dimension `DIM`
     * 
     * @sa `point`
     * 
     * @param DIM Dimension to query
     * @param index Index of cell
     * @return double 
     */
    double operator()(std::size_t DIM, std::size_t index);
    double operator()(std::size_t DIM, std::size_t index) const;

};

namespace MPI {

/**
 * @brief Function overload of @sa `broadcast` for EllipticForest::FiniteVolumeGrid
 * 
 * @param grid Grid to communicate
 * @param root Root rank
 * @param comm MPI communicator
 * @return int 
 */
template<>
int broadcast(FiniteVolumeGrid& grid, int root, MPI::Communicator comm);

} // NAMESPACE : MPI

} // NAMESPACE : EllipticForest

#endif // FINITE_VOLUME_GRID_HPP_
